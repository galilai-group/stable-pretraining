"""Unit tests for the ``torch_npu`` trainer-config wiring.

No NPU is needed: ``torch_npu`` and ``torch.npu`` are faked, and ``xla`` (a
built-in device type that needs no backend) stands in for ``npu``.
"""

import sys
import types
import warnings

import hydra
import lightning as pl
import pytest
import torch
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import OmegaConf

from stable_pretraining import Manager, _fast
from stable_pretraining.utils import npu

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_npu(monkeypatch):
    """Pretend ``torch_npu`` is installed and exposes four devices."""
    calls = []
    module = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 4,
        set_device=lambda device: calls.append(("set_device", device)),
        set_compile_mode=lambda jit_compile: calls.append(("jit", jit_compile)),
    )
    monkeypatch.setattr(npu, "NPU_DEVICE_TYPE", "xla")
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.setattr(torch, "npu", module, raising=False)
    return calls


def _manager(trainer):
    m = Manager.__new__(Manager)
    m.trainer = trainer
    return m


class TestAvailability:
    """:func:`npu.is_npu_available`."""

    def test_false_without_torch_npu(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_npu", None)
        assert npu.is_npu_available() is False
        assert npu.NPUAccelerator.auto_device_count() == 0

    def test_false_without_device(self, fake_npu, monkeypatch):
        monkeypatch.setattr(torch.npu, "is_available", lambda: False)
        assert npu.is_npu_available() is False

    def test_true_with_device(self, fake_npu):
        assert npu.NPUAccelerator.is_available() is True


class TestAccelerator:
    """:class:`npu.NPUAccelerator` device handling."""

    @pytest.mark.parametrize("devices", [None, "auto", -1, "-1", 4, "4", [0, 1, 2, 3]])
    def test_parse_devices(self, fake_npu, devices):
        assert npu.NPUAccelerator.parse_devices(devices) == 4

    @pytest.mark.parametrize("devices", [0, [], [2, 3]])
    def test_parse_invalid_devices(self, devices):
        with pytest.raises(ValueError, match="devices="):
            npu.NPUAccelerator.parse_devices(devices)

    def test_setup_sets_device_after_jit_compile(self, fake_npu, monkeypatch):
        monkeypatch.delenv("SPT_NPU_JIT_COMPILE", raising=False)
        accelerator = npu.NPUAccelerator()
        devices = accelerator.get_parallel_devices(2)
        assert devices == [torch.device("xla", 0), torch.device("xla", 1)]
        accelerator.setup_device(devices[1])
        assert fake_npu == [("jit", True), ("set_device", devices[1])]
        assert accelerator.get_device_stats(devices[1]) == {}
        with pytest.raises(ValueError, match="NPU"):
            accelerator.setup_device(torch.device("cpu"))

    @pytest.mark.parametrize("value", ["0", "false"])
    def test_jit_compile_opt_out(self, fake_npu, monkeypatch, value):
        monkeypatch.setenv("SPT_NPU_JIT_COMPILE", value)
        npu.NPUAccelerator().setup_device(torch.device("xla", 0))
        assert ("jit", True) not in fake_npu


class TestDDPStrategy:
    """:class:`npu.NPUDDPStrategy`."""

    def test_rank_device_and_hccl(self, fake_npu, monkeypatch):
        env = {
            "TORCHELASTIC_RUN_ID": "run",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "12345",
            "WORLD_SIZE": "4",
            "RANK": "2",
            "LOCAL_RANK": "2",
            "GROUP_RANK": "0",
        }
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        # the Trainer sets the global rank-zero rank; restore it for later tests
        monkeypatch.setattr(rank_zero_only, "rank", rank_zero_only.rank)
        trainer = pl.Trainer(
            accelerator=npu.NPUAccelerator(),
            devices=4,
            strategy=npu.make_npu_strategy(devices=4),
            logger=False,
            enable_checkpointing=False,
        )
        assert trainer.world_size == 4
        assert trainer.strategy.root_device == torch.device("xla", 2)
        assert trainer.strategy.determine_ddp_device_ids() is None
        assert trainer.strategy._get_process_group_backend() == "hccl"

    def test_explicit_backend_kept(self):
        strategy = npu.NPUDDPStrategy(process_group_backend="gloo")
        assert strategy._get_process_group_backend() == "gloo"

    def test_single_device_strategy(self, fake_npu):
        assert isinstance(npu.make_npu_strategy(devices=1), npu.NPUSingleDeviceStrategy)


class TestResolveConfig:
    """:func:`npu.resolve_npu_trainer_config`."""

    @pytest.mark.parametrize("wrap", [dict, OmegaConf.create])
    @pytest.mark.parametrize(
        "strategy,extra",
        [
            ("auto", {}),
            ("ddp", {}),
            ("ddp_find_unused_parameters_true", {"find_unused_parameters": True}),
        ],
    )
    def test_multi_device_uses_ddp(self, wrap, strategy, extra):
        cfg = wrap({"accelerator": "npu", "devices": 4, "strategy": strategy})
        npu.resolve_npu_trainer_config(cfg)
        assert cfg["accelerator"]["_target_"].endswith("NPUAccelerator")
        assert cfg["strategy"] == {
            "_target_": "stable_pretraining.utils.npu.make_npu_strategy",
            "devices": 4,
            **extra,
        }

    def test_auto_devices_resolved_once(self, fake_npu):
        cfg = {"accelerator": "npu"}
        npu.resolve_npu_trainer_config(cfg)
        assert cfg["devices"] == cfg["strategy"]["devices"] == 4

    def test_user_strategy_kept(self):
        strategy = {"_target_": "lightning.pytorch.strategies.DDPStrategy"}
        cfg = {"accelerator": "npu", "devices": 4, "strategy": dict(strategy)}
        npu.resolve_npu_trainer_config(cfg)
        assert cfg["strategy"] == strategy

    def test_multi_device_rejects_other_strategies(self):
        cfg = {"accelerator": "npu", "devices": 4, "strategy": "fsdp2"}
        with pytest.raises(ValueError, match="not supported on multiple NPUs"):
            npu.resolve_npu_trainer_config(cfg)

    @pytest.mark.parametrize("precision", ["16-mixed", 16, "bf16-mixed"])
    def test_mixed_precision_becomes_plugin(self, precision):
        cfg = {
            "accelerator": "npu",
            "devices": 1,
            "precision": precision,
            "plugins": "other",
        }
        npu.resolve_npu_trainer_config(cfg)
        assert "precision" not in cfg
        assert cfg["plugins"][0] == "other"
        assert cfg["plugins"][1]["_target_"].endswith("make_npu_precision")

    def test_full_precision_untouched(self):
        cfg = {"accelerator": "npu", "devices": 1, "precision": "32-true"}
        npu.resolve_npu_trainer_config(cfg)
        assert cfg["precision"] == "32-true"
        assert "plugins" not in cfg


class TestManager:
    """NPU handling in :class:`Manager`."""

    @pytest.mark.parametrize("accelerator", ["npu", "cpu"])
    def test_untouched_without_npu(self, monkeypatch, accelerator):
        monkeypatch.setitem(sys.modules, "torch_npu", None)
        m = _manager({"accelerator": accelerator})
        m._resolve_npu_accelerator()
        assert m.trainer == {"accelerator": accelerator}

    def test_config_leaves_npu_trainer_to_the_manager(self):
        from stable_pretraining.config import recursive_instantiate

        cfg = {"_target_": "lightning.pytorch.Trainer", "accelerator": "npu"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no "Could not instantiate trainer"
            assert recursive_instantiate({"trainer": cfg})["trainer"] == cfg

    def test_prebuilt_trainer_untouched(self, fake_npu):
        trainer = object()
        m = _manager(trainer)
        m._resolve_npu_accelerator()
        assert m.trainer is trainer

    def test_fast_mode_defaults_bf16(self, fake_npu):
        prev = _fast.enabled()
        _fast.set_enabled(True)
        try:
            m = _manager({"accelerator": "xla"})
            m._apply_fast_trainer_defaults()
        finally:
            _fast.set_enabled(prev)
        assert m.trainer["precision"] == "bf16-mixed"

    def test_fast_mode_leaves_ddp_to_the_npu_strategy(self):
        m = _manager({"accelerator": "npu", "devices": 4, "strategy": "ddp"})
        m._maybe_tune_ddp_strategy()
        assert m.trainer["strategy"] == "ddp"

    def test_builds_npu_trainer(self, fake_npu, tmp_path):
        m = _manager(
            {
                "_target_": "lightning.Trainer",
                "accelerator": "xla",
                "devices": 1,
                "precision": "16-mixed",
                "logger": False,
                "enable_checkpointing": False,
                "default_root_dir": str(tmp_path),
            }
        )
        m._resolve_npu_accelerator()
        trainer = hydra.utils.instantiate(m.trainer, _convert_="object")
        assert isinstance(trainer.accelerator, npu.NPUAccelerator)
        assert trainer.strategy.root_device == torch.device("xla", 0)
        assert isinstance(trainer.precision_plugin, MixedPrecision)
        assert trainer.precision_plugin.device == "xla"
        assert trainer.precision_plugin.precision == "bf16-mixed"
