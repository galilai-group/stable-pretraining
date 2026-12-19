"""Unit tests for the ``torch_tpu`` trainer-config wiring.

``torch_tpu`` has no CPU device, so these fake its availability and only check
that the Trainer ends up with the TPU accelerator, strategy and precision.
"""

import signal
import sys
import types

import hydra
import lightning as pl
import pytest
import torch
from lightning.pytorch.plugins.precision import MixedPrecision
from omegaconf import OmegaConf

from stable_pretraining import _fast
from stable_pretraining.utils import tpu

pytestmark = pytest.mark.unit


@pytest.fixture
def tpu_available(monkeypatch):
    """Pretend ``torch_tpu`` is installed and a TPU is the current accelerator.

    ``torch.device("tpu")`` only parses once ``torch_tpu`` is loaded, so ``xla``
    (a built-in device type that needs no backend) stands in for it.
    """
    monkeypatch.setattr(tpu, "TPU_DEVICE_TYPE", "xla")
    monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda *a, **k: torch.device(tpu.TPU_DEVICE_TYPE),
    )


class TestAvailability:
    """:func:`tpu.is_tpu_available`."""

    def test_false_without_torch_tpu(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_tpu", None)
        assert tpu.is_tpu_available() is False

    def test_false_without_accelerator(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
        assert tpu.is_tpu_available() is False

    def test_false_for_other_accelerator(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.accelerator,
            "current_accelerator",
            lambda *a, **k: torch.device("cuda"),
        )
        assert tpu.is_tpu_available() is False

    def test_true_on_tpu(self, tpu_available):
        assert tpu.is_tpu_available() is True
        assert tpu.TPUAccelerator.is_available() is True


class TestAccelerator:
    """:class:`tpu.TPUAccelerator` device handling."""

    @pytest.mark.parametrize("devices", [None, "auto", 1, "1", [0]])
    def test_parse_single_device(self, devices):
        assert tpu.TPUAccelerator.parse_devices(devices) == 1

    @pytest.mark.parametrize("devices", [2, -1, [0, 1]])
    def test_parse_multi_device_raises(self, devices):
        with pytest.raises(ValueError, match="single-chip"):
            tpu.TPUAccelerator.parse_devices(devices)

    def test_devices_and_setup(self, tpu_available):
        accelerator = tpu.TPUAccelerator()
        assert accelerator.name() == tpu.TPU_DEVICE_TYPE
        (device,) = accelerator.get_parallel_devices(accelerator.auto_device_count())
        assert device == torch.device(tpu.TPU_DEVICE_TYPE, 0)
        accelerator.setup_device(device)
        assert accelerator.get_device_stats(device) == {}
        accelerator.teardown()
        with pytest.raises(ValueError, match="TPU"):
            accelerator.setup_device(torch.device("cpu"))

    def test_teardown_keeps_sigprof_out_of_lightning_restore(self):
        accelerator = tpu.TPUAccelerator()
        accelerator.teardown()
        handlers = {signal.SIGPROF: signal.SIG_DFL, signal.SIGTERM: signal.SIG_DFL}
        trainer = types.SimpleNamespace(
            _signal_connector=types.SimpleNamespace(_original_handlers=handlers)
        )
        accelerator.setup(trainer)
        accelerator.teardown()
        assert handlers == {signal.SIGTERM: signal.SIG_DFL}


class TestResolveConfig:
    """:func:`tpu.resolve_tpu_trainer_config`."""

    @pytest.mark.parametrize("wrap", [dict, OmegaConf.create])
    def test_rewrites_accelerator_and_strategy(self, wrap):
        cfg = wrap({"accelerator": "tpu", "strategy": "auto"})
        tpu.resolve_tpu_trainer_config(cfg)
        assert cfg["accelerator"]["_target_"].endswith("TPUAccelerator")
        assert cfg["strategy"]["_target_"].endswith("make_tpu_strategy")
        assert "plugins" not in cfg

    def test_user_strategy_kept(self):
        cfg = {"accelerator": "tpu", "strategy": "ddp"}
        tpu.resolve_tpu_trainer_config(cfg)
        assert cfg["strategy"] == "ddp"

    @pytest.mark.parametrize("precision", ["16-mixed", 16, "bf16-mixed"])
    def test_mixed_precision_becomes_plugin(self, precision):
        cfg = {"accelerator": "tpu", "precision": precision, "plugins": "other"}
        tpu.resolve_tpu_trainer_config(cfg)
        assert "precision" not in cfg
        assert cfg["plugins"][0] == "other"
        assert cfg["plugins"][1]["_target_"].endswith("make_tpu_precision")

    def test_full_precision_untouched(self):
        cfg = {"accelerator": "tpu", "precision": "32-true"}
        tpu.resolve_tpu_trainer_config(cfg)
        assert cfg["precision"] == "32-true"
        assert "plugins" not in cfg


class TestManager:
    """TPU handling in :class:`Manager`, built via ``__new__`` like the fast tests."""

    def _manager(self, trainer):
        from stable_pretraining import Manager

        m = Manager.__new__(Manager)
        m.trainer = trainer
        return m

    def test_struct_config_rewritten(self, tpu_available):
        """``spt run`` hands over Hydra's struct-mode config."""
        from stable_pretraining import Manager

        cfg = OmegaConf.create({"accelerator": tpu.TPU_DEVICE_TYPE})
        OmegaConf.set_struct(cfg, True)
        m = Manager.__new__(Manager)
        m._register_trainer(cfg)
        m._resolve_tpu_accelerator()
        assert m.trainer.strategy._target_.endswith("make_tpu_strategy")

    def test_untouched_without_torch_tpu(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_tpu", None)
        m = self._manager({"accelerator": "tpu"})
        m._resolve_tpu_accelerator()
        assert m.trainer == {"accelerator": "tpu"}

    def test_untouched_for_other_accelerator(self, tpu_available):
        m = self._manager({"accelerator": "cpu"})
        m._resolve_tpu_accelerator()
        assert m.trainer == {"accelerator": "cpu"}

    def test_prebuilt_trainer_untouched(self, tpu_available):
        trainer = object()
        m = self._manager(trainer)
        m._resolve_tpu_accelerator()
        assert m.trainer is trainer

    def test_fast_mode_defaults_bf16(self, tpu_available):
        prev = _fast.enabled()
        _fast.set_enabled(True)
        try:
            m = self._manager({"accelerator": tpu.TPU_DEVICE_TYPE})
            m._apply_fast_trainer_defaults()
        finally:
            _fast.set_enabled(prev)
        assert m.trainer["precision"] == "bf16-mixed"

    def test_builds_tpu_trainer(self, tpu_available, tmp_path):
        m = self._manager(
            {
                "_target_": "lightning.Trainer",
                "accelerator": tpu.TPU_DEVICE_TYPE,
                "devices": 1,
                "precision": "16-mixed",
                "logger": False,
                "enable_checkpointing": False,
                "default_root_dir": str(tmp_path),
            }
        )
        m._resolve_tpu_accelerator()
        trainer = hydra.utils.instantiate(m.trainer, _convert_="object")
        assert isinstance(trainer, pl.Trainer)
        assert isinstance(trainer.accelerator, tpu.TPUAccelerator)
        assert trainer.strategy.root_device == torch.device(tpu.TPU_DEVICE_TYPE, 0)
        assert isinstance(trainer.precision_plugin, MixedPrecision)
        assert trainer.precision_plugin.device == tpu.TPU_DEVICE_TYPE
        assert trainer.precision_plugin.precision == "bf16-mixed"
