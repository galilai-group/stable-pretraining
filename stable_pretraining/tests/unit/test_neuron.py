"""Unit tests for the ``torch-neuronx`` trainer-config wiring.

``torch-neuronx`` does not import without a Neuron device, so these fake its
availability and only check that the Trainer ends up with the Neuron
accelerator, strategy and precision.
"""

import os
import sys
import types
import warnings

import hydra
import lightning as pl
import pytest
import torch
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import OmegaConf

from stable_pretraining import Manager, _fast
from stable_pretraining.utils import neuron

pytestmark = pytest.mark.unit


@pytest.fixture
def neuron_available(monkeypatch):
    """Pretend ``torch-neuronx`` is installed and exposes four devices.

    ``torch.device("neuron")`` only parses once ``torch-neuronx`` is loaded, so
    ``xla`` (a built-in device type that needs no backend) stands in for it.
    """
    monkeypatch.setattr(neuron, "NEURON_DEVICE_TYPE", "xla")
    monkeypatch.setitem(sys.modules, "torch_neuronx", types.ModuleType("torch_neuronx"))
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda *a, **k: torch.device("xla")
    )


def _manager(trainer):
    m = Manager.__new__(Manager)
    m.trainer = trainer
    return m


class TestAvailability:
    """:func:`neuron.is_neuron_available`."""

    def test_false_without_torch_neuronx(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)
        assert neuron.is_neuron_available() is False

    def test_false_without_device(self, neuron_available, monkeypatch):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
        assert neuron.is_neuron_available() is False

    def test_false_for_other_accelerator(self, neuron_available, monkeypatch):
        monkeypatch.setattr(
            torch.accelerator, "current_accelerator", lambda: torch.device("cuda")
        )
        assert neuron.is_neuron_available() is False

    def test_true_on_neuron(self, neuron_available):
        assert neuron.NeuronAccelerator.is_available() is True


class TestAccelerator:
    """:class:`neuron.NeuronAccelerator` device handling."""

    @pytest.mark.parametrize("devices", [None, "auto", -1, "-1", 4, "4", [0, 1, 2, 3]])
    def test_parse_devices(self, neuron_available, devices):
        assert neuron.NeuronAccelerator.parse_devices(devices) == 4

    @pytest.mark.parametrize(
        "devices, warns",
        [
            (1, False),
            (2, False),
            (8, False),
            (16, False),
            (64, False),
            (12, True),
            (3, True),
        ],
    )
    def test_unsupported_count_warns(self, monkeypatch, devices, warns):
        seen = []
        monkeypatch.setattr(neuron.logging, "warning", seen.append)
        assert neuron.NeuronAccelerator.parse_devices(devices) == devices
        assert bool(seen) is warns

    @pytest.mark.parametrize("devices", [0, [], [2, 3]])
    def test_parse_invalid_devices(self, devices):
        with pytest.raises(ValueError, match="devices="):
            neuron.NeuronAccelerator.parse_devices(devices)

    def test_devices_and_setup(self, neuron_available):
        accelerator = neuron.NeuronAccelerator()
        assert accelerator.name() == "xla"
        devices = accelerator.get_parallel_devices(2)
        assert devices == [torch.device("xla", 0), torch.device("xla", 1)]
        accelerator.setup_device(devices[1])
        assert accelerator.get_device_stats(devices[1]) == {}
        accelerator.teardown()
        with pytest.raises(ValueError, match="Neuron"):
            accelerator.setup_device(torch.device("cpu"))


class TestDDPStrategy:
    """:class:`neuron.NeuronDDPStrategy`."""

    def test_each_rank_gets_its_own_device(self, neuron_available, monkeypatch):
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
            accelerator=neuron.NeuronAccelerator(),
            devices=4,
            strategy=neuron.make_neuron_strategy(devices=4),
            logger=False,
            enable_checkpointing=False,
        )
        assert trainer.world_size == 4
        assert trainer.strategy.root_device == torch.device("xla", 2)
        assert trainer.strategy.determine_ddp_device_ids() is None

    @pytest.mark.parametrize("preset", [None, "8"])
    def test_exports_local_world_size(self, neuron_available, monkeypatch, preset):
        seen = {}
        monkeypatch.setattr(
            DDPStrategy, "setup_distributed", lambda self: seen.update(os.environ)
        )
        # setenv first so monkeypatch restores whatever the strategy exports
        for name in ("LOCAL_RANK", "LOCAL_WORLD_SIZE"):
            monkeypatch.setenv(name, preset or "")
            if preset is None:
                monkeypatch.delenv(name)
        strategy = neuron.NeuronDDPStrategy(
            parallel_devices=neuron.NeuronAccelerator.get_parallel_devices(4),
            cluster_environment=types.SimpleNamespace(local_rank=lambda: 3),
        )
        strategy.setup_distributed()
        assert seen["LOCAL_RANK"] == (preset or "3")
        assert seen["LOCAL_WORLD_SIZE"] == (preset or "4")


class TestResolveConfig:
    """:func:`neuron.resolve_neuron_trainer_config`."""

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
        cfg = wrap({"accelerator": "neuron", "devices": 4, "strategy": strategy})
        neuron.resolve_neuron_trainer_config(cfg)
        assert cfg["accelerator"]["_target_"].endswith("NeuronAccelerator")
        assert cfg["strategy"] == {
            "_target_": "stable_pretraining.utils.neuron.make_neuron_strategy",
            "devices": 4,
            **extra,
        }

    def test_auto_devices_resolved_once(self, neuron_available):
        cfg = {"accelerator": "neuron"}
        neuron.resolve_neuron_trainer_config(cfg)
        assert cfg["devices"] == cfg["strategy"]["devices"] == 4

    def test_user_strategy_kept(self):
        strategy = {"_target_": "lightning.pytorch.strategies.DDPStrategy"}
        cfg = {"accelerator": "neuron", "devices": 4, "strategy": dict(strategy)}
        neuron.resolve_neuron_trainer_config(cfg)
        assert cfg["strategy"] == strategy

    def test_multi_device_rejects_other_strategies(self):
        cfg = {"accelerator": "neuron", "devices": 4, "strategy": "fsdp2"}
        with pytest.raises(ValueError, match="not supported on multiple Neuron"):
            neuron.resolve_neuron_trainer_config(cfg)

    @pytest.mark.parametrize("precision", ["16-mixed", 16, "bf16-mixed"])
    def test_mixed_precision_becomes_plugin(self, precision):
        cfg = {
            "accelerator": "neuron",
            "devices": 1,
            "precision": precision,
            "plugins": "other",
        }
        neuron.resolve_neuron_trainer_config(cfg)
        assert "precision" not in cfg
        assert cfg["plugins"][0] == "other"
        assert cfg["plugins"][1]["_target_"].endswith("make_neuron_precision")

    def test_full_precision_untouched(self):
        cfg = {"accelerator": "neuron", "devices": 1, "precision": "32-true"}
        neuron.resolve_neuron_trainer_config(cfg)
        assert cfg["precision"] == "32-true"
        assert "plugins" not in cfg


class TestManager:
    """Neuron handling in :class:`Manager`."""

    @pytest.mark.parametrize("accelerator", ["neuron", "cpu"])
    def test_untouched_without_neuron(self, monkeypatch, accelerator):
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)
        m = _manager({"accelerator": accelerator})
        m._resolve_neuron_accelerator()
        assert m.trainer == {"accelerator": accelerator}

    def test_config_leaves_neuron_trainer_to_the_manager(self):
        from stable_pretraining.config import recursive_instantiate

        cfg = {"_target_": "lightning.pytorch.Trainer", "accelerator": "neuron"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no "Could not instantiate trainer"
            assert recursive_instantiate({"trainer": cfg})["trainer"] == cfg

    def test_prebuilt_trainer_untouched(self, neuron_available):
        trainer = object()
        m = _manager(trainer)
        m._resolve_neuron_accelerator()
        assert m.trainer is trainer

    def test_fast_mode_defaults_bf16(self, neuron_available):
        prev = _fast.enabled()
        _fast.set_enabled(True)
        try:
            m = _manager({"accelerator": "xla"})
            m._apply_fast_trainer_defaults()
        finally:
            _fast.set_enabled(prev)
        assert m.trainer["precision"] == "bf16-mixed"

    def test_fast_mode_leaves_ddp_to_the_neuron_strategy(self):
        m = _manager({"accelerator": "neuron", "devices": 4, "strategy": "ddp"})
        m._maybe_tune_ddp_strategy()
        assert m.trainer["strategy"] == "ddp"

    def test_builds_neuron_trainer(self, neuron_available, tmp_path):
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
        m._resolve_neuron_accelerator()
        trainer = hydra.utils.instantiate(m.trainer, _convert_="object")
        assert isinstance(trainer.accelerator, neuron.NeuronAccelerator)
        assert trainer.strategy.root_device == torch.device("xla", 0)
        assert isinstance(trainer.precision_plugin, MixedPrecision)
        assert trainer.precision_plugin.device == "xla"
        assert trainer.precision_plugin.precision == "bf16-mixed"


class TestWorkarounds:
    """The BatchNorm running-statistics hook and when it is installed."""

    @staticmethod
    def _hooked_step(bn, x):
        """Run ``bn`` with its native update undone, then apply the hook alone."""
        stats = (bn.running_mean.clone(), bn.running_var.clone())
        out = bn(x)
        bn.running_mean.copy_(stats[0])
        bn.running_var.copy_(stats[1])
        neuron._update_batchnorm_stats(bn, (x,), out)

    @pytest.mark.parametrize(
        "make, shape",
        [
            (lambda: torch.nn.BatchNorm1d(8), (16, 8)),
            (lambda: torch.nn.BatchNorm1d(8, momentum=None), (16, 8)),
            (lambda: torch.nn.BatchNorm2d(8, affine=False), (4, 8, 5, 5)),
            (lambda: torch.nn.BatchNorm3d(8, momentum=0.3), (2, 8, 3, 4, 4)),
        ],
    )
    def test_hook_matches_native_update(self, make, shape):
        torch.manual_seed(0)
        ref, hooked = make().train(), make().train()
        for step in range(3):
            x = torch.randn(shape) * (step + 1) + step
            ref(x)
            self._hooked_step(hooked, x)
        torch.testing.assert_close(hooked.running_mean, ref.running_mean)
        torch.testing.assert_close(hooked.running_var, ref.running_var)

    def test_hook_takes_half_precision_input(self):
        ref, hooked = torch.nn.BatchNorm1d(4).train(), torch.nn.BatchNorm1d(4).train()
        x = (torch.randn(32, 4) + 2).bfloat16()
        ref(x.float())
        neuron._update_batchnorm_stats(hooked, (x,), None)
        torch.testing.assert_close(hooked.running_mean, ref.running_mean)
        torch.testing.assert_close(hooked.running_var, ref.running_var)

    def test_hook_keeps_autograd_version(self):
        bn = torch.nn.BatchNorm1d(4).train()
        x = torch.randn(8, 4, requires_grad=True)
        y = (x * bn.running_mean.mul(0).add(1)).sum()  # graph that saved the buffer
        versions = (bn.running_mean._version, bn.running_var._version)
        neuron._update_batchnorm_stats(bn, (x,), None)
        assert (bn.running_mean._version, bn.running_var._version) == versions
        assert bn.running_mean.abs().sum() > 0
        y.backward()

    def test_hook_skips_eval_and_untracked(self):
        x = torch.randn(8, 4) + 3
        for bn in (
            torch.nn.BatchNorm1d(4).eval(),
            torch.nn.BatchNorm1d(4, track_running_stats=False),
        ):
            neuron._update_batchnorm_stats(bn, (x,), None)
            if bn.track_running_stats:
                assert bn.running_mean.abs().sum() == 0

    def test_device_check_on_cpu(self):
        assert neuron._batchnorm_stats_update_on(torch.device("cpu"))

    def test_no_hooks_when_device_updates_stats(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
        assert neuron.apply_neuron_workarounds(model, torch.device("cpu")) == []

    def test_hooks_every_tracking_batchnorm(self, monkeypatch):
        monkeypatch.setattr(neuron, "_batchnorm_stats_update_on", lambda device: False)
        model = torch.nn.Sequential(
            torch.nn.BatchNorm1d(4),
            torch.nn.Linear(4, 4),
            torch.nn.BatchNorm1d(4, track_running_stats=False),
            torch.nn.SyncBatchNorm(4),
            torch.nn.LayerNorm(4),
        )
        handles = neuron.apply_neuron_workarounds(model, torch.device("cpu"))
        assert len(handles) == 2
        for h in handles:
            h.remove()

    def test_teardown_removes_hooks(self, monkeypatch):
        monkeypatch.setattr(neuron, "_batchnorm_stats_update_on", lambda device: False)
        bn = torch.nn.BatchNorm1d(4)
        strategy = neuron.NeuronSingleDeviceStrategy(
            device="cpu", accelerator=neuron.NeuronAccelerator()
        )
        strategy._neuron_hooks = neuron.apply_neuron_workarounds(
            bn, torch.device("cpu")
        )
        assert len(bn._forward_hooks) == 1
        strategy.teardown()
        assert len(bn._forward_hooks) == 0 and strategy._neuron_hooks == []

    def test_single_device_strategy(self, neuron_available):
        strategy = neuron.make_neuron_strategy(devices=1)
        assert isinstance(strategy, neuron.NeuronSingleDeviceStrategy)
