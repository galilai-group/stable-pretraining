"""Unit tests for the ``torch_tpu`` trainer-config wiring.

``torch_tpu`` has no CPU device, so these fake its availability and only check
that the Trainer ends up with the TPU accelerator, strategy and precision.
"""

import signal
import os
import sys
import types

import hydra
import lightning as pl
import pytest
import torch
from lightning.pytorch.plugins.precision import MixedPrecision
from omegaconf import OmegaConf

import stable_pretraining as spt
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

    @pytest.mark.parametrize("devices", [None, "auto", -1, 1, "1", [0]])
    def test_parse_single_device(self, devices, monkeypatch):
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
        assert tpu.TPUAccelerator.parse_devices(devices) == 1

    @pytest.mark.parametrize("devices", [None, "auto", -1, 4, "4", [0, 1, 2, 3]])
    def test_parse_multi_device(self, devices, monkeypatch):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        assert tpu.TPUAccelerator.parse_devices(devices) == 4

    def test_parse_invalid_count_raises(self):
        with pytest.raises(ValueError, match="chip count"):
            tpu.TPUAccelerator.parse_devices(0)

    def test_every_process_addresses_chip_zero(self, tpu_available):
        devices = tpu.TPUAccelerator.get_parallel_devices(4)
        assert devices == [torch.device(tpu.TPU_DEVICE_TYPE, 0)] * 4

    def test_devices_and_setup(self, tpu_available, monkeypatch):
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
        accelerator = tpu.TPUAccelerator()
        assert accelerator.name() == tpu.TPU_DEVICE_TYPE
        (device,) = accelerator.get_parallel_devices(accelerator.auto_device_count())
        assert device == torch.device(tpu.TPU_DEVICE_TYPE, 0)
        monkeypatch.delenv(tpu._COMPILE_CACHE_ENV, raising=False)
        accelerator.setup_device(device)
        assert os.environ[tpu._COMPILE_CACHE_ENV] == os.path.join(
            spt.get_config().cache_dir, "torch_tpu_cache"
        )
        for name in ("memory_allocated", "max_memory_allocated", "memory_reserved"):
            monkeypatch.setattr(torch.accelerator, name, lambda: 7, raising=False)
        assert accelerator.get_device_stats(device) == {
            "memory_allocated": 7,
            "max_memory_allocated": 7,
            "memory_reserved": 7,
        }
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


class TestDDPStrategy:
    """:class:`tpu.TPUDDPStrategy`."""

    def test_single_chip_strategy(self, tpu_available):
        strategy = tpu.make_tpu_strategy(find_unused_parameters=True)
        assert not isinstance(strategy, tpu.TPUDDPStrategy)

    def test_device_handling(self, tpu_available):
        strategy = tpu.make_tpu_strategy(devices=4, find_unused_parameters=True)
        assert isinstance(strategy, tpu.TPUDDPStrategy)
        assert strategy._ddp_kwargs == {"find_unused_parameters": True}
        assert strategy.root_device == torch.device(tpu.TPU_DEVICE_TYPE, 0)
        assert strategy.determine_ddp_device_ids() is None

    def test_refuses_lightning_launchers(self, tpu_available, monkeypatch):
        for name in ("TORCHELASTIC_RUN_ID", "LOCAL_RANK", "SLURM_NTASKS"):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(RuntimeError, match=r"launch_tpu_workers\(4\).*torchrun"):
            pl.Trainer(
                accelerator=tpu.TPUAccelerator(),
                devices=4,
                strategy=tpu.make_tpu_strategy(devices=4),
                logger=False,
                enable_checkpointing=False,
            )

    def test_builds_trainer_under_torchrun(self, tpu_available, monkeypatch):
        env = {
            "TORCHELASTIC_RUN_ID": "run",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "12345",
            "WORLD_SIZE": "4",
            "RANK": "2",
            "LOCAL_RANK": "2",
            "LOCAL_WORLD_SIZE": "4",
            "GROUP_RANK": "0",
        }
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        trainer = pl.Trainer(
            accelerator=tpu.TPUAccelerator(),
            devices="auto",
            strategy=tpu.make_tpu_strategy(devices=4),
            logger=False,
            enable_checkpointing=False,
        )
        assert trainer.world_size == 4
        assert trainer.global_rank == 2
        assert trainer.strategy.root_device == torch.device(tpu.TPU_DEVICE_TYPE, 0)


class TestLaunchWorkers:
    """:func:`tpu.launch_tpu_workers`."""

    @pytest.fixture
    def launch(self, monkeypatch):
        calls = types.SimpleNamespace(env=None, config=None, entrypoint=None, argv=None)

        def elastic_launch(config, entrypoint):
            calls.config, calls.entrypoint = config, entrypoint
            return lambda *argv: setattr(calls, "argv", list(argv))

        dist = types.SimpleNamespace(
            set_tpu_launch_env=lambda **kw: setattr(calls, "env", kw)
        )
        calls.touched = False
        monkeypatch.setattr(
            torch,
            "tpu",
            types.SimpleNamespace(
                distributed=dist, is_initialized=lambda: calls.touched
            ),
            raising=False,
        )
        monkeypatch.delenv(tpu._COMPILE_CACHE_ENV, raising=False)
        monkeypatch.setattr(tpu, "elastic_launch", elastic_launch)
        monkeypatch.setattr(sys, "argv", ["train.py", "--lr", "1"])
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("SLURM_NTASKS", raising=False)
        monkeypatch.setattr(tpu, "_IS_INTERACTIVE", False)
        return calls

    def _manager(self, trainer):
        from stable_pretraining.manager import Manager

        manager = Manager.__new__(Manager)
        manager.trainer = trainer
        return manager

    def test_script(self, launch, monkeypatch):
        monkeypatch.setattr(sys.modules["__main__"], "__spec__", None, raising=False)
        with pytest.raises(SystemExit) as done:
            tpu.launch_tpu_workers(4)
        assert done.value.code == 0
        assert launch.env == {"nproc_per_node": 4}
        assert launch.entrypoint == sys.executable
        assert launch.argv == ["-u", "train.py", "--lr", "1"]
        config = launch.config
        assert (config.min_nodes, config.max_nodes, config.nproc_per_node) == (1, 1, 4)
        assert config.max_restarts == 0

    def test_module(self, launch, monkeypatch):
        spec = types.SimpleNamespace(name="pkg.train")
        monkeypatch.setattr(sys.modules["__main__"], "__spec__", spec, raising=False)
        with pytest.raises(SystemExit):
            tpu.launch_tpu_workers(4)
        assert launch.argv == ["-u", "-m", "pkg.train", "--lr", "1"]

    def test_noop_for_one_chip_or_worker(self, launch, monkeypatch):
        tpu.launch_tpu_workers(1)
        monkeypatch.setenv("LOCAL_RANK", "0")
        tpu.launch_tpu_workers(4)
        assert launch.env is None and launch.argv is None

    def test_compile_cache_default_keeps_user_value(self, launch, monkeypatch):
        tpu.launch_tpu_workers(1)
        assert os.environ[tpu._COMPILE_CACHE_ENV].endswith("torch_tpu_cache")
        monkeypatch.setenv(tpu._COMPILE_CACHE_ENV, "gs://bucket/cache")
        tpu.launch_tpu_workers(1)
        assert os.environ[tpu._COMPILE_CACHE_ENV] == "gs://bucket/cache"

    def test_refuses_after_tpu_touch(self, launch):
        launch.touched = True
        with pytest.raises(RuntimeError, match="already touched the TPU"):
            tpu.launch_tpu_workers(4)
        assert launch.argv is None

    def test_refuses_notebook_and_slurm_step(self, launch, monkeypatch):
        monkeypatch.setenv("SLURM_NTASKS", "4")
        with pytest.raises(RuntimeError, match="torchrun"):
            tpu.launch_tpu_workers(4)
        monkeypatch.setenv("SLURM_NTASKS", "1")
        monkeypatch.setattr(tpu, "_IS_INTERACTIVE", True)
        with pytest.raises(RuntimeError, match="torchrun"):
            tpu.launch_tpu_workers(4)
        assert launch.argv is None

    def test_manager_launches(self, launch, tpu_available):
        manager = self._manager({"accelerator": tpu.TPU_DEVICE_TYPE, "devices": 4})
        with pytest.raises(SystemExit):
            manager._launch_multi_chip_tpu()
        assert launch.config.nproc_per_node == 4

    @pytest.mark.parametrize("accelerator", ["cuda", "cpu", "auto", None])
    def test_manager_leaves_other_accelerators_alone(
        self, launch, tpu_available, accelerator
    ):
        self._manager(
            {"accelerator": accelerator, "devices": 4, "strategy": "ddp"}
        )._launch_multi_chip_tpu()
        assert launch.env is None and launch.argv is None

    def test_manager_noop_without_torch_tpu_or_config(self, launch, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_tpu", None)
        self._manager({"accelerator": "tpu", "devices": 4})._launch_multi_chip_tpu()
        self._manager(object())._launch_multi_chip_tpu()
        assert launch.argv is None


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
        strategy = {"_target_": "lightning.pytorch.strategies.DDPStrategy"}
        cfg = {"accelerator": "tpu", "devices": 4, "strategy": dict(strategy)}
        tpu.resolve_tpu_trainer_config(cfg)
        assert cfg["strategy"] == strategy

    @pytest.mark.parametrize(
        "strategy,extra",
        [
            ("auto", {}),
            ("ddp", {}),
            ("ddp_find_unused_parameters_true", {"find_unused_parameters": True}),
        ],
    )
    def test_multi_chip_uses_ddp(self, strategy, extra):
        cfg = {"accelerator": "tpu", "devices": 4, "strategy": strategy}
        tpu.resolve_tpu_trainer_config(cfg)
        assert cfg["strategy"] == {
            "_target_": "stable_pretraining.utils.tpu.make_tpu_strategy",
            "devices": 4,
            **extra,
        }

    def test_multi_chip_rejects_other_strategies(self):
        cfg = {"accelerator": "tpu", "devices": 4, "strategy": "fsdp2"}
        with pytest.raises(ValueError, match="not supported on multiple TPU"):
            tpu.resolve_tpu_trainer_config(cfg)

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
