"""Unit tests for the opt-in ``spt.make_it_fast()`` performance helper.

These assert the flags actually land and that the determinism guard suppresses
``cudnn.benchmark``. CUDA-specific assertions are guarded so the test passes on
CPU-only machines (where those settings are deliberate no-ops).
"""

import contextlib
import os

import pytest
import torch
from loguru import logger

import stable_pretraining as spt
from stable_pretraining import _fast
from stable_pretraining.backbone.utils import TeacherStudentWrapper, compile_blocks


@pytest.fixture(autouse=True)
def _restore_fast_flag():
    """Isolate the process-global fast tag so tests don't leak into each other."""
    prev = _fast.enabled()
    try:
        yield
    finally:
        _fast.set_enabled(prev)


class Block(torch.nn.Module):
    """A residual layer."""

    def __init__(self, dim):
        super().__init__()
        self.layer = torch.nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.layer(x)


@contextlib.contextmanager
def captured_warnings():
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        yield messages
    finally:
        logger.remove(sink)


@pytest.mark.unit
class TestMakeItFast:
    """Unit tests for :func:`stable_pretraining.make_it_fast`."""

    def test_returns_dict_and_sets_matmul_precision(self):
        applied = spt.make_it_fast(verbose=False)
        assert isinstance(applied, dict)
        assert applied["matmul_precision"] == "high"
        assert torch.get_float32_matmul_precision() == "high"

    def test_tf32_matmul_precision_skipped_with_torch_tpu(self, monkeypatch):
        monkeypatch.setattr(spt, "_find_spec", lambda name: object())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        torch.set_float32_matmul_precision("medium")
        applied = spt.make_it_fast(verbose=False)
        assert applied["matmul_precision"] == "skipped: torch_tpu installed"
        assert torch.get_float32_matmul_precision() == "medium"
        spt.make_it_fast(matmul_precision="highest", verbose=False)
        assert torch.get_float32_matmul_precision() == "highest"

    def test_tf32_matmul_precision_kept_with_torch_tpu_and_cuda(self, monkeypatch):
        monkeypatch.setattr(spt, "_find_spec", lambda name: object())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        torch.set_float32_matmul_precision("medium")
        applied = spt.make_it_fast(
            tf32=False, cudnn_benchmark=False, flash_sdp=False, verbose=False
        )
        assert applied["matmul_precision"] == "high"
        assert torch.get_float32_matmul_precision() == "high"

    def test_sets_fast_mode_tag(self):
        _fast.set_enabled(False)
        spt.make_it_fast(verbose=False)
        assert _fast.enabled() is True

    def test_inductor_cache_env_set(self):
        spt.make_it_fast(verbose=False)

        assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"

    def test_matmul_precision_none_skips(self):
        applied = spt.make_it_fast(matmul_precision=None, verbose=False)
        assert "matmul_precision" not in applied

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_tf32_enabled_on_cuda(self):
        spt.make_it_fast(verbose=False)
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

    def test_tf32_skipped_without_cuda(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA present")
        applied = spt.make_it_fast(verbose=False)
        assert applied["tf32"] == "skipped: no CUDA"

    def test_cudnn_benchmark_skipped_under_determinism(self):
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            applied = spt.make_it_fast(cudnn_benchmark=True, verbose=False)
            assert applied["cudnn_benchmark"] == ("skipped: deterministic mode enabled")
        finally:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=True)

    def test_cudnn_benchmark_enabled_when_not_deterministic(self):
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        try:
            applied = spt.make_it_fast(cudnn_benchmark=True, verbose=False)
            assert applied["cudnn_benchmark"] is True
            assert torch.backends.cudnn.benchmark is True
        finally:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=True)

    def test_exported(self):
        assert "make_it_fast" in spt.__all__
        assert callable(spt.make_it_fast)


@pytest.mark.unit
class TestFusedOptimizer:
    """Fast-mode fused-kernel wiring in :func:`create_optimizer`."""

    def _make_model(self):
        return torch.nn.Linear(4, 4)

    def test_no_fused_when_fast_disabled(self):
        from stable_pretraining.optim import create_optimizer

        _fast.set_enabled(False)
        model = self._make_model()
        opt = create_optimizer(model.parameters(), {"type": "AdamW", "lr": 1e-3})
        assert opt.defaults.get("fused") in (None, False)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_fused_added_on_cuda(self):
        from stable_pretraining.optim import create_optimizer

        _fast.set_enabled(True)
        model = self._make_model().cuda()
        opt = create_optimizer(model.parameters(), {"type": "AdamW", "lr": 1e-3})
        assert opt.defaults.get("fused") is True

    def test_fused_fallback_on_construction_error(self, monkeypatch):
        # When fused construction raises (e.g. optimizer/torch combo that
        # rejects fused for the given params), create_optimizer must retry
        # without fused rather than crash. Forced deterministically here.
        import torch.optim as to

        from stable_pretraining.optim import create_optimizer

        real_init = to.AdamW.__init__
        calls = {"n": 0}

        def fake_init(self, params, fused=False, **kw):
            calls["n"] += 1
            if fused:
                raise RuntimeError("fused requires CUDA")
            return real_init(self, params, **kw)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(to.AdamW, "__init__", fake_init)
        _fast.set_enabled(True)
        model = self._make_model()
        opt = create_optimizer(model.parameters(), {"type": "AdamW", "lr": 1e-3})
        assert isinstance(opt, to.AdamW)
        assert calls["n"] == 2  # first (fused) raised, retried without fused

    def test_explicit_fused_false_respected(self, monkeypatch):
        from stable_pretraining.optim import create_optimizer

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        _fast.set_enabled(True)
        model = self._make_model()
        opt = create_optimizer(
            model.parameters(), {"type": "AdamW", "lr": 1e-3, "fused": False}
        )
        assert opt.defaults.get("fused") in (None, False)


@pytest.mark.unit
class TestManagerFastDefaults:
    """Fast-mode Trainer-config injection in :class:`Manager`.

    Built via ``__new__`` so we exercise the pure config logic without the
    heavy ``Manager.__init__`` (these helpers only read ``self.trainer``).
    """

    def _manager(self, trainer):
        from stable_pretraining import Manager

        m = Manager.__new__(Manager)
        m.trainer = trainer
        return m

    def test_no_op_when_fast_disabled(self):
        _fast.set_enabled(False)
        m = self._manager({"max_epochs": 1})
        m._apply_fast_trainer_defaults()
        assert "precision" not in m.trainer

    def test_precision_defaulted_when_supported(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        _fast.set_enabled(True)
        m = self._manager({"max_epochs": 1})
        m._apply_fast_trainer_defaults()
        assert m.trainer["precision"] == "bf16-mixed"

    def test_explicit_precision_respected(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        _fast.set_enabled(True)
        m = self._manager({"precision": "32-true"})
        m._apply_fast_trainer_defaults()
        assert m.trainer["precision"] == "32-true"

    def test_ddp_strategy_tuned_multi_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        _fast.set_enabled(True)
        m = self._manager({"accelerator": "gpu", "devices": 4, "strategy": "ddp"})
        m._apply_fast_trainer_defaults()
        s = m.trainer["strategy"]
        assert isinstance(s, dict)
        assert s["_target_"].endswith("DDPStrategy")
        assert s["gradient_as_bucket_view"] is True
        assert s["find_unused_parameters"] is False

    def test_ddp_keeps_find_unused_when_requested(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        _fast.set_enabled(True)
        m = self._manager({"devices": 2, "strategy": "ddp_find_unused_parameters_true"})
        m._apply_fast_trainer_defaults()
        assert m.trainer["strategy"]["find_unused_parameters"] is True

    def test_single_gpu_strategy_untouched(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        _fast.set_enabled(True)
        m = self._manager({"devices": 1, "strategy": "ddp"})
        m._apply_fast_trainer_defaults()
        assert m.trainer["strategy"] == "ddp"

    def test_custom_strategy_object_untouched(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        _fast.set_enabled(True)
        custom = {"_target_": "lightning.pytorch.strategies.FSDPStrategy"}
        m = self._manager({"devices": 4, "strategy": custom})
        m._apply_fast_trainer_defaults()
        assert m.trainer["strategy"] is custom

    def test_non_ddp_strategy_untouched(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        _fast.set_enabled(True)
        m = self._manager({"devices": 4, "strategy": "fsdp"})
        m._apply_fast_trainer_defaults()
        assert m.trainer["strategy"] == "fsdp"

    def test_prebuilt_trainer_warns_and_skips(self):
        import lightning as pl

        _fast.set_enabled(True)
        trainer = pl.Trainer(max_epochs=1, accelerator="cpu", logger=False)
        m = self._manager(trainer)
        m._apply_fast_trainer_defaults()  # must not raise
        assert m.trainer is trainer


@pytest.mark.unit
class TestCompileBlocks:
    """``compile_blocks`` finds the repeated blocks of common architectures."""

    @staticmethod
    def _compiled(model):
        return [
            type(m).__name__
            for m in model.modules()
            if m._compiled_call_impl is not None
        ]

    @pytest.mark.parametrize(
        "name,block,count",
        [
            ("vit_tiny_patch16_224", "Block", 12),
            # Convolutions are compiled together: one memory layout for all.
            ("resnet18", "ResNet", 1),
            ("convnext_atto", "ConvNeXt", 1),
            ("swin_tiny_patch4_window7_224", "SwinTransformerStage", 4),
        ],
    )
    def test_finds_the_repeated_blocks(self, name, block, count):
        import timm

        model = timm.create_model(name)
        keys = list(model.state_dict())
        assert compile_blocks(model) == count
        assert self._compiled(model) == [block] * count
        assert list(model.state_dict()) == keys

    def test_leaves_mlps_and_lists_of_layers_alone(self):
        model = torch.nn.ModuleDict(
            {
                "mlp": torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU()),
                "heads": torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(3)),
            }
        )
        assert compile_blocks(model) == 0

    def test_huggingface_resnet_is_compiled_whole(self):
        from transformers import ResNetConfig, ResNetModel

        model = ResNetModel(ResNetConfig(depths=[2, 2], hidden_sizes=[8, 16]))
        assert compile_blocks(torch.nn.ModuleDict({"backbone": model})) == 1
        assert self._compiled(model) == ["ResNetModel"]

    def test_teacher_and_student_convnets_are_compiled_separately(self):
        import timm

        wrapper = TeacherStudentWrapper(timm.create_model("resnet18"))
        assert compile_blocks(wrapper) == 2
        assert self._compiled(wrapper) == ["ResNet", "ResNet"]

    def test_compiled_blocks_compute_the_same(self):
        import timm

        model = timm.create_model("vit_tiny_patch16_224", depth=2, num_classes=0)
        x = torch.randn(2, 3, 224, 224)
        expected = model.eval()(x)
        compile_blocks(model, backend="eager")
        torch.testing.assert_close(model(x), expected)

    def test_failed_compile_warns_once_and_runs_uncompiled(self):
        def broken(graph, inputs):
            raise RuntimeError("no kernel for this block")

        model = torch.nn.Sequential(*[Block(4) for _ in range(3)])
        x = torch.randn(2, 4)
        expected = model(x)
        assert compile_blocks(model, backend=broken) == 3
        with captured_warnings() as messages:
            for _ in range(2):
                torch.testing.assert_close(model(x), expected)
        assert len(messages) == 1
        assert "Block" in messages[0] and "runs uncompiled" in messages[0]
        model(x).sum().backward()
        assert model[0].layer.weight.grad is not None

    def test_error_of_the_model_is_not_hidden(self):
        model = torch.nn.Sequential(*[Block(4) for _ in range(2)])
        compile_blocks(model, backend="eager")
        with captured_warnings() as messages:
            with pytest.raises(RuntimeError, match="mat1 and mat2"):
                model(torch.randn(2, 5))
            model(torch.randn(2, 4))
        assert not messages

    def test_hooks_added_after_compiling_run(self):
        model = torch.nn.Sequential(*[Block(4) for _ in range(2)])
        compile_blocks(model, backend="eager")
        x, seen = torch.randn(2, 4), []
        model(x)
        model[0].register_forward_hook(lambda *_: seen.append("block"))
        model[0].layer.register_forward_hook(lambda *_: seen.append("layer"))
        model(x)
        assert seen == ["layer", "block"]
