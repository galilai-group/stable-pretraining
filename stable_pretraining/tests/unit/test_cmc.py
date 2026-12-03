"""Consolidated unit tests for CMC (Contrastive Multiview Coding).

Covers the ``forward.cmc`` function, the ``CMC`` method class (which
delegates to it — see ``methods/cmc.py``), its memory-bank negatives, and a
full round-trip through ``spt.Manager`` with checkpoint resume. Previously
these were scattered across ``test_forward_functions.py`` (the stateless
forward function) and ``test_methods_smoke.py`` (the class), which is why
they're consolidated here instead.
"""

from unittest.mock import Mock

import lightning as pl
import pytest
import torch
from PIL import Image

import stable_pretraining as spt
import stable_pretraining.methods as M
from stable_pretraining import forward as forward_module
from stable_pretraining._config import get_config
from stable_pretraining._config import set as spt_set
from stable_pretraining.data import transforms
from stable_pretraining.losses import CLIPLoss

pytestmark = pytest.mark.unit


def _create_dummy_pil_image(size=(32, 32)):
    return Image.new("RGB", size, color=(128, 128, 128))


def _cmc_transforms():
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((32, 32), scale=(0.5, 1.0)),
        transforms.ToImage(),
        transforms.RGBToLabViews(),
    )


# ---------------------------------------------------------------------------
# forward.cmc — the stateless forward function
# ---------------------------------------------------------------------------


class TestCMCForwardFunction:
    """Tests for the stateless ``forward.cmc`` function."""

    def test_forward_with_rgb_to_lab_transform(self):
        """Test cmc with the RGBToLabViews transform producing L/ab views."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}
        batch = _cmc_transforms()(sample)

        module = Mock()
        module.backbone_l = lambda x: torch.randn(2, 512)
        module.backbone_ab = lambda x: torch.randn(2, 512)
        module.projector_l = lambda x: torch.randn(2, 128)
        module.projector_ab = lambda x: torch.randn(2, 128)
        module.cmc_loss = CLIPLoss(temperature=0.07)
        module.queue_l = None
        module.queue_ab = None
        module.training = True
        module.log = Mock()

        result = forward_module.cmc(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result
        assert "label" in result

    def test_forward_validation(self):
        """Test cmc in validation mode (no loss computed)."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}
        batch = _cmc_transforms()(sample)

        module = Mock()
        module.backbone_l = lambda x: torch.randn(2, 512)
        module.backbone_ab = lambda x: torch.randn(2, 512)
        module.training = False

        result = forward_module.cmc(module, batch, "val")

        assert "embedding" in result
        assert "label" in result
        assert "loss" not in result

    def test_forward_requires_two_views(self):
        """CMC must raise if it doesn't receive exactly 2 (L, ab) views."""
        module = Mock()
        module.training = True

        with pytest.raises(ValueError, match="exactly 2 views"):
            forward_module.cmc(
                module, {"views": [{"image": torch.randn(1, 32, 32)}]}, "train"
            )

    def test_forward_uses_memory_bank_when_present(self):
        """When queue_l/queue_ab are set, they're read and appended to.

        They must provide extra negatives for the loss and be appended to
        after it is computed.
        """
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}
        batch = _cmc_transforms()(sample)

        module = Mock()
        module.backbone_l = lambda x: torch.randn(2, 512)
        module.backbone_ab = lambda x: torch.randn(2, 512)
        module.projector_l = lambda x: torch.randn(2, 8)
        module.projector_ab = lambda x: torch.randn(2, 8)
        module.cmc_loss = CLIPLoss(temperature=0.07)
        module.queue_l = Mock()
        module.queue_l.get.return_value = torch.randn(4, 8)
        module.queue_ab = Mock()
        module.queue_ab.get.return_value = torch.randn(4, 8)
        module.training = True
        module.log = Mock()

        forward_module.cmc(module, batch, "train")

        module.queue_l.append.assert_called_once()
        module.queue_ab.append.assert_called_once()

    def test_memory_bank_changes_the_loss(self):
        """A non-empty bank must actually change the computed loss value.

        Regression guard against the bank being read but never used.
        """
        torch.manual_seed(0)
        l_proj = torch.randn(4, 8)
        ab_proj = torch.randn(4, 8)
        loss_fn = CLIPLoss(temperature=0.07)

        no_bank = forward_module._cmc_bidirectional_loss(loss_fn, l_proj, ab_proj)
        with_bank = forward_module._cmc_bidirectional_loss(
            loss_fn,
            l_proj,
            ab_proj,
            bank_l=torch.randn(16, 8),
            bank_ab=torch.randn(16, 8),
        )
        assert not torch.allclose(no_bank, with_bank)

    def test_no_bank_matches_plain_clip_loss(self):
        """With no bank, the bidirectional helper must reproduce CLIPLoss exactly.

        I.e. adding the (unused) bank machinery must not change behavior for
        existing (non-CMC-class) callers.
        """
        torch.manual_seed(0)
        l_proj = torch.randn(4, 8)
        ab_proj = torch.randn(4, 8)
        loss_fn = CLIPLoss(temperature=0.07)

        via_helper = forward_module._cmc_bidirectional_loss(loss_fn, l_proj, ab_proj)
        via_loss = loss_fn(l_proj, ab_proj)
        assert torch.allclose(via_helper, via_loss)

    def test_bidirectional_loss_matches_hand_computed_reference(self):
        """Reference-value test: check the loss against a hand-derived value.

        The reference is plain softmax cross-entropy over the cosine
        similarity matrix, computed independently of ``_compute``/``F.cross_entropy``.
        """
        # Two already-unit-norm, non-trivial vectors (3-4-5 triangle ratios)
        # so the cosine similarities are exact rationals, not floating noise.
        l_proj = torch.tensor([[0.6, 0.8], [0.8, 0.6]])
        ab_proj = torch.tensor([[0.6, 0.8], [0.8, 0.6]])
        temperature = 1.0

        # logits[i, j] = l_proj[i] . ab_proj[j] / temperature (both directions
        # are identical here since l_proj == ab_proj and the matrix is
        # symmetric: diag=1.0, off-diag=0.96).
        logit_pos, logit_neg = 1.0, 0.96
        # Cross entropy for row 0 targeting index 0 (and, by symmetry, every
        # row targeting its own index): -log(softmax(row)[target]).
        import math

        expected_per_direction = -math.log(
            math.exp(logit_pos) / (math.exp(logit_pos) + math.exp(logit_neg))
        )
        expected = expected_per_direction  # both directions equal by symmetry

        actual = forward_module._cmc_bidirectional_loss(
            CLIPLoss(temperature=temperature), l_proj, ab_proj
        )
        assert torch.allclose(actual, torch.tensor(expected), atol=1e-5), (
            actual.item(),
            expected,
        )


# ---------------------------------------------------------------------------
# CMC method class — forward(batch, stage) delegates to forward.cmc
# ---------------------------------------------------------------------------


def _two_view_batch(batch_size=2, label=True):
    g = torch.Generator().manual_seed(0)
    l_view = {"image": torch.randn(batch_size, 1, 32, 32, generator=g)}
    ab_view = {"image": torch.randn(batch_size, 2, 32, 32, generator=g)}
    if label:
        labels = torch.arange(batch_size) % 2
        l_view["label"] = labels
        ab_view["label"] = labels
    return {"views": [l_view, ab_view]}


class TestCMCMethodClass:
    """Tests for the ``CMC`` method class, which delegates to ``forward.cmc``."""

    def _model(self, **kwargs):
        defaults = dict(
            encoder_name="resnet18",
            low_resolution=True,
            projector_dims=(16,),
            queue_length=8,
        )
        defaults.update(kwargs)
        return M.CMC(**defaults)

    def test_forward_signature_is_batch_stage(self):
        """CMC.forward must take (batch, stage), not the old (view1, view2).

        This matches how ``Module.training_step`` calls it:
        ``self(batch, stage="fit")``.
        """
        model = self._model()
        model.train()
        out = model(_two_view_batch(), stage="fit")
        assert isinstance(out, dict)
        assert "loss" in out and "embedding" in out

    def test_forward_backward(self):
        model = self._model()
        model.train()
        out = model(_two_view_batch(), stage="fit")
        loss = out["loss"]
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, "no parameter received a gradient"
        assert any(g.abs().sum() > 0 for g in grads)

    def test_eval_mode_no_loss(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            out = model(_two_view_batch(), stage="validate")
        assert "loss" not in out
        assert out["embedding"].shape[0] == 2

    def test_delegates_to_forward_cmc_not_a_reimplementation(self):
        """CMC.forward must call ``forward.cmc`` rather than duplicate its logic.

        Patches it out and confirms it's actually used.
        """
        model = self._model()
        model.train()
        batch = _two_view_batch()
        sentinel = {"loss": torch.tensor(0.0), "embedding": torch.zeros(2, 4)}
        called_with = {}

        def fake_cmc(self, b, stage):
            called_with["self"] = self
            called_with["batch"] = b
            called_with["stage"] = stage
            return sentinel

        import stable_pretraining.methods.cmc as cmc_module

        original = cmc_module._cmc_forward
        cmc_module._cmc_forward = fake_cmc
        try:
            out = model(batch, stage="fit")
        finally:
            cmc_module._cmc_forward = original

        assert out is sentinel
        assert called_with["self"] is model
        assert called_with["stage"] == "fit"

    def test_memory_bank_disabled_when_queue_length_zero(self):
        model = self._model(queue_length=0)
        assert not hasattr(model, "queue_l")
        assert not hasattr(model, "queue_ab")
        model.train()
        out = model(_two_view_batch(), stage="fit")
        out["loss"].backward()  # must still work without a bank

    def test_memory_bank_fills_up_over_steps(self):
        model = self._model(queue_length=8)
        model.train()
        for _ in range(5):
            model(_two_view_batch(), stage="fit")
        assert model.queue_l.filled.item()
        assert model.queue_l.get().shape == (8, 16)

    def test_checkpoint_roundtrip_restores_memory_bank(self):
        """The memory bank is a buffer, so it must round-trip through state_dict.

        Checkpoint resume (see ``TestCMCThroughManager`` below) relies on
        exactly this round-trip.
        """
        model = self._model(queue_length=8)
        model.train()
        for _ in range(5):
            model(_two_view_batch(), stage="fit")

        restored = self._model(queue_length=8)
        restored.load_state_dict(model.state_dict())
        assert torch.allclose(restored.queue_l.get(), model.queue_l.get())
        assert torch.allclose(restored.queue_ab.get(), model.queue_ab.get())


# ---------------------------------------------------------------------------
# Lab/CLIP loss internals already covered elsewhere:
#   - RGBToLabViews / _rgb_to_lab reference values: test_transforms.py
#   - cross-GPU / memory-bank-stays-local DDP correctness: test_collectives_dist.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# End-to-end: training CMC through spt.Manager, with checkpoint resume
# ---------------------------------------------------------------------------


class _TinyCMCDataset(torch.utils.data.Dataset):
    def __init__(self, n=8):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx)
        label = torch.tensor(idx % 2)
        return {
            "views": [
                {"image": torch.randn(1, 32, 32, generator=g), "label": label},
                {"image": torch.randn(2, 32, 32, generator=g), "label": label},
            ]
        }


def _cmc_loader(n=8, batch_size=2):
    return torch.utils.data.DataLoader(
        _TinyCMCDataset(n), batch_size=batch_size, drop_last=True
    )


def _tiny_cmc_model():
    torch.manual_seed(0)
    return M.CMC(
        encoder_name="resnet18",
        low_resolution=True,
        projector_dims=(16,),
        queue_length=8,
    )


def _cpu_trainer(max_epochs, **kwargs):
    return pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _reset_spt_config():
    cfg = get_config()
    cfg.reset()
    yield
    cfg.reset()


class TestCMCThroughManager:
    """CMC trains through spt.Manager end-to-end and resumes from a checkpoint."""

    def test_trains_through_manager(self, tmp_path):
        spt_set(cache_dir=str(tmp_path / "cache"))
        model = _tiny_cmc_model()
        trainer = _cpu_trainer(max_epochs=1)
        manager = spt.Manager(
            trainer=trainer,
            module=model,
            data=spt.data.DataModule(train=_cmc_loader()),
            seed=0,
        )
        manager()

        assert trainer.global_step > 0
        ckpt = manager._run_dir / "checkpoints" / "last.ckpt"
        assert ckpt.is_file(), "Manager should have written a checkpoint"
        assert model.queue_l.pointer.item() > 0 or model.queue_l.filled.item()

    def test_resumes_from_checkpoint(self, tmp_path):
        spt_set(cache_dir=str(tmp_path / "cache"))

        model = _tiny_cmc_model()
        trainer = _cpu_trainer(max_epochs=1)
        manager = spt.Manager(
            trainer=trainer,
            module=model,
            data=spt.data.DataModule(train=_cmc_loader()),
            seed=0,
        )
        manager()
        ckpt_path = manager._run_dir / "checkpoints" / "last.ckpt"
        assert ckpt_path.is_file()
        step_after_first_run = trainer.global_step
        bank_after_first_run = model.queue_l.get().clone()

        # The checkpoint itself must contain the trained memory bank (not an
        # empty/freshly-initialized one) under the model's state_dict.
        saved = torch.load(ckpt_path, weights_only=False)
        fresh_model = _tiny_cmc_model()
        fresh_model.load_state_dict(saved["state_dict"])
        assert torch.allclose(fresh_model.queue_l.get(), bank_after_first_run)

        resumed_model = _tiny_cmc_model()
        resumed_trainer = _cpu_trainer(max_epochs=2)
        resumed_manager = spt.Manager(
            trainer=resumed_trainer,
            module=resumed_model,
            data=spt.data.DataModule(train=_cmc_loader()),
            ckpt_path=str(ckpt_path),
            weights_only=False,
            seed=0,
        )
        resumed_manager()

        # Training continued from where the checkpoint left off (global_step
        # did not reset to 0 and restart from epoch 0).
        assert resumed_trainer.global_step > step_after_first_run
