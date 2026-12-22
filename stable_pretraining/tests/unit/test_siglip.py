"""Unit tests for the SigLIP method class."""

import math
import os

import lightning as pl
import pytest
import torch
import torch.nn as nn
import torchmetrics
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining import forward
from stable_pretraining.methods import SigLIP

VOCAB, SEQ, IMG = 50, 8, 16


def _tiny_siglip_config():
    from transformers import SiglipConfig, SiglipTextConfig, SiglipVisionConfig

    vision = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=IMG,
        patch_size=8,
    )
    text = SiglipTextConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=SEQ,
    )
    return SiglipConfig(text_config=text.to_dict(), vision_config=vision.to_dict())


class _TinyText(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.emb = nn.EmbeddingBag(VOCAB, dim)

    def forward(self, input_ids, attention_mask=None):
        return self.emb(input_ids)


def _tiny_custom_model(**kwargs):
    vision = nn.Sequential(nn.Flatten(), nn.Linear(3 * IMG * IMG, 16))
    return SigLIP(vision_encoder=vision, text_encoder=_TinyText(16), **kwargs)


def _batch(b=4):
    return (
        torch.randn(b, 3, IMG, IMG),
        torch.randint(0, VOCAB, (b, SEQ)),
    )


class _Pairs(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(16, 3, IMG, IMG, generator=g)
        self.ids = torch.randint(0, VOCAB, (16, SEQ), generator=g)

    def __len__(self):
        return 16

    def __getitem__(self, i):
        return {
            "image": self.images[i],
            "tokenized_prompt": self.ids[i],
            "label": i % 2,
        }


@pytest.mark.unit
class TestSigLIP:
    """Construction, forward, and training-loop behavior of ``SigLIP``."""

    def test_hf_config_forward_and_backward(self, tmp_path):
        """Random-init towers from a HF config produce a loss that trains every part."""
        _tiny_siglip_config().save_pretrained(tmp_path)
        model = SigLIP(model_name=str(tmp_path))
        images, ids = _batch()

        out = model(images=images, input_ids=ids)
        out.loss.backward()

        assert out.loss.ndim == 0 and torch.isfinite(out.loss)
        assert torch.allclose(out.image_embeds.norm(dim=-1), torch.ones(4), atol=1e-5)
        assert torch.allclose(out.text_embeds.norm(dim=-1), torch.ones(4), atol=1e-5)
        for name in ("vision_model", "text_model", "siglip_loss"):
            grads = [p.grad for p in getattr(model, name).parameters()]
            assert any(g is not None and g.abs().sum() > 0 for g in grads), name
        assert model.siglip_loss.logit_scale.item() == pytest.approx(math.log(10))
        assert model.siglip_loss.logit_bias.item() == pytest.approx(-10.0)

    def test_pretrained_loads_checkpoint_logit_scale_and_bias(self, tmp_path):
        """pretrained=True copies the checkpoint's learned scale/bias into the loss."""
        from transformers import SiglipModel

        ckpt = SiglipModel(_tiny_siglip_config())
        with torch.no_grad():
            ckpt.logit_scale.fill_(4.5)
            ckpt.logit_bias.fill_(-12.5)
        ckpt.save_pretrained(tmp_path)

        model = SigLIP(model_name=str(tmp_path), pretrained=True)

        assert model.siglip_loss.logit_scale.item() == pytest.approx(4.5)
        assert model.siglip_loss.logit_bias.item() == pytest.approx(-12.5)
        ref = ckpt.vision_model.state_dict()
        for k, v in model.vision_model.state_dict().items():
            assert torch.equal(v, ref[k]), k

    def test_pretrained_requires_model_name(self):
        """pretrained=True without a checkpoint name is rejected."""
        with pytest.raises(ValueError, match="model_name"):
            SigLIP(pretrained=True)

    def test_custom_encoders_must_be_paired(self):
        """Passing only one custom encoder is rejected."""
        with pytest.raises(ValueError, match="both"):
            SigLIP(vision_encoder=nn.Identity())

    def test_pretrained_rejects_custom_encoders(self):
        """pretrained=True cannot be combined with custom encoders."""
        with pytest.raises(ValueError, match="pretrained"):
            _tiny_custom_model(pretrained=True)

    def test_single_modality_returns_embeddings_without_loss(self):
        """Embedding one modality returns zero loss and leaves the other None."""
        model = _tiny_custom_model().eval()
        images, ids = _batch()

        out = model(images=images)
        assert out.text_embeds is None
        assert out.image_embeds.shape == (4, 16)
        assert out.loss.item() == 0.0

        out = model(input_ids=ids)
        assert out.image_embeds is None
        assert out.text_embeds.shape == (4, 16)

        with pytest.raises(ValueError):
            model()

    def test_matches_siglip_loss_on_embeddings(self):
        """Method-class loss equals SigLIPLoss applied to its own embeddings."""
        from stable_pretraining.losses import SigLIPLoss

        torch.manual_seed(0)
        model = _tiny_custom_model(init_logit_scale=1.0, init_logit_bias=-2.0)
        images, ids = _batch()

        out = model(images=images, input_ids=ids)
        ref = SigLIPLoss(init_logit_scale=1.0, init_logit_bias=-2.0)(
            out.image_embeds, out.text_embeds
        )
        assert torch.allclose(out.loss, ref, atol=1e-6)

    def test_matches_float64_reference(self):
        """Class loss and gradients match an independent float64 SigLIP reference."""
        torch.manual_seed(0)
        model = _tiny_custom_model(init_logit_scale=1.5, init_logit_bias=-3.0)
        model = model.double()
        images, ids = _batch(6)
        images = images.double().requires_grad_()

        out = model(images=images, input_ids=ids)
        out.loss.backward()

        x = images.detach().clone().requires_grad_()
        with torch.no_grad():
            txt = model.text_model(ids)
        img = model.vision_model(x)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        logits = model.siglip_loss.logit_scale.detach().exp() * img @ txt.T
        logits = logits + model.siglip_loss.logit_bias.detach()
        labels = 2 * torch.eye(6, dtype=torch.float64) - 1
        ref = torch.log1p(torch.exp(-labels * logits)).sum() / 6
        ref.backward()

        assert torch.allclose(out.loss, ref, atol=1e-12, rtol=0)
        assert torch.allclose(images.grad, x.grad, atol=1e-12, rtol=0)
        assert torch.equal(
            out.image_embeds, torch.nn.functional.normalize(out.embedding, dim=-1)
        )

    def test_batch_dict_dispatch(self):
        """A batch dict with a stage (keyword or positional) runs ``forward.siglip``."""
        torch.manual_seed(0)
        model = _tiny_custom_model()
        model.log = lambda *args, **kwargs: None
        images, ids = _batch()
        batch = {"image": images, "tokenized_prompt": ids}

        tensors = model(images=images, input_ids=ids)
        expected = forward.siglip(model, batch, "fit")
        for state in (model(batch, stage="fit"), model(batch, "fit")):
            assert isinstance(state, dict)
            torch.testing.assert_close(state["loss"], tensors.loss)
            torch.testing.assert_close(state["loss"], expected["loss"])
            torch.testing.assert_close(state["embedding"], tensors.embedding)
            torch.testing.assert_close(state["image_embeds"], tensors.image_embeds)
            torch.testing.assert_close(state["text_embeds"], tensors.text_embeds)
        assert "loss" not in model(batch, stage="predict")
        with pytest.raises(ValueError, match="stage"):
            model(batch)

    def test_trains_with_manager_and_online_probe(self, monkeypatch):
        """The class trains directly with ``spt.Manager`` and an ``OnlineProbe``."""
        for key in list(os.environ):
            if key.startswith("SLURM_"):
                monkeypatch.delenv(key)
        torch.manual_seed(0)
        model = _tiny_custom_model()
        initial_bias = model.siglip_loss.logit_bias.item()
        probe = spt.callbacks.OnlineProbe(
            model,
            name="probe",
            input="embedding",
            target="label",
            probe=nn.Linear(16, 2),
            loss=nn.CrossEntropyLoss(),
            metrics={"acc": torchmetrics.classification.MulticlassAccuracy(2)},
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            callbacks=[probe],
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            num_sanity_val_steps=0,
        )
        spt.Manager(
            trainer=trainer,
            module=model,
            data=spt.data.DataModule(
                train=DataLoader(_Pairs(), batch_size=8, drop_last=True),
                val=DataLoader(_Pairs(), batch_size=8),
            ),
            seed=0,
        )()

        assert trainer.global_step == 2
        assert torch.isfinite(trainer.callback_metrics["validate/loss"])
        assert model.siglip_loss.logit_bias.item() != initial_bias

    def test_trains_with_lightning(self):
        """The class runs a plain Lightning fit loop on batch dicts."""
        torch.manual_seed(0)
        model = _tiny_custom_model()
        model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-2}}
        initial_bias = model.siglip_loss.logit_bias.item()

        trainer = pl.Trainer(
            max_epochs=2,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        loader = DataLoader(_Pairs(), batch_size=8)
        trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)

        assert torch.isfinite(trainer.callback_metrics["fit/loss_epoch"])
        assert "validate/loss" in trainer.callback_metrics
        assert model.siglip_loss.logit_bias.item() != initial_bias
