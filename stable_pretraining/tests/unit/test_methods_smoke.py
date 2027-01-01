"""Smoke tests for every method in ``stable_pretraining.methods``.

Each test instantiates the method with the smallest reasonable
configuration on CPU, runs a single forward + backward pass on dummy
input, and asserts:

* the loss is finite,
* the loss has a working ``.backward()``,
* at least one parameter received a non-zero gradient.

No optimisation, no real data, no GPU. Intended to catch wiring
regressions in the method classes (shape mismatches, missing kwargs,
broken loss imports, etc.).
"""

from typing import Tuple

import pytest
import timm
import torch
from timm.models import save_for_hf

import stable_pretraining.methods as M

pytestmark = pytest.mark.unit


# --- helpers -------------------------------------------------------------

# A small ViT keeps CPU runtime under a few seconds per test. Most methods
# only need 2 examples to exercise the loss path.
TINY_VIT = "vit_tiny_patch16_224"  # 192-d, 12 layers, 5.5M params
B = 2
C, H, W = 3, 224, 224


def _two_views() -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return (
        torch.randn(B, C, H, W, generator=g),
        torch.randn(B, C, H, W, generator=g),
    )


def _assert_loss_and_backward(model: torch.nn.Module, output) -> None:
    """Loss must be a finite scalar with a working ``.backward()``."""
    loss = output.loss
    assert loss is not None, "method returned None loss"
    assert loss.ndim == 0, f"loss must be scalar, got shape {tuple(loss.shape)}"
    assert torch.isfinite(loss), f"loss must be finite, got {loss.item()}"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert any(g.abs().sum() > 0 for g in grads), (
        "all gradients are zero — backward path is broken"
    )


# --- two-view methods (forward(view1, view2)) ----------------------------

TWO_VIEW_METHODS = [
    ("ADNCE", {"projector_dims": (256, 64)}),
    (
        "All4One",
        {
            "projector_dims": (256, 256, 64),
            "predictor_hidden_dim": 256,
            "queue_size": 32,
        },
    ),
    ("AlignUniform", {"projector_dims": (256, 256, 64)}),
    ("BarlowTwins", {"projector_dims": (256, 256, 256)}),
    ("BayesNCL", {"projector_dims": (256, 64)}),
    ("BYOL", {"projector_dims": (512, 64), "predictor_dims": (512, 64)}),
    ("CMAE", {"projector_dim": 64}),
    ("DirectCLR", {"subspace_dim": 64}),
    ("CPLearn", {"projector_dim": 64, "dictionary_size": 256}),
    ("CorInfoMax", {"projector_dims": (256, 64)}),
    ("DCL", {"projector_dims": (256, 256, 64)}),
    ("DenseCL", {"projector_dims": (256, 64), "queue_length": 32}),
    ("DirectPred", {"projector_dims": (512, 64)}),
    ("FroSSL", {"projector_dims": (256, 256, 64)}),
    ("LpJEPA", {"projector_dims": (256, 256, 256), "n_slices": 64}),
    ("HCL", {"projector_dims": (256, 64)}),
    ("LambdaJEPA", {"projector_dims": (256, 64)}),
    ("MMCR", {"projector_dims": (256, 64)}),
    (
        "JEM",
        {"projector_dims": (64, 64, 16), "num_categories": 32, "structure_dim": 16},
    ),
    ("MEC", {"projector_dims": (64, 64, 64), "predictor_hidden_dim": 32}),
    ("MoCov2", {"projector_dims": (256, 64), "queue_length": 32}),
    ("MoCov3", {"projector_dims": (512, 512, 64), "predictor_hidden_dim": 512}),
    (
        "MSF",
        {"projector_dims": (256, 64), "queue_length": 32, "predictor_hidden_dim": 256},
    ),
    (
        "NNCLR",
        {"projector_dims": (256, 64), "queue_length": 32, "predictor_hidden_dim": 256},
    ),
    ("PIRL", {"projector_dim": 32, "queue_length": 32, "jigsaw_grid": 4}),
    ("SFRIK", {"projector_dims": (256, 256, 256)}),
    ("ReSSL", {"projector_dims": (256, 64), "queue_length": 32}),
    ("RINCE", {"projector_dims": (256, 256, 64)}),
    ("ReSA", {"projector_dims": (256, 256, 64)}),
    ("PolyView", {"projector_dims": (256, 256, 64)}),
    ("SimCLR", {"projector_dims": (256, 256, 64)}),
    ("FlatNCE", {"projector_dims": (256, 256, 64)}),
    ("SimCo", {"projector_dims": (256, 64)}),
    ("SimSiam", {"projector_dim": 256, "predictor_hidden_dim": 64}),
    ("SpectralCL", {"projector_dims": (256, 64)}),
    ("SSLEY", {"projector_dims": (256, 256, 64)}),
    ("TiCO", {"projector_dims": (256, 64)}),
    ("TWIST", {"projector_dims": (256, 256, 64)}),
    ("VICReg", {"projector_dims": (256, 256, 256)}),
    ("VIbCReg", {"projector_dims": (256, 256), "iternorm_groups": 8}),
    ("VICRegL", {"projector_dim": 256}),
    ("WMSE", {"projector_dims": (256, 32), "eps": 1e-1}),
]


@pytest.mark.parametrize("method_name,kwargs", TWO_VIEW_METHODS)
def test_two_view_method_forward_backward(method_name: str, kwargs: dict) -> None:
    cls = getattr(M, method_name)
    model = cls(encoder_name=TINY_VIT, **kwargs)
    model.train()
    v1, v2 = _two_views()
    output = model(v1, v2)
    _assert_loss_and_backward(model, output)


# --- single-view masked methods (forward(images)) ------------------------

MASKED_METHODS = [
    ("BEiT", {"vocab_size": 256}),
    (
        "CrossMAE",
        {
            "decoder_embed_dim": 64,
            "decoder_depth": 2,
            "decoder_num_heads": 2,
            "mask_ratio": 0.5,
            "kept_mask_ratio": 0.5,
        },
    ),
    ("Data2Vec", {"top_k_blocks": 2, "mask_ratio": 0.5}),
    ("MaskFeat", {"mask_ratio": 0.5}),
    ("SimMIM", {"mask_ratio": 0.5}),
    ("iGPT", {}),
    ("LFR", {"num_projectors": 2, "target_dim": 32, "predictor_hidden_dim": 16}),
]


@pytest.mark.parametrize("method_name,kwargs", MASKED_METHODS)
def test_masked_method_forward_backward(method_name: str, kwargs: dict) -> None:
    cls = getattr(M, method_name)
    model = cls(encoder_name=TINY_VIT, **kwargs)
    model.train()
    v, _ = _two_views()
    output = model(v)
    _assert_loss_and_backward(model, output)


# --- multi-crop self-distillation methods --------------------------------

MULTICROP_METHODS = [
    ("DINO", {"n_prototypes": 256, "encoder_kwargs": {"dynamic_img_size": True}}),
    ("iBOT", {"n_cls_prototypes": 256, "n_patch_prototypes": 64, "mask_ratio": 0.3}),
    ("DINOv2", {"n_cls_prototypes": 256, "n_patch_prototypes": 64, "mask_ratio": 0.3}),
    ("SimDINOv2", {"projector_dims": (256, 64)}),
    (
        "DINOv3",
        {
            "n_cls_prototypes": 256,
            "n_patch_prototypes": 64,
            "mask_ratio": 0.3,
            "n_register_tokens": 2,
        },
    ),
]


@pytest.mark.parametrize("method_name,kwargs", MULTICROP_METHODS)
def test_multicrop_method_forward_backward(method_name: str, kwargs: dict) -> None:
    cls = getattr(M, method_name)
    model = cls(encoder_name=TINY_VIT, **kwargs)
    model.train()
    v1, v2 = _two_views()
    output = model(global_views=[v1, v2])
    _assert_loss_and_backward(model, output)
    # Every multi-crop method emits teacher backbone CLS flattened over views,
    # i.e. ``(n_global_views * B, embed_dim)``.
    embed_dim = model.backbone.student.embed_dim
    assert output.embedding.shape == (2 * B, embed_dim)


# --- action-conditioned world models (forward(images[B, T], actions)) ---

WORLD_MODEL_METHODS = [
    (
        "SubJEPA",
        {
            "projector_dims": (256, 192),
            "action_dim": 2,
            "num_projections": 16,
            "predictor_depth": 1,
        },
    ),
]


@pytest.mark.parametrize("method_name,kwargs", WORLD_MODEL_METHODS)
def test_world_model_method_forward_backward(method_name: str, kwargs: dict) -> None:
    cls = getattr(M, method_name)
    model = cls(encoder_name=TINY_VIT, **kwargs)
    model.train()
    v1, v2 = _two_views()
    trajectory = torch.stack([v1, v2], dim=1)  # [B, T=2, C, H, W]
    actions = torch.randn(B, 1, kwargs["action_dim"])
    output = model(trajectory, actions)
    _assert_loss_and_backward(model, output)


# --- methods needing a custom call signature -----------------------------


def test_costar_forward_backward() -> None:
    """COSTAR accepts history dictionaries and keeps its EMA target detached."""
    generator = torch.Generator().manual_seed(7)
    model = M.COSTAR(
        covariate_dim=2,
        treatment_dim=1,
        outcome_dim=1,
        static_dim=1,
        d_model=4,
        num_heads=2,
        num_layers=1,
        max_relative_distance=2,
        ffn_hidden_dim=8,
        predictor_hidden_dim=8,
        dropout=0.0,
    )
    valid_mask = torch.arange(4)[None, :] < torch.tensor([4, 3, 2])[:, None]
    history = torch.randn(3, 4, 4, generator=generator)
    history[~valid_mask] = float("nan")
    batch = {
        "dynamic_history": history,
        "static_features": torch.randn(3, 1, generator=generator),
        "valid_mask": valid_mask,
    }
    target_before = {
        name: value.detach().clone()
        for name, value in model.momentum_encoder.state_dict().items()
    }
    model.train()

    output = model(batch, stage="fit")

    assert isinstance(output, dict)
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    for component in (model.encoder, model.predictor):
        gradients = [p.grad for p in component.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.abs().sum() > 0 for gradient in gradients)
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in model.momentum_encoder.parameters()
    )
    assert all(
        torch.equal(value, target_before[name])
        for name, value in model.momentum_encoder.state_dict().items()
    )

    # Canonical tensor API: two views -> COSTAROutput; one view -> eval embedding.
    views = (history, history + 0.1)
    out = model(*views, static_features=batch["static_features"], valid_mask=valid_mask)
    assert isinstance(out, M.costar.COSTAROutput)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss)
    assert out.embedding.shape == (3, 4)
    model.eval()
    out = model(
        history, static_features=batch["static_features"], valid_mask=valid_mask
    )
    assert out.loss.item() == 0 and out.embedding.shape == (3, 4)


def test_msn_forward_backward():
    model = M.MSN(
        encoder_name=TINY_VIT,
        n_prototypes=256,
        mask_ratio=0.5,
    )
    model.train()
    v1, v2 = _two_views()
    output = model(v1, v2)
    _assert_loss_and_backward(model, output)


def test_ts2vec_forward_backward():
    """TS2Vec takes time series [B, T, C]: two contexts sharing ``overlap`` steps."""
    model = M.TS2Vec(input_dims=3, output_dims=16, hidden_dims=8, depth=2)
    model.train()
    series = torch.randn(B, 32, 3, generator=torch.Generator().manual_seed(0))
    output = model(series[:, :20], series[:, 8:], overlap=12)
    _assert_loss_and_backward(model, output)


def test_diet_forward_backward():
    model = M.DIET(encoder_name=TINY_VIT, num_samples=8)
    model.train()
    v, _ = _two_views()
    output = model(v, torch.arange(B))
    _assert_loss_and_backward(model, output)


@pytest.mark.parametrize("loss", ["geometric", "arithmetic", "sufficient_statistics"])
def test_poly_view_forward_backward_three_views(loss: str):
    model = M.PolyView(encoder_name=TINY_VIT, projector_dims=(256, 256, 64), loss=loss)
    model.train()
    v1, v2 = _two_views()
    output = model(v1, v2, v1.flip(-1))
    assert output.embedding.shape == (3 * B, model.embed_dim)
    assert "projection" not in output  # forward.poly_view returns no projection
    _assert_loss_and_backward(model, output)


def test_poly_view_accepts_backbone_module():
    # A pre-built nn.Module is used as the backbone as is, not rebuilt by timm.
    backbone = torch.nn.Sequential(
        torch.nn.Conv2d(C, 8, 3, padding=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
    )
    model = M.PolyView(encoder_name=backbone, projector_dims=(16, 8))
    assert model.backbone is backbone
    assert model.embed_dim == 8
    model.train()
    v1, v2 = _two_views()
    output = model(v1, v2, v1.flip(-1))
    assert output.embedding.shape == (3 * B, 8)
    _assert_loss_and_backward(model, output)


def test_poly_view_batch_dict_matches_tensor_call():
    # model(batch, stage=...) (the Manager path) runs forward.poly_view, which
    # must give the same loss and embedding as the tensor call.
    torch.manual_seed(0)
    backbone = torch.nn.Sequential(
        torch.nn.Conv2d(C, 8, 3, padding=1),
        torch.nn.BatchNorm2d(8),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
    )
    model = M.PolyView(encoder_name=backbone, projector_dims=(16, 8))
    model.train()
    v1, v2 = _two_views()
    views = [v1, v2, v1.flip(-1)]
    label = torch.zeros(B, dtype=torch.long)
    out = model(*views)
    batch = {"views": [{"image": v, "label": label} for v in views]}
    with torch.no_grad():
        result = model(batch, stage="fit")
        # OnlineProbe calls model(batch, stage) positionally.
        positional = model(batch, "fit")
    torch.testing.assert_close(result["loss"], out.loss)
    torch.testing.assert_close(result["embedding"], out.embedding)
    torch.testing.assert_close(positional["loss"], out.loss)
    torch.testing.assert_close(positional["embedding"], out.embedding)
    assert result["label"].shape == (3 * B,)
    with pytest.raises(ValueError, match="needs a stage"):
        model(batch)


def test_pmsn_forward_backward():
    model = M.PMSN(
        encoder_name=TINY_VIT,
        n_prototypes=256,
        mask_ratio=0.5,
    )
    model.train()
    v1, v2 = _two_views()
    output = model(view1=v1, view2=v2)
    _assert_loss_and_backward(model, output)


def test_sce_forward_backward():
    """SCE with a queue filled by one previous step.

    The loss only uses keys queued by earlier steps; the queue starts empty,
    so the first step's loss is exactly 0.
    """
    model = M.SCE(encoder_name=TINY_VIT, projector_dims=(256, 64), queue_length=32)
    model.train()
    v1, v2 = _two_views()
    with torch.no_grad():
        model(v1, v2)
    output = model(v1, v2)
    _assert_loss_and_backward(model, output)


def test_cmc_forward_backward():
    """CMC's two views are the 1-channel L and 2-channel ab Lab channels."""
    model = M.CMC(encoder_name=TINY_VIT, projector_dims=(64,), queue_length=32)
    model.train()
    g = torch.Generator().manual_seed(0)
    l_view = torch.randn(B, 1, H, W, generator=g)
    ab_view = torch.randn(B, 2, H, W, generator=g)
    output = model(l_view, ab_view)
    _assert_loss_and_backward(model, output)

    model.eval()
    with torch.no_grad():
        output = model(torch.cat([l_view, ab_view], dim=1))
    assert output.loss is None
    assert output.embedding.shape == (B, 2 * model.embed_dim)


def test_pcl_forward_backward():
    """PCL needs queued keys: with an empty queue the InfoNCE loss is zero."""
    model = M.PCL(encoder_name=TINY_VIT, projector_dims=(256, 64), queue_length=32)
    model.train()
    g = torch.Generator().manual_seed(2)
    model.queue.append(torch.nn.functional.normalize(torch.randn(8, 64, generator=g)))
    v1, v2 = _two_views()
    output = model(v1, v2)
    _assert_loss_and_backward(model, output)


def test_swav_forward_backward_two_view():
    """SwAV's compatibility 2-view forward (no multi-crop)."""
    model = M.SwAV(
        encoder_name=TINY_VIT,
        projector_dims=(256, 64),
        n_prototypes=64,
        dynamic_img_size=True,
    )
    model.train()
    v1, v2 = _two_views()
    output = model(v1, v2)
    _assert_loss_and_backward(model, output)


def test_swav_forward_backward_multicrop():
    """SwAV's full multi-crop path with 2 global + 2 local views."""
    model = M.SwAV(
        encoder_name=TINY_VIT,
        projector_dims=(256, 64),
        n_prototypes=64,
        dynamic_img_size=True,
    )
    model.train()
    v1, v2 = _two_views()
    g = torch.Generator().manual_seed(1)
    local1 = torch.randn(B, C, 96, 96, generator=g)
    local2 = torch.randn(B, C, 96, 96, generator=g)
    output = model(global_views=[v1, v2], local_views=[local1, local2])
    _assert_loss_and_backward(model, output)


def test_flip_forward_backward():
    """FLIP pairs images with token IDs; the text encoder is user-supplied."""

    class _Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(32, 16)

        def forward(self, input_ids, attention_mask=None):
            return self.embedding(input_ids).mean(1)

    model = M.FLIP(
        encoder_name=TINY_VIT,
        text_encoder=_Text(),
        text_dim=16,
        projector_dim=32,
        mask_ratio=0.5,
    )
    model.train()
    v, _ = _two_views()
    tokens = torch.randint(0, 32, (B, 6), generator=torch.Generator().manual_seed(3))
    output = model(v, tokens)
    _assert_loss_and_backward(model, output)


def test_ijepa_forward_backward():
    model = M.IJEPA(
        model_or_model_name=TINY_VIT,
        predictor_embed_dim=64,
        predictor_depth=2,
        num_targets=2,
    )
    model.train()
    v, _ = _two_views()
    output = model(v)
    _assert_loss_and_backward(model, output)


def test_iwm_forward_backward():
    model = M.IWM(
        encoder_name=TINY_VIT,
        predictor_embed_dim=64,
        predictor_depth=2,
        num_targets=2,
    )
    model.train()
    source, target = _two_views()
    action = torch.randn(B, 7, generator=torch.Generator().manual_seed(2))
    output = model(source, target, action)
    _assert_loss_and_backward(model, output)


@pytest.mark.parametrize("method_name", ["IJEPA", "IWM"])
def test_pretrained_encoder_is_not_rescaled(method_name, tmp_path):
    reference = timm.create_model(TINY_VIT, num_classes=0)
    save_for_hf(reference, tmp_path)  # lets pretrained=True load offline
    name = f"local-dir:{tmp_path}"

    def build(encoder, pretrained):
        torch.manual_seed(0)
        cls = getattr(M, method_name)
        return cls(encoder, predictor_depth=2, pretrained=pretrained)

    by_name = build(name, True)
    by_module = build(timm.create_model(name, pretrained=True, num_classes=0), True)
    for model in (by_name, by_module):
        for encoder in (model.encoder.student, model.encoder.teacher):
            for key, value in reference.state_dict().items():
                assert torch.equal(encoder.vit.state_dict()[key], value), key
    # the predictor starts from random weights either way, so it is still rescaled
    from_scratch = build(name, False).predictor.state_dict()
    for key, value in by_name.predictor.state_dict().items():
        assert torch.equal(value, from_scratch[key]), key


def test_point_jepa_forward_backward():
    """Point-JEPA takes XYZ point clouds [B, N, 3] instead of images."""
    model = M.PointJEPA(
        num_groups=8,
        group_size=8,
        embed_dim=48,
        encoder_depth=1,
        encoder_heads=3,
        predictor_dim=24,
        predictor_depth=1,
        predictor_heads=3,
    )
    model.train()
    points = torch.randn(B, 64, 3, generator=torch.Generator().manual_seed(0))
    output = model(points)
    _assert_loss_and_backward(model, output)


def test_mae_forward_backward():
    model = M.MAE(
        model_or_model_name=TINY_VIT,
        decoder_embed_dim=64,
        decoder_depth=2,
        decoder_num_heads=2,
        mask_ratio=0.5,
    )
    model.train()
    v, _ = _two_views()
    output = model(v)
    _assert_loss_and_backward(model, output)


class _TinyWorldModel(torch.nn.Module):
    """Encoder + action-conditioned residual rollout for the RCaux smoke test."""

    def __init__(self, obs_dim: int = 4, act_dim: int = 2, dim: int = 8):
        super().__init__()
        self.encoder = torch.nn.Linear(obs_dim, dim)
        self.dynamics = torch.nn.Linear(dim + act_dim, dim)

    def forward(self, batch: dict) -> dict:
        z = self.encoder(batch["observation"])
        out = {"embedding": z}
        if self.training:
            state, preds = z[:, 0], []
            for t in range(batch["action"].shape[1]):
                state = state + self.dynamics(
                    torch.cat((state, batch["action"][:, t]), dim=-1)
                )
                preds.append(state)
            out["prediction"] = torch.stack(preds, dim=1)
        return out


def test_rcaux_forward_backward():
    model = M.RCaux(
        _TinyWorldModel(), embedding_dim=8, max_horizon=3, hidden_dim=16, horizon_dim=4
    )
    model.log = lambda *args, **kwargs: None  # no Trainer attached
    model.train()
    g = torch.Generator().manual_seed(0)
    batch = {
        "observation": torch.randn(B + 1, 4, 4, generator=g),
        "action": torch.randn(B + 1, 3, 2, generator=g),
    }
    output = model(batch, "fit")
    loss = output["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.world_model.encoder.weight.grad.abs().sum() > 0
    assert model.world_model.dynamics.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        output = model(batch, stage="validate")
    assert "loss" not in output and output["embedding"].shape == (B + 1, 4, 8)


def test_lejepa_forward_backward():
    model = M.LeJEPA(
        encoder_name=TINY_VIT,
        n_slices=64,
        n_points=5,
    )
    model.train()
    v1, v2 = _two_views()
    g = torch.Generator().manual_seed(2)
    local1 = torch.randn(B, C, 96, 96, generator=g)
    output = model.forward(global_views=[v1, v2], local_views=[local1])
    _assert_loss_and_backward(model, output)


def test_lewm_forward_backward():
    """LeWM takes a [B, T, C, H, W] clip and [B, T, action_dim] actions."""
    model = M.LeWM(
        encoder_name=TINY_VIT,
        action_dim=6,
        projector_dims=(64, 32),
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=16,
        predictor_mlp_dim=64,
        sigreg_num_proj=64,
    )
    model.train()
    g = torch.Generator().manual_seed(3)
    clip = torch.randn(B, 4, C, H, W, generator=g)
    action = torch.randn(B, 4, 6, generator=g)
    output = model(clip, action)
    _assert_loss_and_backward(model, output)


def test_visreg_forward_backward():
    model = M.VISReg(
        encoder_name=TINY_VIT,
        num_projections=64,
    )
    model.train()
    v1, v2 = _two_views()
    g = torch.Generator().manual_seed(2)
    local1 = torch.randn(B, C, 96, 96, generator=g)
    output = model.forward(global_views=[v1, v2], local_views=[local1])
    _assert_loss_and_backward(model, output)


def test_siglip_forward_backward():
    """SigLIP with tiny custom towers; the HF towers are covered in test_siglip.py."""

    class _TinyText(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.EmbeddingBag(50, 16)

        def forward(self, input_ids, attention_mask=None):
            return self.emb(input_ids)

    vision = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(C * H * W, 16))
    model = M.SigLIP(vision_encoder=vision, text_encoder=_TinyText())
    model.train()
    v1, _ = _two_views()
    ids = torch.randint(0, 50, (B, 8), generator=torch.Generator().manual_seed(1))
    output = model(images=v1, input_ids=ids)
    _assert_loss_and_backward(model, output)


def test_lehami_forward_backward():
    """LeHami trains on clips ``[B, T, C, H, W]`` (``T >= 7``) with actions."""
    model = M.LeHami(
        encoder_name=TINY_VIT,
        projector_dims=(64, 8),
        action_dim=2,
        flow_hidden_dim=32,
        n_slices=16,
    )
    model.train()
    g = torch.Generator().manual_seed(3)
    video = torch.randn(B, 7, C, H, W, generator=g)
    actions = torch.randn(B, 6, 2, generator=g)
    output = model(video, actions)
    _assert_loss_and_backward(model, output)


def test_local_dim_forward_backward():
    """LocalDIM: single view, local map from a timm ResNet stage."""
    model = M.LocalDIM(
        encoder_name="resnet18",
        local_layer="layer3",
        critic_dim=32,
        prior_hidden_dims=(16, 8),
        low_resolution=True,
    )
    model.train()
    g = torch.Generator().manual_seed(0)
    images = torch.randn(B, C, 32, 32, generator=g)
    output = model(images)
    assert output["layer3"].shape == (B, 256, 8, 8)  # local map, by layer name
    _assert_loss_and_backward(model, output)


def test_equimod_forward_backward():
    """EquiMod's tensor path: un-augmented images, two views, their parameters."""
    model = M.EquiMod(
        encoder_name=TINY_VIT,
        projector_dims=(256, 64),
        equi_projector_dims=(256, 64),
        param_projector_dims=(32,),
    )
    model.train()
    v1, v2 = _two_views()
    g = torch.Generator().manual_seed(4)
    original = torch.randn(B, C, H, W, generator=g)
    output = model(
        v1,
        v2,
        original=original,
        params1=torch.randn(B, 15, generator=g),
        params2=torch.randn(B, 15, generator=g),
    )
    _assert_loss_and_backward(model, output)


def test_mim_refiner_forward_backward():
    """MIM-Refiner takes a pre-built encoder; just pass a fresh timm ViT."""
    import timm

    encoder = timm.create_model(TINY_VIT, num_classes=0, pretrained=False)
    model = M.MIMRefiner(
        pretrained_encoder=encoder,
        n_cls_prototypes=128,
        n_patch_prototypes=32,
        mask_ratio=0.3,
    )
    model.train()
    v1, v2 = _two_views()
    output = model(global_views=[v1, v2])
    _assert_loss_and_backward(model, output)


def test_levljepa_forward_backward():
    """LeVLJEPA takes injected image/text encoders and a paired batch dict."""
    from types import SimpleNamespace

    class _Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 32)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    import timm

    vision = timm.create_model(TINY_VIT, num_classes=0, pretrained=False)
    model = M.LeVLJEPA(
        vision_encoder=vision,
        text_encoder=_Text(),
        vision_dim=vision.num_features,
        text_dim=32,
        embedding_dim=64,
        pre_projection_dims=(128,),
        predictor_dims=(128,),
        num_projections=64,
    )
    model.train()
    v, _ = _two_views()
    batch = {
        "image": v,
        "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
    }
    output = model(batch, "fit")
    _assert_loss_and_backward(model, SimpleNamespace(loss=output["loss"]))


def test_rotnet_forward_backward():
    """RotNet's paper NIN on CIFAR-sized images, plus a timm encoder."""
    model = M.RotNet(encoder_name="nin", num_blocks=4, feature_block=2)
    model.train()
    output = model(torch.randn(B, 3, 32, 32))
    _assert_loss_and_backward(model, output)

    model = M.RotNet(encoder_name=TINY_VIT)
    model.train()
    v, _ = _two_views()
    output = model(v)
    _assert_loss_and_backward(model, output)
    assert output.embedding.shape == (B, model.embed_dim)


# --- eval-mode passthrough ----------------------------------------------


@pytest.mark.parametrize(
    "method_name,kwargs",
    [
        ("SimCLR", {"projector_dims": (256, 256, 64)}),
        ("FlatNCE", {"projector_dims": (256, 256, 64)}),
        ("PolyView", {"projector_dims": (256, 256, 64)}),
        ("BYOL", {"projector_dims": (256, 64), "predictor_dims": (256, 64)}),
        ("VICReg", {"projector_dims": (256, 256, 256)}),
        ("IWM", {"predictor_embed_dim": 64, "predictor_depth": 2, "num_targets": 2}),
        ("VIbCReg", {"projector_dims": (256, 256), "iternorm_groups": 8}),
        ("LeHami", {"projector_dims": (64, 8), "flow_hidden_dim": 32, "n_slices": 16}),
        ("LFR", {"num_projectors": 2, "target_dim": 32, "predictor_hidden_dim": 16}),
        (
            "JEM",
            {"projector_dims": (64, 64, 16), "num_categories": 32, "structure_dim": 16},
        ),
        ("EquiMod", {"projector_dims": (256, 64), "equi_projector_dims": (256, 64)}),
        ("ReSA", {"projector_dims": (256, 256, 64)}),
    ],
)
def test_eval_mode_no_loss(method_name: str, kwargs: dict) -> None:
    """Eval-mode smoke: each method returns a usable embedding.

    The loss is ``None`` when the method computes none in eval mode, finite
    otherwise, and the embedding tensor must have the expected shape so the
    method is wireable into a probe.
    """
    cls = getattr(M, method_name)
    model = cls(encoder_name=TINY_VIT, **kwargs)
    model.eval()
    v, _ = _two_views()
    with torch.no_grad():
        output = model(v)
    assert output.loss is None or torch.isfinite(output.loss).all()
    assert output.embedding is not None and output.embedding.shape[0] == B


def test_capi_dict_method_forward_backward() -> None:
    """CAPI's dict API shares the smoke contract without a ModelOutput adapter."""
    model = M.CAPI(
        embed_dim=32,
        depth=1,
        num_heads=4,
        predictor_depth=1,
        patch_size=8,
        n_registers=4,
        num_clusters=8,
        total_steps=8,
        warmup_steps=1,
        drop_path_rate=0,
    )
    output = model({"image": torch.randn(2, 3, 32, 32)}, stage="train")
    loss = output["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.backbone.parameters()
    )


def test_equimod_dict_method_forward_backward() -> None:
    """EquiMod's dict API: a three-view batch in, a dict with the loss out."""
    model = M.EquiMod(
        encoder_name=TINY_VIT,
        projector_dims=(256, 64),
        equi_projector_dims=(256, 64),
        param_projector_dims=(32,),
    )
    v1, v2 = _two_views()
    g = torch.Generator().manual_seed(3)

    def augmented(image: torch.Tensor) -> dict:
        jitter = torch.cat(
            [
                torch.rand(B, 4, generator=g),
                torch.randperm(4, generator=g).repeat(B, 1),
            ],
            dim=1,
        )
        return {
            "image": image,
            "RandomResizedCrop": H * torch.rand(B, 4, generator=g),
            "RandomHorizontalFlip": torch.rand(B, generator=g) < 0.5,
            "ColorJitter": jitter,
            "RandomGrayscale": torch.rand(B, generator=g) < 0.2,
        }

    original = {"image": torch.randn(B, C, H, W, generator=g)}
    output = model({"views": [original, augmented(v1), augmented(v2)]}, stage="fit")
    loss = output["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert output["embedding"].shape[0] == 2 * B
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.backbone.parameters()
    )
