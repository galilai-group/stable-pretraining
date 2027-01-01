"""Public functions that no other unit test runs."""

import pytest
import torch
from torch import nn

from stable_pretraining.methods import FAMILIES, Method, _registry
from stable_pretraining.methods.lehami import SeparableHamiltonianFlow
from stable_pretraining.utils import FullGatherLayer

pytestmark = pytest.mark.unit


def test_list_methods_covers_every_package_once():
    methods = _registry.list_methods()
    assert len(set(methods)) == len(methods)
    assert all(issubclass(method, Method) for method in methods)
    assert {m.__module__.split(".")[2] for m in methods} == set(
        _registry.package_names()
    )
    names = [method.meta.name.lower() for method in methods]
    assert names == sorted(names)

    by_family = [m for family in FAMILIES for m in _registry.list_methods(family)]
    assert set(by_family) == set(methods) and len(by_family) == len(methods)
    with pytest.raises(ValueError, match="unknown family"):
        _registry.list_methods("not-a-family")


def test_resolve_finds_methods_by_name():
    from stable_pretraining.methods import SimCLR

    assert _registry.resolve("SimCLR") is SimCLR
    with pytest.raises(AttributeError, match="NotAMethod"):
        _registry.resolve("NotAMethod")


def test_siglip_encoders_match_the_training_embeddings():
    from stable_pretraining.tests.methods.siglip import smoke

    model, batch = smoke.build().eval(), smoke.make_batch("fit")
    with torch.no_grad():
        out = model(batch, stage="validate")
        image = model.encode_image(batch["image"])
        text = model.encode_text(batch["tokenized_prompt"])
        loss = model.siglip_loss(image, text)
    torch.testing.assert_close(image, out["image_embeds"])
    torch.testing.assert_close(text, out["text_embeds"])
    torch.testing.assert_close(loss, out["loss"])
    torch.testing.assert_close(image.norm(dim=-1), torch.ones(len(image)))


def test_siglip_passes_the_attention_mask_to_the_text_encoder():
    from stable_pretraining.methods import SigLIP

    class MeanOfVisibleTokens(nn.Module):
        def forward(self, input_ids, attention_mask):
            weights = attention_mask.float()
            return (input_ids * weights).sum(1, keepdim=True).expand(-1, 2)

    model = SigLIP(vision_encoder=nn.Identity(), text_encoder=MeanOfVisibleTokens())
    tokens, mask = torch.tensor([[1, 2, -9]]), torch.tensor([[1, 1, 0]])
    batch = {"tokenized_prompt": tokens, "attention_mask": mask}
    for text in (
        model.encode_text(tokens, mask),
        model(batch, stage="validate")["text_embeds"],
    ):
        torch.testing.assert_close(text, torch.full((1, 2), 0.5**0.5))


@pytest.mark.parametrize("drop_prob", [0.0, 0.5])
def test_capi_residuals_agree(drop_prob):
    """The fast residual, which skips dropped samples, matches the simple one."""
    from stable_pretraining.backbone.capi import EfficientResidual, NaiveResidual

    torch.manual_seed(0)
    norm, fn = nn.LayerNorm(4), nn.Linear(4, 4)
    naive = NaiveResidual(drop_prob, norm, fn)
    efficient = EfficientResidual(drop_prob, norm, fn)
    x = torch.randn(6, 3, 4)
    branch = fn(norm(x))
    torch.testing.assert_close(naive.eval()(x), x + branch)
    torch.testing.assert_close(efficient.eval()(x), x + branch)

    # In training a sample gets either nothing or the rescaled branch.
    scale = 1 / (1 - drop_prob)
    for residual in (naive, efficient):
        added = residual.train()(x) - x
        for sample, full in zip(added, scale * branch):
            kept = torch.allclose(sample, full, atol=1e-5)
            assert kept or (drop_prob and torch.allclose(sample, torch.zeros(3, 4)))


def test_leapfrog_keeps_the_energy():
    """The energy error of a leapfrog step is of third order in the step size."""
    torch.manual_seed(0)
    flow = SeparableHamiltonianFlow(4, action_dim=2, hidden_dim=16).double()
    q, p, u = torch.randn(3, 5, 4, dtype=torch.float64)
    u = u[:, :2]

    def error(dt):
        flow.dt = dt
        with torch.no_grad():
            return (flow.energy(*flow(q, p, u), u) - flow.energy(q, p, u)).abs().max()

    assert error(0.05) < 1e-4
    assert error(0.1) / error(0.05) == pytest.approx(8, rel=0.3)


def test_nepa_base_has_the_released_size():
    from stable_pretraining.methods.nepa.method import nepa_base_patch14

    model = nepa_base_patch14(img_size=28).eval()
    assert (model.embed_dim, model.patch_size, len(model.blocks)) == (768, 14, 12)
    with torch.no_grad():
        assert model.get_dense_features(torch.randn(1, 3, 28, 28)).shape == (1, 4, 768)


def test_gather_layer_without_distributed_keeps_values_and_gradients():
    x = torch.randn(3, 2, requires_grad=True)
    out = FullGatherLayer.apply(x)
    torch.testing.assert_close(out, x[None])
    weights = torch.randn(1, 3, 2)
    (out * weights).sum().backward()
    torch.testing.assert_close(x.grad, weights[0])
