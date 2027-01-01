"""LeWM rollouts for several environments, each with its own candidate actions."""

import pytest
import torch
from torch import nn

from stable_pretraining.methods import LeWM
from stable_pretraining.methods.lewm.components.architecture import Block, Transformer

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def world_model():
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48, 16))
    model = LeWM(
        encoder,
        action_dim=3,
        projector_dims=(32, 8),
        predictor_depth=2,
        predictor_heads=2,
        predictor_dim_head=4,
        predictor_mlp_dim=16,
    )
    for param in model.model.predictor.parameters():
        nn.init.normal_(param, std=0.5)  # actions have no effect at initialization
    return model.model.eval()


def _problem(envs, candidates, context, horizon):
    generator = torch.Generator().manual_seed(0)
    pixels = torch.randn(envs, 1, context, 3, 8, 8, generator=generator)
    actions = torch.randn(envs, candidates, horizon, 3, generator=generator)
    return pixels.expand(-1, candidates, -1, -1, -1, -1), actions


@torch.no_grad()
def _rollout(world_model, pixels, actions):
    return world_model.rollout({"pixels": pixels}, actions)["predicted_emb"]


@pytest.mark.parametrize("envs, candidates", [(1, 4), (3, 1), (2, 5), (3, 3)])
@pytest.mark.parametrize("context, horizon", [(1, 5), (3, 5), (4, 4)])
def test_each_candidate_is_rolled_out_on_its_own(
    world_model, envs, candidates, context, horizon
):
    pixels, actions = _problem(envs, candidates, context, horizon)
    together = _rollout(world_model, pixels, actions)
    assert together.shape == (envs, candidates, horizon + 1, 8)
    for env in range(envs):
        for candidate in range(candidates):
            alone = _rollout(
                world_model,
                pixels[env : env + 1, candidate : candidate + 1],
                actions[env : env + 1, candidate : candidate + 1],
            )
            torch.testing.assert_close(
                together[env, candidate], alone[0, 0], rtol=1e-4, atol=1e-5
            )


@pytest.mark.parametrize("changed", [0, 2, 4])
def test_an_action_changes_only_later_frames(world_model, changed):
    """Action ``t`` leads from frame ``t`` to frame ``t + 1``."""
    pixels, actions = _problem(2, 3, context=1, horizon=5)
    before = _rollout(world_model, pixels, actions)
    actions[:, :, changed] += 1
    after = _rollout(world_model, pixels, actions)
    torch.testing.assert_close(after[:, :, : changed + 1], before[:, :, : changed + 1])
    difference = (after - before).abs().amax(-1)
    assert (difference[:, :, changed + 1] > 1e-4).all()


def test_plain_transformer_block_is_causal():
    """``Transformer`` without conditioning, which LeWM itself does not use."""
    torch.manual_seed(0)
    model = Transformer(8, 8, 8, 2, 2, 4, 16, block_class=Block).eval()
    x = torch.randn(3, 5, 8)
    changed = x.clone()
    changed[:, 3] = torch.randn(3, 8)
    with torch.no_grad():
        before, after = model(x), model(changed)
    torch.testing.assert_close(after[:, :3], before[:, :3])
    assert not torch.allclose(after[:, 3:], before[:, 3:])
