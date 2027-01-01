"""Tests for the LeWM method."""

import pytest
import torch
from torch import nn

from stable_pretraining.methods.lewm import LeWM, LeWMOutput
from stable_pretraining.methods.lewm.components.architecture import Attention

pytestmark = pytest.mark.unit


def _tiny_encoder():
    return nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48, 16))


def _make_method(**kwargs):
    defaults = dict(
        encoder_name=_tiny_encoder(),
        action_dim=3,
        projector_dims=(32, 8),
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=4,
        predictor_mlp_dim=16,
        predictor_dropout=0.0,
        sigreg_weight=0.09,
        sigreg_num_proj=32,
    )
    defaults.update(kwargs)
    return LeWM(**defaults)


def _clip(seed=0, b=4, t=4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, 3, 8, 8, generator=g), torch.randn(b, t, 3, generator=g)


def _sigreg_ref(z, A, knots=17):
    """Official LeWM SIGReg in float64: z [T, B, D], A [D, M] unit columns."""
    t = torch.linspace(0, 3, knots, dtype=torch.float64)
    phi = torch.exp(-t.square() / 2)
    x_t = (z @ A).unsqueeze(-1) * t
    err = (x_t.cos().mean(dim=1) - phi).square() + x_t.sin().mean(dim=1).square()
    return (2 * torch.trapezoid(err * phi, t, dim=-1) * z.size(1)).mean()


def test_lewm_forward_backward():
    """LeWM computes finite losses and propagates gradients to every part."""
    method = _make_method()
    method.train()
    pixels, action = _clip()

    output = method(pixels, action)

    assert isinstance(output, LeWMOutput)
    assert output.encoder_emb.shape == (4, 4, 16)
    assert output.embedding.shape == (4, 4, 8)
    assert output.prediction.shape == (4, 3, 8)
    for value in (output.pred_loss, output.sigreg_loss, output.loss):
        assert torch.isfinite(value)
    torch.testing.assert_close(
        output.loss, output.pred_loss + 0.09 * output.sigreg_loss
    )

    output.loss.backward()
    jepa = method.model
    for part in (jepa.encoder, jepa.projector, jepa.predictor, jepa.pred_proj):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)
    # AdaLN-zero starts with zero modulation weights, so the action encoder is
    # in the graph but its first gradient is exactly zero.
    assert all(p.grad is not None for p in jepa.action_encoder.parameters())


def test_lewm_loss_matches_float64_reference():
    """The class loss equals MSE + weight * SIGReg recomputed from its latents."""
    method = _make_method()
    method.train()
    pixels, action = _clip(seed=1)

    torch.manual_seed(7)
    output = method(pixels, action)
    torch.manual_seed(7)
    A = torch.randn(8, 32).double()
    A = A / A.norm(dim=0)

    emb = output.embedding.detach().double()
    pred = output.prediction.detach().double()
    pred_ref = (pred - emb[:, 1:]).pow(2).mean()
    sigreg_ref = _sigreg_ref(emb.transpose(0, 1), A)
    torch.testing.assert_close(output.pred_loss.double(), pred_ref)
    torch.testing.assert_close(output.sigreg_loss.double(), sigreg_ref)
    torch.testing.assert_close(output.loss.double(), pred_ref + 0.09 * sigreg_ref)


def test_lewm_batch_dict_matches_tensor_path():
    """``model(batch, stage=...)`` runs ``spt.forward.lewm`` with the same loss."""
    method = _make_method()
    method.eval()
    method.log_dict = lambda *args, **kwargs: None
    pixels, action = _clip(seed=2)

    torch.manual_seed(3)
    tensor_out = method(pixels, action)
    torch.manual_seed(3)
    dict_out = method({"pixels": pixels, "action": action}, stage="fit")

    torch.testing.assert_close(dict_out["loss"], tensor_out.loss)
    torch.testing.assert_close(dict_out["embedding"], tensor_out.embedding)
    torch.manual_seed(3)
    positional_out = method({"pixels": pixels, "action": action}, "fit")
    torch.testing.assert_close(positional_out["loss"], tensor_out.loss)
    with pytest.raises(ValueError, match="stage"):
        method({"pixels": pixels, "action": action})


def test_lewm_eval_without_actions():
    """Without actions LeWM only encodes the clip and computes no loss."""
    method = _make_method()
    method.eval()
    pixels, _ = _clip()
    with torch.no_grad():
        output = method(pixels)
    assert output.loss is None
    assert output.encoder_emb.shape == (4, 4, 16)
    assert output.embedding.shape == (4, 4, 8)


def test_lewm_rejects_misaligned_clip():
    """Clips must have history_size + num_preds frames."""
    method = _make_method(history_size=1)
    pixels, action = _clip()
    with pytest.raises(ValueError, match="history_size"):
        method(pixels, action)


def test_lewm_nan_actions_are_zeroed():
    """NaN actions (episode boundaries) are replaced by zeros."""
    method = _make_method()
    method.eval()
    pixels, action = _clip(seed=4)
    nan_action = action.clone()
    nan_action[:, -1] = float("nan")
    zero_action = action.clone()
    zero_action[:, -1] = 0.0
    torch.manual_seed(0)
    a = method(pixels, nan_action).loss
    torch.manual_seed(0)
    b = method(pixels, zero_action).loss
    assert torch.isfinite(a)
    torch.testing.assert_close(a, b)


def test_lewm_public_api():
    """LeWM is accessible from the package root."""
    import stable_pretraining as spt

    assert spt.LeWM is LeWM
    assert spt.methods.LeWM is LeWM
    assert callable(spt.forward.lewm)
    assert spt.losses.LeWMLoss is not None


def test_lewm_prediction_loss_reference():
    """Check prediction MSE against a known numerical result."""
    from stable_pretraining.losses.world_model import LeWMLoss
    from stable_pretraining.methods.lewm.components.architecture import SIGReg

    loss_fn = LeWMLoss(sigreg=SIGReg())

    pred = torch.tensor([[[1.0, 2.0]]])
    target = torch.tensor([[[3.0, 4.0]]])
    embeddings = torch.randn(4, 2, 2)

    output = loss_fn(pred, target, embeddings)

    torch.testing.assert_close(output["pred_loss"], torch.tensor(4.0))


def test_sigreg_reference():
    """Compare SIGReg against the original LeWM formula."""
    from stable_pretraining.methods.lewm.components.architecture import SIGReg

    x = torch.randn(3, 8, 4)

    torch.manual_seed(42)
    actual = SIGReg(knots=17, num_proj=32)(x)

    torch.manual_seed(42)
    A = torch.randn(4, 32)
    A = A / A.norm(dim=0)

    t = torch.linspace(0, 3, 17)
    phi = torch.exp(-t.square() / 2)

    x_t = (x @ A).unsqueeze(-1) * t

    error = (x_t.cos().mean(dim=1) - phi).square() + x_t.sin().mean(dim=1).square()

    expected = (2 * torch.trapezoid(error * phi, t, dim=-1) * x.size(1)).mean()

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("candidates", [2, 3])
@torch.inference_mode()
def test_lewm_get_cost_matches_individual_calls(candidates: int) -> None:
    """Batching two tasks must preserve each task's planning costs."""
    torch.manual_seed(0)
    model = _make_method().eval().model
    pixels, _ = _clip(b=2, t=4)
    frames = pixels[:, None].expand(-1, candidates, -1, -1, -1, -1)
    plans = torch.randn(2, candidates, 5, 3)

    def score(rows: slice) -> torch.Tensor:
        info = {
            "pixels": frames[rows, :, :3],
            "goal": frames[rows, :, 3:],
            "action": plans[rows, :, :3],
        }
        return model.get_cost(info, plans[rows])

    separate = torch.cat([score(slice(0, 1)), score(slice(1, 2))])
    torch.testing.assert_close(score(slice(None)), separate)


def test_lewm_criterion_preserves_per_candidate_goals() -> None:
    """An explicit goal for each candidate must stay paired with that candidate."""
    info = {
        "predicted_emb": torch.tensor([[[[1.0]], [[2.0]]]]),
        "goal_emb": torch.tensor([[[[3.0]], [[5.0]]]]),
    }
    cost = _make_method().model.criterion(info)
    torch.testing.assert_close(cost, torch.tensor([[4.0, 9.0]]))


def test_lewm_rollout_shapes():
    """The upstream planning rollout predicts one latent per future step."""
    method = _make_method()
    method.eval()
    b, s, h, t = 2, 3, 3, 5
    info = {"pixels": torch.randn(b, s, h, 3, 8, 8)}
    with torch.no_grad():
        out = method.model.rollout(info, torch.randn(b, s, t, 3), history_size=h)
    assert out["predicted_emb"].shape == (b, s, t + 1, 8)
    assert torch.isfinite(out["predicted_emb"]).all()


def _planner():
    """A small LeWM in eval mode whose predictor depends on the actions."""
    torch.manual_seed(0)
    jepa = _make_method(predictor_depth=2).model.eval()
    for p in jepa.predictor.parameters():  # the gates of AdaLN-zero start at 0
        nn.init.normal_(p, std=0.5)
    return jepa


def _start_and_goal(context=1):
    def images():
        return torch.randn(2, 1, context, 3, 8, 8).expand(-1, 5, -1, -1, -1, -1)

    return {"pixels": images(), "goal": images()}


@pytest.mark.parametrize("context", [1, 3, 5])
def test_lewm_rollout_matches_full_windows(context):
    """Computing only what the next frame needs gives the official predictions."""
    jepa = _planner()
    info = _start_and_goal(context)
    actions = torch.randn(2, 5, 6, 3)

    actual = jepa.rollout(info, actions)["predicted_emb"].flatten(0, 1)

    emb = info["emb"].flatten(0, 1)
    act_emb = jepa.action_encoder(actions.flatten(0, 1))
    for t in range(context, 7):
        window = slice(max(0, t - 3), t)
        pred = jepa.predict(emb[:, window], act_emb[:, window])
        emb = torch.cat([emb, pred[:, -1:]], dim=1)
    torch.testing.assert_close(actual, emb)


def test_lewm_get_cost_encodes_images_once():
    """A plan encodes start and goal once."""
    jepa = _planner()
    calls = []
    jepa.encoder.register_forward_hook(lambda *args: calls.append(1))
    info = {k: v[:1] for k, v in _start_and_goal().items()}
    for _ in range(3):
        assert jepa.get_cost(info, torch.randn(1, 5, 6, 3)).shape == (1, 5)
    assert len(calls) == 2


def test_lewm_get_cost_with_another_number_of_candidates():
    """The same dict can be used again with fewer or more candidates."""
    jepa = _planner()
    info = {k: v[:1] for k, v in _start_and_goal().items()}
    new, actions = dict(info), torch.randn(1, 5, 6, 3)
    for n in (3, 2, 5):
        cost = jepa.get_cost(info, actions[:, :n])
    torch.testing.assert_close(cost, jepa.get_cost(new, actions))


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("frames", [1, 3, 40])
def test_lewm_attention_side_by_side(causal, frames):
    """Sequences that share a row in eval mode do not see each other."""
    attention, x = Attention(8, heads=2, dim_head=4), torch.randn(6, frames, 8)
    expected = attention.train()(x, causal)
    torch.testing.assert_close(attention.eval()(x, causal), expected)
