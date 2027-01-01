"""Unit tests for LeHami: the guarantees of its flow and stencils, and the method."""

import lightning as pl
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from stable_pretraining.losses import LeHamiLoss
from stable_pretraining.methods.lehami import (
    LeHami,
    SeparableHamiltonianFlow,
    causal_momentum,
    centered_momentum,
)

pytestmark = pytest.mark.unit

D = 4


def _flow(action_dim: int = 0, even_kinetic: bool = False) -> SeparableHamiltonianFlow:
    torch.manual_seed(0)
    flow = SeparableHamiltonianFlow(
        D, action_dim, hidden_dim=32, dt=0.7, even_kinetic=even_kinetic
    ).double()
    with torch.no_grad():
        flow.log_scale.normal_(0, 0.3)
    return flow


def _step_jacobian(flow, x: torch.Tensor, u=None) -> torch.Tensor:
    def step(x):
        q, p = flow(x[:D][None], x[D:][None], u)
        return torch.cat([q[0], p[0]])

    return torch.autograd.functional.jacobian(step, x)


class _HalfSquare(nn.Module):
    """``K(p) = |p|^2 / 2``, standing in for the kinetic MLP."""

    def forward(self, x):
        return 0.5 * (x**2).sum(-1, keepdim=True)


class _ForcedSpring(nn.Module):
    """``V(q, u) = |q|^2 / 2 - q . u`` on ``x = [q, u]``, for the potential MLP."""

    def __init__(self, d: int):
        super().__init__()
        self.d = d

    def forward(self, x):
        q, u = x[:, : self.d], x[:, self.d :]
        return (0.5 * q**2 - q * u).sum(-1, keepdim=True)


def _analytic(flow: SeparableHamiltonianFlow, d: int) -> SeparableHamiltonianFlow:
    flow.kinetic_net = _HalfSquare()
    flow.potential_net = _ForcedSpring(d)
    return flow


def _quadratic(t: torch.Tensor) -> torch.Tensor:
    a, b, c = (
        torch.tensor([1.0, -2.0]),
        torch.tensor([0.5, 3.0]),
        torch.tensor([-0.25, 0.1]),
    )
    return a + b * t[:, None] + c * t[:, None] ** 2


def test_stencils_are_exact_on_quadratics():
    t = torch.arange(10, dtype=torch.float64) * 0.5
    q = _quadratic(t).double()
    slope = torch.tensor([0.5, 3.0]) + 2 * torch.tensor([-0.25, 0.1]) * t[:, None]
    assert torch.allclose(centered_momentum(q, dt=0.5), slope[2:-2].double())
    assert torch.allclose(causal_momentum(q[:6], dt=0.5), slope[5].double())


def test_causal_stencil_ignores_future_and_older_frames():
    q = torch.randn(3, 8, D)
    changed = q.clone()
    changed[:, :3] = torch.randn(3, 3, D)
    assert torch.equal(causal_momentum(q), causal_momentum(changed))
    assert not torch.equal(causal_momentum(q[:, :6]), causal_momentum(q[:, :7]))


def test_leapfrog_step_matches_reference():
    """One step of ``|p / s|^2 / 2 + |q|^2 / 2 - q . u`` against hand-computed values.

    With ``s = (1, 2)``, ``dt = 0.5``, ``q = (1, -0.5)``, ``p = (0.25, 2)`` and
    ``u = (0.5, 0)``: ``p_half = (0.125, 2.125)``, then ``q_next`` and
    ``p_next`` below. Flipping the sign of either momentum half-step changes
    both outputs.
    """
    flow = _analytic(SeparableHamiltonianFlow(2, 2, dt=0.5), 2).double()
    with torch.no_grad():
        flow.log_scale.copy_(torch.tensor([1.0, 2.0], dtype=torch.float64).log())
    q, p = flow(
        torch.tensor([[1.0, -0.5]], dtype=torch.float64),
        torch.tensor([[0.25, 2.0]], dtype=torch.float64),
        torch.tensor([[0.5, 0.0]], dtype=torch.float64),
    )
    expected_q = torch.tensor([[1.0625, -0.234375]], dtype=torch.float64)
    expected_p = torch.tensor([[-0.015625, 2.18359375]], dtype=torch.float64)
    assert torch.allclose(q, expected_q, rtol=0, atol=1e-12)
    assert torch.allclose(p, expected_p, rtol=0, atol=1e-12)


@pytest.mark.parametrize("action_dim", [0, 3])
def test_leapfrog_preserves_volume(action_dim):
    flow = _flow(action_dim)
    u = torch.randn(1, action_dim, dtype=torch.float64) if action_dim else None
    for _ in range(3):
        jac = _step_jacobian(flow, torch.randn(2 * D, dtype=torch.float64), u)
        assert torch.linalg.det(jac).item() == pytest.approx(1.0, abs=1e-10)


def test_leapfrog_is_symplectic():
    flow = _flow(2)
    u = torch.randn(1, 2, dtype=torch.float64)
    jac = _step_jacobian(flow, torch.randn(2 * D, dtype=torch.float64), u)
    eye, zero = (
        torch.eye(D, dtype=torch.float64),
        torch.zeros(D, D, dtype=torch.float64),
    )
    omega = torch.cat([torch.cat([zero, eye], 1), torch.cat([-eye, zero], 1)])
    assert torch.allclose(jac.T @ omega @ jac, omega, atol=1e-10)


def test_even_kinetic_makes_the_flow_time_reversible():
    def round_trip(flow):
        q0, p0 = (
            torch.randn(5, D, dtype=torch.float64),
            torch.randn(5, D, dtype=torch.float64),
        )
        q, p = q0, p0
        with torch.no_grad():
            for _ in range(10):
                q, p = flow(q, p)
            p = -p
            for _ in range(10):
                q, p = flow(q, p)
        return (q - q0).abs().max().item(), (-p - p0).abs().max().item()

    assert max(round_trip(_flow(even_kinetic=True))) < 1e-10
    assert max(round_trip(_flow(even_kinetic=False))) > 1e-4


@pytest.mark.parametrize("scale", [1e-30, 1e6])
def test_flow_is_finite_on_extreme_states(scale):
    flow = SeparableHamiltonianFlow(D, 2, hidden_dim=32)
    q = (torch.randn(3, D) * scale).requires_grad_(True)
    p = (torch.randn(3, D) * scale).requires_grad_(True)
    q_next, p_next = flow(q, p, torch.randn(3, 2) * scale)
    assert torch.isfinite(q_next).all() and torch.isfinite(p_next).all()
    (q_next.sum() + p_next.sum()).backward()
    grads = [q.grad, p.grad] + [w.grad for w in flow.parameters() if w.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)


def test_flow_runs_in_fp32_on_bf16_inputs():
    flow = SeparableHamiltonianFlow(D, hidden_dim=32)
    q, p = torch.randn(3, D).bfloat16(), torch.randn(3, D).bfloat16()
    q_next, p_next = flow(q, p)
    assert q_next.dtype == p_next.dtype == torch.bfloat16
    assert torch.isfinite(q_next.float()).all() and torch.isfinite(p_next.float()).all()


@pytest.mark.parametrize(
    "device, dtype",
    [
        ("cpu", torch.bfloat16),
        pytest.param(
            "mps",
            torch.float16,
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="needs MPS"
            ),
        ),
    ],
)
def test_flow_ignores_autocast(device, dtype):
    """The gradients of ``H`` run in fp32 even when autocast is on."""
    flow = SeparableHamiltonianFlow(D, hidden_dim=32).to(device)
    q, p = torch.randn(2, 5, D, device=device)
    seen = set()
    for net in (flow.kinetic_net, flow.potential_net):
        net[0].register_forward_hook(lambda module, args, out: seen.add(out.dtype))
    with torch.no_grad(), torch.autocast(device, dtype=dtype):
        flow(q, p)
    assert seen == {torch.float32}


def test_flow_outputs_are_detached_without_grad():
    flow = _flow()
    q = torch.randn(2, D, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        q_next, p_next = flow(q, torch.randn(2, D, dtype=torch.float64))
    assert not q_next.requires_grad and not p_next.requires_grad


def test_flow_runs_under_inference_mode():
    """Lightning validates and tests under ``torch.inference_mode``."""
    flow = _flow()
    q, p = (
        torch.randn(2, D, dtype=torch.float64),
        torch.randn(2, D, dtype=torch.float64),
    )
    with torch.no_grad():
        expected = flow(q, p)
    with torch.inference_mode():
        got = flow(q, p)
    assert all(torch.equal(a, b) for a, b in zip(got, expected))


def _model(**kwargs) -> LeHami:
    torch.manual_seed(0)
    encoder = nn.Sequential(
        nn.Conv2d(3, 16, 4, 4),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    defaults = dict(
        encoder_name=encoder,
        projector_dims=(32, 8),
        flow_hidden_dim=32,
        n_slices=16,
    )
    return LeHami(**{**defaults, **kwargs})


def _batch(video: torch.Tensor, actions=None) -> dict:
    return {"video": video} if actions is None else {"video": video, "action": actions}


def _objective(model, video: torch.Tensor, actions=None, stage: str = "fit"):
    """The training objective of ``model`` on a batch of clips."""
    return model(_batch(video, actions), stage)


@pytest.mark.parametrize("sigreg_on", ["q", "joint"])
def test_lehami_trains_with_actions(sigreg_on):
    model = _model(action_dim=2, sigreg_on=sigreg_on).train()
    video, actions = torch.randn(4, 9, 3, 32, 32), torch.randn(4, 8, 2)
    output = _objective(model, video, actions)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert model.flow.potential_net[0].weight.grad.abs().sum() > 0
    assert model.action_encoder[0].weight.grad.abs().sum() > 0
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert output["embedding"].shape == (4, 9, 8)
    assert not output["embedding"].requires_grad


def test_lehami_without_actions_rolls_out():
    model = _model().eval()
    with torch.no_grad():
        output = _objective(model, torch.randn(3, 7, 3, 32, 32), stage="validate")
        q, p = model.rollout(torch.randn(3, 5, 3, 32, 32), steps=6)
    assert torch.isfinite(output["loss"])
    assert q.shape == p.shape == (3, 6, 8)


def test_rollout_matches_training_unroll():
    """``rollout`` starts from the same anchor and steps as the training loss."""
    model = _model(action_dim=1).eval()
    video, actions = torch.randn(2, 8, 3, 32, 32), torch.randn(2, 7, 1)
    with torch.no_grad():
        q_all = model.encode(video)
        q, _ = model.rollout(video[:, :4], actions[:, 3:7])
        output = _objective(model, video, actions)
    expected = ((q - q_all[:, 4:8]) ** 2).mean(dim=(0, 2))
    assert output["pos_loss"].item() == pytest.approx(
        expected[:2].mean().item(), rel=1e-4
    )


def _spring_model(action_dim: int = 0) -> LeHami:
    """LeHami on a unit spring ``H = |p|^2 / 2 + |q|^2 / 2 - q . u``.

    Frames are the positions themselves, so true past and future states are known.
    """
    model = _model(projector_dims=(32, 2), action_dim=action_dim, dt=0.05)
    model.encode = lambda frames: frames
    model.flow.kinetic_net = model.flow.potential_net = _HalfSquare()
    if action_dim:
        model.flow.potential_net = _ForcedSpring(2)
        model.action_encoder = nn.Identity()
    return model.eval()


def _spring(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.stack([t.cos(), t.sin()], -1)[None]
    p = torch.stack([-t.sin(), t.cos()], -1)[None]
    return q, p


@pytest.mark.parametrize("action_dim", [0, 2])
def test_negative_step_undoes_a_step(action_dim):
    flow = _flow(action_dim)
    q0, p0 = torch.randn(2, 5, D, dtype=torch.float64)
    u = torch.randn(5, action_dim, dtype=torch.float64) if action_dim else None
    with torch.no_grad():
        q, p = flow(*flow(q0, p0, u), u, dt=-flow.dt)
    assert torch.allclose(q, q0, atol=1e-10)
    assert torch.allclose(p, p0, atol=1e-10)


@pytest.mark.parametrize("backward", [False, True])
def test_rollout_follows_a_spring_both_ways(backward):
    """From frames 20-23 of a known motion, recover the 15 frames on either side."""
    q, p = _spring(torch.arange(44, dtype=torch.float64) * 0.05)
    with torch.no_grad():
        q_pred, p_pred = _spring_model().rollout(
            q[:, 20:24], steps=15, substeps=4, backward=backward
        )
    frames = torch.arange(19, 4, -1) if backward else torch.arange(24, 39)
    assert torch.allclose(q_pred, q[:, frames], atol=5e-3)
    assert torch.allclose(p_pred, p[:, frames], atol=5e-3)


def test_substeps_reduce_the_integration_error():
    """Leapfrog is second order: half the step, a quarter of the error."""
    flow = SeparableHamiltonianFlow(2)
    flow.kinetic_net = flow.potential_net = _HalfSquare()
    q, p = _spring(torch.tensor([0.0, 1.0], dtype=torch.float64))

    def error(substeps):
        q_t, p_t = q[:, 0], p[:, 0]
        with torch.no_grad():
            for _ in range(substeps):
                q_t, p_t = flow(q_t, p_t, dt=1.0 / substeps)
        return (q_t - q[:, 1]).norm().item()

    assert error(8) / error(16) == pytest.approx(4.0, rel=0.05)


def test_backward_rollout_uses_actions_from_last_to_first():
    model = _spring_model(action_dim=2)
    frames = torch.randn(3, 4, 2, dtype=torch.float64)
    actions = torch.randn(3, 5, 2, dtype=torch.float64)
    with torch.no_grad():
        q, p = model.rollout(frames, actions, substeps=2, backward=True)
        # Replay the same actions forward from the earliest predicted state.
        q_t, p_t = q[:, -1], p[:, -1]
        for k in range(5):
            for _ in range(2):
                q_t, p_t = model.flow(q_t, p_t, actions[:, k], model.dt / 2)
    assert torch.allclose(q_t, frames[:, 0], atol=1e-10)


@pytest.mark.parametrize("backward", [False, True])
def test_rollout_on_long_context_in_inference_mode(backward):
    model = _spring_model()
    frames = torch.randn(2, 7, 2, dtype=torch.float64)
    used = frames[:, :4] if backward else frames[:, -4:]
    kwargs = dict(steps=3, substeps=2, backward=backward)
    with torch.no_grad():
        q, p = model.rollout(used, **kwargs)
    with torch.inference_mode():
        q_inf, p_inf = model.rollout(frames, **kwargs)
    assert torch.equal(q, q_inf) and torch.equal(p, p_inf)


@pytest.mark.parametrize("backward", [False, True])
def test_rollout_uses_the_step_size_of_the_flow(backward):
    model = _spring_model()
    model.flow.dt = 0.2
    with torch.no_grad():
        q, p = model.rollout(
            torch.randn(2, 4, 2, dtype=torch.float64), steps=2, backward=backward
        )
        q_next, _ = model.flow(q[:, 0], p[:, 0], dt=-0.2 if backward else 0.2)
    assert torch.allclose(q[:, 1], q_next)


@pytest.mark.parametrize("backward", [False, True])
def test_rollout_follows_a_spring_after_changing_flow_dt(backward):
    """The starting momentum uses ``flow.dt`` too, so the motion stays right."""
    model = _spring_model()
    model.flow.dt = 0.2
    q, p = _spring(torch.arange(14, dtype=torch.float64) * 0.2)
    with torch.no_grad():
        q_pred, p_pred = model.rollout(
            q[:, 5:9], steps=5, substeps=4, backward=backward
        )
    frames = torch.arange(4, -1, -1) if backward else torch.arange(9, 14)
    assert torch.allclose(q_pred, q[:, frames], atol=0.05)
    assert torch.allclose(p_pred, p[:, frames], atol=0.05)


@pytest.mark.parametrize("backward", [False, True])
def test_substeps_are_not_lost_in_low_precision(backward):
    model = _spring_model()
    frames = _spring(torch.arange(4, dtype=torch.float64) * 0.05)[0].bfloat16()
    with torch.no_grad():
        q, _ = model.rollout(frames, steps=10, backward=backward)
        q_sub, _ = model.rollout(frames, steps=10, substeps=64, backward=backward)
    assert q_sub.dtype == torch.bfloat16
    assert torch.allclose(q_sub, q, atol=1e-2)


def test_rollout_rejects_zero_substeps():
    with pytest.raises(ValueError, match="substeps"):
        _spring_model().rollout(torch.zeros(1, 4, 2), steps=1, substeps=0)


def test_lehami_rejects_short_clips_and_missing_actions():
    model = _model(action_dim=1)
    with pytest.raises(ValueError, match="at least 7 frames"):
        _objective(model, torch.randn(2, 6, 3, 32, 32), torch.randn(2, 5, 1))
    with pytest.raises(ValueError, match="takes actions"):
        _objective(model, torch.randn(2, 8, 3, 32, 32))


def test_objective_matches_reference():
    """The full objective against an independent numpy computation.

    The encoder and projector are replaced so that ``q`` is the input itself,
    the flow uses ``|p|^2 / 2 + q^2 / 2 - q u`` and the latent is 1-D, where
    every SIGReg slice is ``+-1`` and SIGReg reduces to the Epps-Pulley
    statistic of ``q``. Clips follow ``q_bt = a_b sin(0.4 t + c_b)`` with
    ``a = (1, 0.5, -0.8)``, ``c = (0, 1, 2)`` and actions ``0.2 b - 0.1 t``;
    ``dt = 0.5``, ``momentum_weight = 0.5``, ``lamb = 0.25``. The constants
    come from a numpy reimplementation of the stencils, leapfrog and
    Epps-Pulley test.
    """
    model = _model(
        action_dim=1, projector_dims=(32, 1), dt=0.5, momentum_weight=0.5, lamb=0.25
    ).eval()
    model.encoder, model.projector = nn.Flatten(), nn.Identity()
    model.action_encoder = nn.Identity()
    _analytic(model.flow, 1)
    t = torch.arange(8.0)
    amp, phase = torch.tensor([1.0, 0.5, -0.8]), torch.tensor([0.0, 1.0, 2.0])
    q = amp[:, None] * torch.sin(0.4 * t + phase[:, None])
    video = q[:, :, None, None, None]
    actions = (0.2 * torch.arange(3.0)[:, None] - 0.1 * t[:7])[..., None]
    with torch.no_grad():
        output = _objective(model, video, actions)
    assert output["pos_loss"].item() == pytest.approx(0.015085318168826339, rel=1e-5)
    assert output["mom_loss"].item() == pytest.approx(0.0763349263855668, rel=1e-5)
    assert output["sigreg_loss"].item() == pytest.approx(1.217197717144903, rel=1e-5)
    assert output["loss"].item() == pytest.approx(0.3575522106478355, rel=1e-5)


@pytest.mark.parametrize("sigreg_on", ["q", "joint"])
@pytest.mark.parametrize("scale", [0.0, 1e-8, 1e6])
def test_objective_and_gradients_are_finite_on_extreme_inputs(scale, sigreg_on):
    """Constant, near-zero and huge frames and actions keep the loss usable."""
    model = _model(action_dim=2, sigreg_on=sigreg_on).train()
    torch.manual_seed(1)
    video = torch.randn(4, 9, 3, 32, 32) * scale
    actions = torch.randn(4, 8, 2) * max(scale, 1.0)
    output = _objective(model, video, actions)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    for name, w in model.named_parameters():
        if w.grad is not None:
            assert torch.isfinite(w.grad).all(), name


def test_lehami_loss_weights_and_joint_sigreg():
    loss_fn = LeHamiLoss(momentum_weight=2.0, lamb=0.0, n_slices=8)
    zeros = torch.zeros(2, 3, 4)
    loss, pos, mom, _ = loss_fn(
        zeros + 1, zeros + 2, zeros, zeros, torch.randn(5, 3, 4)
    )
    assert pos.item() == pytest.approx(1.0) and mom.item() == pytest.approx(4.0)
    assert loss.item() == pytest.approx(9.0)

    joint = LeHamiLoss(sigreg_on="joint", n_slices=8)
    with pytest.raises(ValueError, match="needs p_reg"):
        joint(zeros, zeros, zeros, zeros, torch.randn(5, 3, 4))
    q_reg, p_reg = torch.randn(5, 3, 4), torch.randn(5, 3, 4)
    joint_sigreg = joint(zeros, zeros, zeros, zeros, q_reg, p_reg)[3]
    on_concat = LeHamiLoss(n_slices=8)(
        zeros, zeros, zeros, zeros, torch.cat([q_reg, p_reg], -1)
    )[3]
    on_q = LeHamiLoss(n_slices=8)(zeros, zeros, zeros, zeros, q_reg, p_reg)[3]
    assert torch.allclose(joint_sigreg, on_concat)
    assert not torch.allclose(joint_sigreg, on_q)
    with pytest.raises(ValueError, match="sigreg_on"):
        LeHamiLoss(sigreg_on="p")


def test_tensor_call_matches_batch_call_and_embeds_frames():
    """``model(video, action)`` gives the forward function's losses; frames embed."""
    model = _model(action_dim=2).eval()
    video, actions = torch.randn(4, 8, 3, 32, 32), torch.randn(4, 7, 2)
    with torch.no_grad():
        expected = _objective(model, video, actions)  # model(batch, "fit")
        model.lehami_loss.sigreg.global_step.zero_()
        keyword = model(_batch(video, actions), stage="fit")
        model.lehami_loss.sigreg.global_step.zero_()
        got = model(video, actions)
        frames = model(video[:, 0])
    for key in ("loss", "pos_loss", "mom_loss", "sigreg_loss"):
        assert torch.allclose(got[key], expected[key]), key
        assert torch.allclose(keyword[key], expected[key]), key
    assert torch.allclose(got.embedding, expected["embedding"])
    assert frames.embedding.shape == (4, 16) and "projection" not in frames
    assert frames.loss is None
    with pytest.raises(ValueError, match="needs a stage"):
        model(_batch(video, actions))


def test_predict_returns_embeddings_only():
    model = _model(action_dim=1).eval()
    with torch.no_grad():
        output = _objective(model, torch.randn(2, 3, 3, 32, 32), stage="predict")
    assert set(output) == {"embedding"}
    assert output["embedding"].shape == (2, 3, 8)


def test_lehami_matches_module_with_forward_function():
    """``LeHami`` is ``spt.Module`` with ``forward.lehami`` and its submodules."""
    import stable_pretraining as spt

    model = _model(action_dim=2).eval()
    module = spt.Module(
        forward=spt.forward.lehami,
        encoder=model.encoder,
        projector=model.projector,
        flow=model.flow,
        action_encoder=model.action_encoder,
        lehami_loss=model.lehami_loss,
    ).eval()
    assert spt.LeHami is LeHami
    video, actions = torch.randn(4, 8, 3, 32, 32), torch.randn(4, 7, 2)
    with torch.no_grad():
        expected = _objective(model, video, actions)
        model.lehami_loss.sigreg.global_step.zero_()
        got = _objective(module, video, actions)
    for key in ("loss", "pos_loss", "mom_loss", "sigreg_loss", "embedding"):
        assert torch.allclose(got[key], expected[key]), key


class _Clips(Dataset):
    def __init__(self, n: int = 8):
        g = torch.Generator().manual_seed(0)
        self.video = torch.randn(n, 8, 3, 32, 32, generator=g)
        self.action = torch.randn(n, 7, 2, generator=g)

    def __len__(self):
        return len(self.video)

    def __getitem__(self, i):
        return {"video": self.video[i], "action": self.action[i]}


class _Watch(pl.Callback):
    """Records the state training starts from and every step's loss."""

    def __init__(self):
        self.start_step, self.start_state, self.losses = None, None, []

    def on_train_start(self, trainer, pl_module):
        self.start_step = trainer.global_step
        self.start_state = {
            k: v.detach().clone() for k, v in pl_module.state_dict().items()
        }

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].detach())


@pytest.fixture()
def _cache_dir(tmp_path, monkeypatch):
    import stable_pretraining as spt
    from stable_pretraining._config import get_config

    for var in (
        "SLURM_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_RESTART_COUNT",
        "TORCHELASTIC_RUN_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    get_config().reset()
    spt.set(cache_dir=str(tmp_path / "cache"))
    yield tmp_path
    get_config().reset()


def _fit(root, max_epochs: int, ckpt_path=None):
    import stable_pretraining as spt

    model = _model(action_dim=2)
    model.optim = {"optimizer": {"type": "Adam", "lr": 1e-3}}
    watch = _Watch()
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[watch],
        default_root_dir=str(root),
    )
    data = spt.data.DataModule(train=DataLoader(_Clips(), batch_size=4, drop_last=True))
    manager = spt.Manager(
        trainer=trainer,
        module=model,
        data=data,
        seed=0,
        ckpt_path=None if ckpt_path is None else str(ckpt_path),
        weights_only=False,
    )
    manager()
    return manager, trainer, watch


def test_lehami_trains_and_resumes_through_manager(_cache_dir):
    """Two steps through ``spt.Manager``, then a full-state resume for two more."""
    manager, trainer, watch = _fit(_cache_dir, max_epochs=1)
    first = manager._run_dir / "checkpoints" / "last.ckpt"
    assert trainer.global_step == 2 and len(watch.losses) == 2
    assert all(torch.isfinite(loss) for loss in watch.losses)
    saved = torch.load(first, map_location="cpu", weights_only=False)
    assert saved["global_step"] == 2
    sigreg_steps = saved["state_dict"]["lehami_loss.sigreg.global_step"]
    assert sigreg_steps > 0

    weight = "flow.potential_net.0.weight"
    assert not torch.equal(
        _model(action_dim=2).state_dict()[weight], saved["state_dict"][weight]
    )

    manager, trainer, watch = _fit(_cache_dir, max_epochs=2, ckpt_path=first)
    assert watch.start_step == 2
    for key, value in saved["state_dict"].items():
        assert torch.equal(watch.start_state[key], value), key
    assert trainer.global_step == 4 and len(watch.losses) == 2
    assert all(torch.isfinite(loss) for loss in watch.losses)
    resumed = torch.load(
        manager._run_dir / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    assert resumed["global_step"] == 4
    assert resumed["state_dict"]["lehami_loss.sigreg.global_step"] == 2 * sigreg_steps


def test_lehami_trains_with_online_probe(_cache_dir):
    """``OnlineProbe`` calls ``forward(batch, stage)`` positionally."""
    import torchmetrics

    import stable_pretraining as spt

    class _Labelled(_Clips):
        def __getitem__(self, i):
            return {**super().__getitem__(i), "label": i % 3}

    model = _model(action_dim=2)
    model.optim = {"optimizer": {"type": "Adam", "lr": 1e-3}}
    probe = nn.Sequential(nn.Flatten(), nn.Linear(8 * 8, 3))
    before = probe[1].weight.detach().clone()
    callback = spt.callbacks.OnlineProbe(
        model,
        name="probe",
        input="embedding",
        target="label",
        probe=probe,
        loss=nn.CrossEntropyLoss(),
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(num_classes=3)},
        optimizer={"type": "Adam", "lr": 1e-2},
    )
    loader = DataLoader(_Labelled(), batch_size=4, drop_last=True)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
        default_root_dir=str(_cache_dir),
    )
    data = spt.data.DataModule(train=loader, val=loader)
    spt.Manager(trainer=trainer, module=model, data=data, seed=0)()
    assert trainer.global_step >= 2
    trained = model.callbacks_modules["probe"][1].weight.detach()
    assert not torch.equal(trained, before)
