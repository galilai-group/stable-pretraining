"""LeHami building blocks: momentum stencils and the symplectic Hamiltonian flow.

The stencils and the leapfrog step are adapted from the authors' reference
implementation (https://github.com/rominay/LeHami, Apache-2.0); see ``NOTICE``
in this folder.
"""

from typing import Optional

import torch
import torch.nn as nn

__all__ = [
    "CAUSAL_WINDOW",
    "CENTERED_HALFWIDTH",
    "SeparableHamiltonianFlow",
    "causal_momentum",
    "centered_momentum",
]


CENTERED_HALFWIDTH = 2


CAUSAL_WINDOW = 4


def _derivative_weights(offsets: list[int], order: int = 2) -> torch.Tensor:
    """Weights ``w`` with ``sum_m w[m] f(t + offsets[m])`` the LSQ-polynomial slope at ``t``."""
    x = torch.tensor(offsets, dtype=torch.float64)
    vander = torch.stack([x**k for k in range(order + 1)], dim=1)
    return torch.linalg.pinv(vander)[1]


_CENTERED_WEIGHTS = _derivative_weights(
    list(range(-CENTERED_HALFWIDTH, CENTERED_HALFWIDTH + 1))
)


_CAUSAL_WEIGHTS = _derivative_weights(list(range(-(CAUSAL_WINDOW - 1), 1)))


def centered_momentum(q: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    """Time derivative of a latent trajectory from a centered 5-frame stencil.

    Fits a quadratic by least squares to frames ``t - 2 .. t + 2`` and
    differentiates it at ``t``, so the estimate has no half-step lag and is
    exact on quadratic trajectories.

    Args:
        q: Positions ``[..., T, d]`` with ``T >= 5``.
        dt: Time between frames.

    Returns:
        Momenta ``[..., T - 4, d]`` at frames ``2 .. T - 3``.
    """
    n = q.shape[-2] - 2 * CENTERED_HALFWIDTH
    w = _CENTERED_WEIGHTS.to(dtype=q.dtype, device=q.device)
    return sum(w[m] * q[..., m : m + n, :] for m in range(len(w))) / dt


def causal_momentum(q: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    """Time derivative at the last frame from a causal 4-frame stencil.

    Uses only frames ``t - 3 .. t``, so it can start a rollout without seeing
    the frames the rollout is scored on.

    Args:
        q: Positions ``[..., T, d]``; only the last ``4`` frames are used.
        dt: Time between frames.

    Returns:
        Momentum ``[..., d]`` at the last frame.
    """
    w = _CAUSAL_WEIGHTS.to(dtype=q.dtype, device=q.device)
    return torch.einsum("...wd,w->...d", q[..., -CAUSAL_WINDOW:, :], w) / dt


def _mlp(in_dim: int, hidden_dim: int, n_layers: int) -> nn.Sequential:
    dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [1]
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        last = i == len(dims) - 2
        # A constant energy offset has no gradient, so the output bias would
        # never train.
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=not last))
        if not last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def _requiring_grad(t: torch.Tensor) -> torch.Tensor:
    if t.requires_grad:
        return t
    return t.detach().requires_grad_(True)


class SeparableHamiltonianFlow(nn.Module):
    """Leapfrog step of a learned separable Hamiltonian ``K(p / s) + V(q, u)``.

    ``K`` sees only ``p`` and ``V`` only ``(q, u)``, so each leapfrog sub-step
    is a shear with unit Jacobian and the step is exactly symplectic::

        p_half = p - dt / 2 * dV / dq(q, u)
        q_next = q + dt * dK / dp(p_half)
        p_next = p_half - dt / 2 * dV / dq(q_next, u)

    Args:
        latent_dim: Size ``d`` of ``q`` and of ``p``.
        action_dim: Size of the action embedding ``u`` (0 for no actions).
        hidden_dim: Width of the ``K`` and ``V`` MLPs.
        n_layers: Linear layers per MLP.
        dt: Integrator step.
        learnable_scale: Learn a per-dimension momentum scale ``s`` (a
            diagonal mass), which absorbs the relative scale of ``q`` and ``p``
            that self-supervised training leaves free.
        even_kinetic: Use ``(K(p) + K(-p)) / 2``, which makes the step exactly
            time-reversible: flipping ``p`` and stepping retraces the path.

    Note:
        The step differentiates ``H`` with ``torch.autograd.grad``, so it runs
        in at least fp32 with autocast off and must not be wrapped in
        ``torch.compile``.
        Under ``torch.no_grad`` or ``torch.inference_mode`` it still builds a
        local graph for the gradients of ``H`` and returns detached outputs.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 0,
        hidden_dim: int = 1024,
        n_layers: int = 3,
        dt: float = 1.0,
        learnable_scale: bool = True,
        even_kinetic: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.dt = dt
        self.even_kinetic = even_kinetic
        self.kinetic_net = _mlp(latent_dim, hidden_dim, n_layers)
        self.potential_net = _mlp(latent_dim + action_dim, hidden_dim, n_layers)
        self.log_scale = nn.Parameter(
            torch.zeros(latent_dim), requires_grad=learnable_scale
        )

    def kinetic(self, p: torch.Tensor) -> torch.Tensor:
        """Kinetic energy ``K(p / s)``, shape ``[B]``."""
        p = p / self.log_scale.exp()
        if self.even_kinetic:
            k = self.kinetic_net(torch.cat([p, -p]))
            return 0.5 * (k[: len(p)] + k[len(p) :]).squeeze(-1)
        return self.kinetic_net(p).squeeze(-1)

    def potential(self, q: torch.Tensor, u: Optional[torch.Tensor]) -> torch.Tensor:
        """Potential energy ``V(q, u)``, shape ``[B]``."""
        x = q if u is None else torch.cat([q, u], dim=-1)
        return self.potential_net(x).squeeze(-1)

    def energy(
        self, q: torch.Tensor, p: torch.Tensor, u: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Hamiltonian ``H(q, p, u)``, shape ``[B]``."""
        return self.kinetic(p) + self.potential(q, u)

    def forward(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        dt: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One leapfrog step.

        Args:
            q: Positions ``[B, d]``.
            p: Momenta ``[B, d]``.
            u: Action embedding ``[B, action_dim]``, or ``None``.
            dt: Step size, ``self.dt`` by default. A step of ``-dt`` with the
                same ``u`` undoes a step of ``dt``.

        Returns:
            ``(q_next, p_next)``, each ``[B, d]``.
        """
        if torch.is_inference_mode_enabled():
            # Lightning validates and tests under inference mode, where
            # autograd.grad cannot run; step on normal tensors instead.
            with torch.inference_mode(False), torch.no_grad():
                return self(q.clone(), p.clone(), None if u is None else u.clone(), dt)
        train = torch.is_grad_enabled()
        dt = self.dt if dt is None else dt
        # At least fp32: the gradients of H must not run in reduced precision.
        dtype = torch.promote_types(q.dtype, torch.float32)
        device_type = "cuda" if q.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            with torch.enable_grad():
                q0 = _requiring_grad(q.to(dtype))
                p0 = _requiring_grad(p.to(dtype))
                u = None if u is None else u.to(dtype)

                (dv,) = torch.autograd.grad(
                    self.potential(q0, u).sum(), q0, create_graph=train
                )
                p_half = p0 - 0.5 * dt * dv
                if not train:
                    p_half = p_half.detach().requires_grad_(True)
                (dk,) = torch.autograd.grad(
                    self.kinetic(p_half).sum(), p_half, create_graph=train
                )
                q_next = q0 + dt * dk
                if not train:
                    q_next = q_next.detach().requires_grad_(True)
                (dv,) = torch.autograd.grad(
                    self.potential(q_next, u).sum(), q_next, create_graph=train
                )
                p_next = p_half - 0.5 * dt * dv
        if not train:
            q_next, p_next = q_next.detach(), p_next.detach()
        return q_next.to(q.dtype), p_next.to(p.dtype)
