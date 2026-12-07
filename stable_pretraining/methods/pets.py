"""PETS: Probabilistic Ensembles with Trajectory Sampling.

Probabilistic dynamics ensemble trained with Gaussian NLL, plus TS-inf
trajectory sampling for model-based planning.

References:
    Chua et al. "Deep Reinforcement Learning in a Handful of Trials using
    Probabilistic Dynamics Models." NeurIPS 2018.
    https://arxiv.org/abs/1805.12114
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining import Module
from stable_pretraining.forward import pets as pets_forward
from stable_pretraining.losses import GaussianNLLLoss


class ProbabilisticEnsembleMember(nn.Module):
    """A single network predicting mean and log-variance of the state delta.

    :param state_dim: Dimension of the state.
    :param action_dim: Dimension of the action.
    :param hidden_dim: Width of the hidden layers (default 200).
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 200):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_layer = nn.Linear(hidden_dim, state_dim)
        self.log_var_layer = nn.Linear(hidden_dim, state_dim)

        # Learnable log-variance bounds (PETS stabilization trick)
        self.max_log_var = nn.Parameter(torch.ones(state_dim) * 0.5)
        self.min_log_var = nn.Parameter(torch.ones(state_dim) * -10.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the state-delta distribution.

        :param x: Concatenated state and action, shape (B, state_dim + action_dim).
        :return: ``(mean, log_var)``, each of shape (B, state_dim).
        """
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        h = F.silu(self.fc3(h))

        mean = self.mean_layer(h)
        raw_log_var = self.log_var_layer(h)

        # Bounded log-variance prevents numerical explosions
        log_var = self.max_log_var - F.softplus(self.max_log_var - raw_log_var)
        log_var = self.min_log_var + F.softplus(log_var - self.min_log_var)
        return mean, log_var


class PETS(Module):
    """PETS probabilistic dynamics ensemble with TS-inf trajectory sampling.

    :param state_dim: Dimension of the state.
    :param action_dim: Dimension of the action.
    :param num_models: Number of ensemble members (default 5).
    :param hidden_dim: Hidden width of each member (default 200).
    :param bound_coef: Weight of the log-variance bound penalty (default 0.01).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        num_models: int = 5,
        hidden_dim: int = 200,
        bound_coef: float = 0.01,
        **kwargs,  # ASSUMPTION: forwarded so optim={...} works, see note below
    ):
        super().__init__(**kwargs)
        self.models = nn.ModuleList(
            ProbabilisticEnsembleMember(state_dim, action_dim, hidden_dim)
            for _ in range(num_models)
        )
        self.nll_loss = GaussianNLLLoss(bound_coef=bound_coef)

    def forward(self, batch: dict, stage: str) -> dict:
        """Training/eval step; see :func:`stable_pretraining.forward.pets`."""
        return pets_forward(self, batch, stage)

    @torch.no_grad()
    def rollout(
        self,
        initial_state: torch.Tensor,
        action_sequences: torch.Tensor,
        num_particles: int = 20,
    ) -> torch.Tensor:
        """Propagate particles through the ensemble (TS-inf).

        :param initial_state: Current state, shape (state_dim,).
        :param action_sequences: Candidate actions, shape (N, H, action_dim).
        :param num_particles: Particles P per action sequence.
        :return: Sampled trajectories, shape (N, P, H + 1, state_dim).
        """
        N, H, _ = action_sequences.shape
        P = num_particles
        device = action_sequences.device
        state_dim = initial_state.numel()

        states = initial_state.reshape(1, 1, state_dim).expand(N, P, state_dim).clone()
        member_idx = torch.randint(len(self.models), (N * P,), device=device)

        traj = torch.empty(N, P, H + 1, state_dim, device=device)
        traj[:, :, 0] = states

        for t in range(H):
            actions = action_sequences[:, t].unsqueeze(1).expand(N, P, -1)
            x = torch.cat([states, actions], dim=-1).reshape(N * P, -1)

            delta = torch.empty(N * P, state_dim, device=device)
            for b, model in enumerate(self.models):
                sel = member_idx == b
                if sel.any():
                    mean, log_var = model(x[sel])
                    delta[sel] = mean + torch.randn_like(mean) * torch.exp(
                        0.5 * log_var
                    )

            states = states + delta.reshape(N, P, state_dim)
            traj[:, :, t + 1] = states

        return traj
