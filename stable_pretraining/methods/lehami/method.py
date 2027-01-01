"""LeHami: symplectic Hamiltonian latent dynamics for JEPA world models.

The encoder's latent is read as a position ``q``; the momentum ``p`` is its
time derivative, estimated with fixed least-squares (Savitzky-Golay) stencils
over neighbouring frames. The predictor is an action-conditioned separable
Hamiltonian ``H(q, p, u) = K(p / s) + V(q, u)`` integrated with a leapfrog
step, which is exactly symplectic: every step preserves phase-space volume,
whatever the learned weights or actions, so rollouts cannot contract the latent
distribution, settle into attracting fixed points or merge distinct states.
With an even kinetic energy (``K(-p) = K(p)``) the step is also exactly
time-reversible.

Training rolls the flow out on its own predictions from a causal anchor and
scores every step against the encoder's positions and the centered-stencil
momenta, with SIGReg keeping the encoder from collapsing.

References:
    Yalovetzky, Balestriero & LeCun. "LeHami: Symplectic Latent Dynamics
    Toward Long-Horizon Rollouts in World Models." 2026.
    https://arxiv.org/abs/2610.15267

The stencils and the leapfrog step are adapted from the authors' reference
implementation (https://github.com/rominay/LeHami, Apache-2.0); see
``NOTICE`` in this folder.

Example::

    import torch
    from stable_pretraining.methods import LeHami

    model = LeHami("resnet18", projector_dims=(2048, 32), action_dim=1)
    video = torch.randn(4, 14, 3, 64, 64)  # [B, T, C, H, W]
    actions = torch.randn(4, 14, 1)  # action t leads from frame t to t + 1

    model.train()
    output = model(video, actions[:, :13])
    output.loss.backward()

    model.eval()
    q, p = model.rollout(video[:, :4], actions[:, 3:13])  # 10 steps ahead
"""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import lehami
from .loss import LeHamiLoss
from .meta import META
from .modules import CAUSAL_WINDOW, SeparableHamiltonianFlow, causal_momentum

__all__ = ["LeHami", "LeHamiOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
LeHamiOutput = MethodOutput


def _video_and_action(video, action=None) -> dict:
    """Pack ``model(video, action)`` into the batch dict of :func:`lehami`."""
    batch = {"video": video}
    if action is not None:
        batch["action"] = action
    return batch


class LeHami(Method):
    """LeHami: JEPA world model with a symplectic Hamiltonian predictor :cite:`yalovetzky2026lehami`.

    Architecture:
        - **Encoder**: timm model or any module mapping frames ``[N, C, H, W]``
          to features ``[N, D]``
        - **Projector**: BatchNorm MLP ``D -> hidden -> d``, giving positions ``q``
        - **Momentum**: Savitzky-Golay stencils on the ``q`` trajectory
        - **Predictor**: :class:`SeparableHamiltonianFlow`, conditioned on an
          MLP embedding of the action through ``V(q, u)``
        - **Loss**: :class:`~stable_pretraining.losses.LeHamiLoss`, rollout
          MSE on ``q`` and ``p`` plus ``lamb`` times SIGReg

    A training clip of ``T`` frames anchors the rollout at frame 3 (``q`` from
    the encoder, ``p`` from the causal stencil over frames ``0 .. 3``) and
    unrolls ``T - 6`` steps on the flow's own predictions; step ``k`` is scored
    against frame ``4 + k``, whose momentum target comes from the centered
    stencil and therefore needs two frames on each side. ``T = 14`` gives the
    8-step unroll of the paper. SIGReg is applied per frame across the batch,
    on ``q`` (``sigreg_on="q"``, the paper's main model) or on ``[q, p]``
    (``"joint"``).

    Note:
        Under DDP, SIGReg's statistics are averaged over all ranks (the
        global batch); see :class:`~stable_pretraining.losses.LeHamiLoss`.

    :param encoder_name: timm model name or a pre-built ``nn.Module`` mapping
        frames ``[N, 3, H, W]`` to ``[N, D]``.
    :param projector_dims: ``(hidden, d)`` of the projector; ``d`` is the size
        of ``q`` and of ``p`` (default ``(2048, 32)``, as in the paper).
    :param action_dim: Action size per frame; 0 for passive dynamics.
    :param flow_hidden_dim: Hidden width of the ``K`` and ``V`` MLPs.
    :param flow_layers: Linear layers per ``K`` / ``V`` MLP.
    :param dt: Integrator step, in frames.
    :param even_kinetic: Make the flow exactly time-reversible.
    :param learnable_scale: Learn a per-dimension momentum scale.
    :param momentum_weight: Weight of the momentum rollout loss.
    :param lamb: SIGReg weight.
    :param sigreg_on: ``"q"`` or ``"joint"`` (``[q, p]``).
    :param n_slices: SIGReg random projections.
    :param low_resolution: Adapt the first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = LeHami("resnet18", projector_dims=(2048, 32), action_dim=1)
        out = model(video, actions)  # clips [B, T, C, H, W], [B, T - 1, 1]
        out.loss.backward()
        q = out.embedding  # detached positions [B, T, d]

        model.eval()
        features = model(frames).embedding  # single frames [B, C, H, W] -> [B, D]

        # or train with spt.Manager, which calls model(batch, stage="fit")
        # on {"video": ..., "action": ...} batches.
    """

    forward_fn = lehami
    meta = META
    inputs = _video_and_action

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_tiny_patch16_224",
        projector_dims: Sequence[int] = (2048, 32),
        action_dim: int = 0,
        flow_hidden_dim: int = 1024,
        flow_layers: int = 3,
        dt: float = 1.0,
        even_kinetic: bool = False,
        learnable_scale: bool = True,
        momentum_weight: float = 1.0,
        lamb: float = 0.25,
        sigreg_on: str = "q",
        n_slices: int = 1024,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            encoder = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            encoder = encoder_name
        self.encoder = encoder
        self.embed_dim = self._infer_dim()
        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, latent_dim) tuple")
        projector_hidden_dim, latent_dim = projector_dims
        self.projector = nn.Sequential(
            nn.Linear(self.embed_dim, projector_hidden_dim),
            nn.BatchNorm1d(projector_hidden_dim),
            nn.GELU(),
            nn.Linear(projector_hidden_dim, latent_dim),
        )
        action_embed_dim = 2 * latent_dim if action_dim else 0
        self.action_encoder = (
            nn.Sequential(
                nn.Linear(action_dim, 4 * action_embed_dim),
                nn.SiLU(),
                nn.Linear(4 * action_embed_dim, action_embed_dim),
            )
            if action_dim
            else None
        )
        self.flow = SeparableHamiltonianFlow(
            latent_dim,
            action_embed_dim,
            flow_hidden_dim,
            flow_layers,
            dt,
            learnable_scale=learnable_scale,
            even_kinetic=even_kinetic,
        )
        self.lehami_loss = LeHamiLoss(
            momentum_weight=momentum_weight,
            lamb=lamb,
            sigreg_on=sigreg_on,
            n_slices=n_slices,
        )
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.dt = dt

    @torch.no_grad()
    def _infer_dim(self) -> int:
        was_training = self.encoder.training
        self.encoder.eval()
        out = self.encoder(torch.zeros(1, 3, 224, 224))
        self.encoder.train(was_training)
        return out.shape[-1]

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """Positions ``q`` ``[B, T, d]`` of frames ``[B, T, C, H, W]``."""
        b, t = video.shape[:2]
        features = self.encoder(video.flatten(0, 1))
        return self.projector(features).view(b, t, self.latent_dim)

    def _embed_actions(
        self, actions: Optional[torch.Tensor], dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if self.action_encoder is None:
            return None
        if actions is None:
            raise ValueError(f"this model takes actions of size {self.action_dim}")
        return self.action_encoder(actions.to(dtype))

    def rollout(
        self,
        context: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        substeps: int = 1,
        backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict future, or past, phase-space states from four frames.

        Args:
            context: Frames ``[B, T, C, H, W]`` with ``T >= 4``. The rollout
                starts at the last frame, or at the first one if ``backward``.
            actions: ``[B, K, action_dim]`` in time order: the actions that
                follow the last context frame, or, if ``backward``, those that
                lead up to the first one. ``None`` when ``action_dim`` is 0.
            steps: Number of steps ``K`` when there are no actions.
            substeps: Leapfrog steps per frame, each of size ``dt / substeps``.
                More of them follow the learned Hamiltonian more closely, but
                the model is trained with one step per frame, so they can
                predict the frames less well when the motion per frame is large.
            backward: Predict the frames before the context instead of those
                after it.

        Returns:
            ``(q, p)``, each ``[B, K, d]``: the state ``1, ..., K`` frames after
            the last context frame, or before the first one if ``backward``.
        """
        if substeps < 1:
            raise ValueError(f"substeps must be at least 1, got {substeps}")
        if context.shape[1] < CAUSAL_WINDOW:
            raise ValueError(f"rollout needs {CAUSAL_WINDOW} context frames")
        dt = self.flow.dt / substeps
        if backward:
            # The causal stencil on reversed frames, with a negative spacing,
            # gives the momentum at the first frame from that frame and later ones.
            q = self.encode(context[:, :CAUSAL_WINDOW]).flip(1)
            p_t = causal_momentum(q, -self.flow.dt)
            dt = -dt
        else:
            q = self.encode(context[:, -CAUSAL_WINDOW:])
            p_t = causal_momentum(q, self.flow.dt)
        # At least fp32 between steps: in fp16/bf16, small steps round away.
        dtype = torch.promote_types(q.dtype, torch.float32)
        q_t, p_t = q[:, -1].to(dtype), p_t.to(dtype)
        u = self._embed_actions(actions, q.dtype)
        if backward and u is not None:
            u = u.flip(1)
        steps = u.shape[1] if u is not None else steps
        if steps is None:
            raise ValueError("pass actions or steps")
        qs, ps = [], []
        for k in range(steps):
            for _ in range(substeps):
                q_t, p_t = self.flow(q_t, p_t, None if u is None else u[:, k], dt)
            qs.append(q_t.to(q.dtype))
            ps.append(p_t.to(q.dtype))
        return torch.stack(qs, 1), torch.stack(ps, 1)
