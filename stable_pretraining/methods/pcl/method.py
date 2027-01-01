"""PCL: Prototypical Contrastive Learning (Li et al., ICLR 2021).

Reference: https://arxiv.org/abs/2005.04966
"""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import pcl
from .loss import ProtoNCELoss
from .meta import META

__all__ = ["PCL", "PCLClusteringState", "PCLOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
PCLOutput = MethodOutput


def _pcl_inputs(
    view1: torch.Tensor,
    view2: Optional[torch.Tensor] = None,
    indices: Optional[torch.Tensor] = None,
) -> dict:
    """Pack ``model(view1, view2, indices)`` into the batch dict of :func:`pcl`."""
    return {"view1": view1, "view2": view2, "indices": indices}


class PCLClusteringState(nn.Module):
    """Store one clustering resolution as non-trainable buffers.

    Args:
        assignments: Cluster ID for each dataset index, of shape [N].
        prototypes: Cluster centroids of shape [K, D].
        concentrations: Per-cluster temperatures of shape [K].
    """

    def __init__(
        self,
        assignments: torch.Tensor,
        prototypes: torch.Tensor,
        concentrations: torch.Tensor,
    ) -> None:
        super().__init__()

        self.register_buffer("assignments", assignments.detach().clone())
        self.register_buffer("prototypes", prototypes.detach().clone())
        self.register_buffer("concentrations", concentrations.detach().clone())


class PCL(Method):
    """Train with instance InfoNCE and, after warm-up, multi-resolution ProtoNCE :cite:`li2021prototypical`.

    Use :class:`PCLClusteringCallback` to refresh cluster assignments and
    :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to update
    the momentum encoder.

    Runs :func:`~stable_pretraining.forward.pcl` on batches with ``view1``,
    ``view2`` and dataset ``indices``. Called on tensors,
    ``model(view1, view2, indices=indices)`` trains in train mode; in eval
    mode, or with ``view2=None``, it returns the momentum encoder's embedding
    of ``view1`` with a zero loss.

    Args:
        encoder_name: A timm model name or an encoder that returns
            one embedding per image.
        projector_dims: Hidden and output dimensions of the projection head.
        queue_length: Maximum number of momentum keys retained in the queue.
            Under DDP this is the capacity of the shared queue across all ranks.
        temperature: Instance InfoNCE temperature and mean prototype temperature.
        ema_decay: Exponential moving average coefficient for the momentum encoder
            and projection head.
        low_resolution: Adapt a timm backbone for small images.
        pretrained: Initialize a timm backbone from pretrained weights.
        num_proto_negatives: Number of distinct negative prototypes (the paper's
            ``r``) sampled per batch and clustering resolution. Under DDP each
            rank samples from the shared bank, excluding its own batch positives.
            The paper uses ``r = 16000`` with 25k-100k clusters on ImageNet; the
            small default suits CIFAR-scale cluster counts. Every cluster count
            must exceed the number of distinct clusters in a batch plus ``r``,
            otherwise the training step raises ``ValueError``.
    """

    forward_fn = pcl
    meta = META
    inputs = _pcl_inputs

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet18",
        projector_dims: Sequence[int] = (512, 128),
        queue_length: int = 4096,
        temperature: float = 0.2,
        ema_decay: float = 0.999,
        low_resolution: bool = False,
        pretrained: bool = False,
        num_proto_negatives: int = 2,
    ) -> None:
        super().__init__()

        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if queue_length < 1:
            raise ValueError("queue_length must be positive")
        if not isinstance(num_proto_negatives, int) or num_proto_negatives < 1:
            raise ValueError("num_proto_negatives must be a positive integer")
        if len(projector_dims) != 2:
            raise ValueError("projector_dims must contain two dimensions")

        if isinstance(encoder_name, str):
            encoder = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            encoder = encoder_name

        with torch.no_grad():
            embed_dim = encoder(torch.zeros(1, 3, 224, 224)).shape[-1]

        hidden_dim, output_dim = projector_dims
        self.embed_dim = embed_dim
        self.temperature = temperature

        projector = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

        self.backbone = TeacherStudentWrapper(
            encoder,
            warm_init=True,
            base_ema_coefficient=ema_decay,
            final_ema_coefficient=ema_decay,
        )

        self.projector = TeacherStudentWrapper(
            projector,
            warm_init=True,
            base_ema_coefficient=ema_decay,
            final_ema_coefficient=ema_decay,
        )

        self.queue = UnsortedQueue(
            max_length=queue_length,
            shape=(output_dim,),
            dtype=torch.float32,
        )

        self.prototype_loss_fn = ProtoNCELoss()

        self.register_buffer(
            "cluster_assignments",
            torch.empty(0, dtype=torch.long),
        )
        self.register_buffer(
            "cluster_prototypes",
            torch.empty(0, output_dim),
        )
        self.register_buffer(
            "cluster_concentrations",
            torch.empty(0),
        )

        self.num_proto_negatives = num_proto_negatives
        self.additional_clusterings = nn.ModuleList()

    @property
    def _clustering_dtype(self) -> torch.dtype:
        # Distance and quantile kernels require at least FP32 on CPU.
        return torch.promote_types(self.cluster_prototypes.dtype, torch.float32)

    @torch.no_grad()
    def set_clustering(
        self,
        assignments: torch.Tensor,
        prototypes: torch.Tensor,
        concentrations: torch.Tensor,
    ) -> None:
        """Replace all stored clustering levels with a single resolution.

        Args:
            assignments: Long tensor of shape [N] mapping dataset indices to
                cluster IDs in the range [0, K).
            prototypes: Centroids of shape [K, D] in the projection space.
            concentrations: Positive temperatures of shape [K].
        """
        if assignments.ndim != 1 or assignments.dtype != torch.long:
            raise ValueError("assignments must be a 1D long tensor")

        if prototypes.ndim != 2:
            raise ValueError("prototypes must have shape [K, D]")

        if prototypes.shape[1] != self.cluster_prototypes.shape[1]:
            raise ValueError("Prototype dimension mismatch")

        k = prototypes.shape[0]

        if concentrations.shape != (k,):
            raise ValueError("concentrations must have shape [K]")

        if assignments.numel() == 0 or k == 0:
            raise ValueError("Clustering must not be empty")

        if not torch.all((assignments >= 0) & (assignments < k)).item():
            raise ValueError("Cluster assignment out of range")

        if not torch.isfinite(prototypes).all().item():
            raise ValueError("Prototypes must be finite")

        if not torch.isfinite(concentrations).all().item():
            raise ValueError("Concentrations must be finite and positive")

        if not torch.all(concentrations > 0).item():
            raise ValueError("Concentrations must be positive")

        device = self.cluster_prototypes.device

        self.cluster_assignments = assignments.detach().to(device=device).clone()
        self.cluster_prototypes = prototypes.detach().to(device=device).clone()
        self.cluster_concentrations = concentrations.detach().to(device=device).clone()

        self.additional_clusterings = nn.ModuleList()

    @torch.no_grad()
    def set_clusterings(
        self,
        clusterings: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Replace the stored clustering levels for prototype training.

        Args:
            clusterings: One tuple of assignments [N], prototypes [K, D] and
                concentrations [K] per resolution. Each level uses the same
                dataset order and projection dimension. K may vary by level.
        """
        if not clusterings:
            raise ValueError("At least one clustering is required")

        num_samples = clusterings[0][0].numel()
        output_dim = self.cluster_prototypes.shape[1]
        device = self.cluster_prototypes.device

        # Validate every resolution before modifying model state.
        for assignments, prototypes, concentrations in clusterings:
            if assignments.ndim != 1 or assignments.dtype != torch.long:
                raise ValueError("Invalid clustering assignments")

            if assignments.numel() != num_samples or num_samples == 0:
                raise ValueError("All clusterings must have the same N")

            if prototypes.ndim != 2 or prototypes.shape[1] != output_dim:
                raise ValueError("Invalid prototype dimensions")

            k = prototypes.shape[0]
            if k == 0 or concentrations.shape != (k,):
                raise ValueError("Invalid concentration dimensions")

            if not torch.all((assignments >= 0) & (assignments < k)).item():
                raise ValueError("Cluster assignment out of range")

            if not torch.isfinite(prototypes).all().item():
                raise ValueError("Prototypes must be finite")

            if not torch.isfinite(concentrations).all().item():
                raise ValueError("Concentrations must be finite")

            if not torch.all(concentrations > 0).item():
                raise ValueError("Concentrations must be positive")

        prepared = [
            (
                assignments.to(device=device, dtype=torch.long),
                prototypes.to(device=device),
                concentrations.to(device=device),
            )
            for assignments, prototypes, concentrations in clusterings
        ]

        first = prepared[0]
        extra_states = nn.ModuleList(
            PCLClusteringState(*state) for state in prepared[1:]
        )

        # The first resolution preserves the existing interface.
        self.set_clustering(*first)

        self.additional_clusterings = extra_states

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Restore dynamically sized clustering buffers before loading."""
        names = (
            "cluster_assignments",
            "cluster_prototypes",
            "cluster_concentrations",
        )

        for name in names:
            key = prefix + name
            if key in state_dict:
                saved = state_dict[key]
                current = getattr(self, name)

                if current.shape != saved.shape:
                    setattr(
                        self,
                        name,
                        torch.empty(
                            saved.shape,
                            dtype=current.dtype,
                            device=current.device,
                        ),
                    )

        base = prefix + "additional_clusterings."
        level_ids = set()

        for key in state_dict:
            if key.startswith(base):
                suffix = key[len(base) :]
                parts = suffix.split(".")

                if len(parts) == 2 and parts[0].isdigit():
                    level_ids.add(int(parts[0]))

        if level_ids:
            expected = set(range(max(level_ids) + 1))
            if level_ids != expected:
                error_msgs.append("Non-contiguous additional clustering indices")
            else:
                device = self.cluster_prototypes.device

                states = []
                for level in sorted(level_ids):
                    level_prefix = f"{base}{level}."

                    keys = [
                        level_prefix + "assignments",
                        level_prefix + "prototypes",
                        level_prefix + "concentrations",
                    ]

                    if not all(key in state_dict for key in keys):
                        error_msgs.append(
                            f"Incomplete clustering state at level {level}"
                        )
                        continue

                    states.append(
                        PCLClusteringState(
                            state_dict[keys[0]].to(device),
                            state_dict[keys[1]].to(device),
                            state_dict[keys[2]].to(device),
                        )
                    )

                if len(states) == len(level_ids):
                    self.additional_clusterings = nn.ModuleList(states)
        else:
            self.additional_clusterings = nn.ModuleList()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
