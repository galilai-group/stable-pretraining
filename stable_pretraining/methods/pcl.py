"""PCL: Prototypical Contrastive Learning (Li et al., ICLR 2021).

Reference: https://arxiv.org/abs/2005.04966
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch.nn as nn
from transformers.utils import ModelOutput
from torch.utils.data import DataLoader

from stable_pretraining import Module
from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue

from stable_pretraining.forward import pcl
from stable_pretraining.losses.pcl import ProtoNCELoss

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback


@torch.no_grad()
def kmeans(
    features: torch.Tensor,
    num_clusters: int,
    num_iterations: int = 20,
    seed: int = 0,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cluster momentum features using Euclidean k-means.

    Args:
        features: Feature matrix of shape [N, D], with one row per sample.
        num_clusters: Number of centroids K. K must be smaller than N and
            at most the number of distinct feature vectors.
        num_iterations: Maximum number of centroid updates.
        seed: Seed for choosing the initial centroids.
        temperature: Target mean of the per-cluster temperatures.

    Returns:
        assignments: Cluster IDs [N].
        prototypes: Normalized centroids [K, D].
        concentrations: Prototype temperatures [K].
    """
    if features.ndim != 2 or not features.is_floating_point():
        raise ValueError("features must be a floating-point [N, D] tensor")
    if not torch.isfinite(features).all().item():
        raise ValueError("features must be finite")
    if num_iterations < 1:
        raise ValueError("num_iterations must be positive")

    n, _ = features.shape

    if not 1 <= num_clusters <= n:
        raise ValueError("num_clusters must be between 1 and N")
    if num_clusters == n:
        raise ValueError(
            "PCL concentration estimation requires some non-singleton clusters"
        )
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    # Repeated identical vectors cannot be separated reliably by
    # nearest-centroid assignment alone.
    if torch.unique(features, dim=0).shape[0] < num_clusters:
        raise ValueError("Not enough distinct features for clustering")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(n, generator=generator)[:num_clusters]
    centroids = features[indices.to(features.device)].clone()

    def repair_empty_clusters(assignments, centers):
        """Give empty clusters samples from clusters with >1 member."""
        counts = torch.bincount(assignments, minlength=num_clusters)
        empty_ids = torch.where(counts == 0)[0]

        for empty_id in empty_ids.tolist():
            # Choose the point furthest from its assigned center,
            # considering only clusters that can spare a member.
            distances = (features - centers[assignments]).square().sum(dim=1)

            eligible = counts[assignments] > 1
            distances[~eligible] = -1

            donor = int(distances.argmax().item())
            old_id = int(assignments[donor].item())

            assignments[donor] = empty_id
            counts[old_id] -= 1
            counts[empty_id] += 1

        return assignments

    def compute_centroids(assignments):
        centers = torch.zeros_like(centroids)
        centers.index_add_(0, assignments, features)

        counts = torch.bincount(assignments, minlength=num_clusters)
        centers /= counts[:, None]
        return centers

    for _ in range(num_iterations):
        distances = torch.cdist(features, centroids).square()
        assignments = distances.argmin(dim=1)
        assignments = repair_empty_clusters(assignments, centroids)

        updated = compute_centroids(assignments)

        if torch.allclose(updated, centroids, atol=1e-6, rtol=1e-6):
            centroids = updated
            break

        centroids = updated

    assignments = torch.cdist(features, centroids).square().argmin(dim=1)

    assignments = repair_empty_clusters(assignments, centroids)

    # Recompute means to match the returned assignments.
    raw_centroids = compute_centroids(assignments)

    concentrations = estimate_concentrations(
        features,
        assignments,
        raw_centroids,
        temperature=temperature,
    )

    prototypes = F.normalize(raw_centroids, dim=1)

    return assignments, prototypes, concentrations


@torch.no_grad()
def estimate_concentrations(
    features: torch.Tensor,
    assignments: torch.Tensor,
    raw_centroids: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Estimate PCL prototype-specific temperatures.

    Args:
        features: Embeddings [N, D].
        assignments: Cluster IDs [N].
        raw_centroids: Unnormalized k-means centers [K, D].
        temperature: Desired mean prototype temperature.

    Returns:
        Positive prototype temperatures [K]. A cluster with zero dispersion
        after clipping uses the smallest positive clipped value. If all
        clipped values are zero, each cluster uses the requested temperature.
    """
    if features.ndim != 2 or raw_centroids.ndim != 2:
        raise ValueError("Expected 2D feature and centroid matrices")
    if features.shape[1] != raw_centroids.shape[1]:
        raise ValueError("Feature and centroid dimensions must match")
    if assignments.shape != (features.shape[0],):
        raise ValueError("Invalid assignment shape")
    if assignments.dtype != torch.long:
        raise ValueError("Assignments must have dtype torch.long")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not torch.isfinite(features).all().item():
        raise ValueError("Features must be finite")
    if not torch.isfinite(raw_centroids).all().item():
        raise ValueError("Centroids must be finite")

    k = raw_centroids.shape[0]

    if not torch.all((assignments >= 0) & (assignments < k)).item():
        raise ValueError("Cluster assignment out of range")

    phi = torch.zeros(k, device=features.device, dtype=features.dtype)
    counts = torch.bincount(assignments, minlength=k)

    for cluster_id in range(k):
        count = int(counts[cluster_id].item())

        if count > 1:
            members = features[assignments == cluster_id]
            distances = torch.linalg.vector_norm(
                members - raw_centroids[cluster_id],
                dim=1,
            )

            phi[cluster_id] = distances.mean() / torch.log(
                torch.tensor(
                    count + 10.0,
                    device=features.device,
                    dtype=features.dtype,
                )
            )

    # Singleton and empty clusters follow the reference fallback.
    valid = counts > 1

    if valid.any():
        phi[~valid] = phi[valid].max()
    else:
        raise ValueError("At least one cluster must contain two or more samples")

    if not torch.isfinite(phi).all().item():
        raise ValueError("Degenerate cluster concentrations")

    lower = torch.quantile(phi, 0.10)
    upper = torch.quantile(phi, 0.90)
    phi = phi.clamp(min=lower, max=upper)
    if (phi == 0).any():
        positive = phi[phi > 0]
        if positive.numel() == 0:
            return torch.full_like(phi, temperature)
        phi = phi.clamp_min(positive.min())

    phi = temperature * phi / phi.mean()
    return phi


@torch.no_grad()
def extract_clustering_features(
    model: "PCL",
    dataloader: DataLoader,
) -> torch.Tensor:
    """Extract one momentum projection per dataset sample.

    Args:
        model: PCL model whose teacher encoder and projector supply the features.
        dataloader: Loader that visits each dataset index exactly once. Batches
            contain ``image`` of shape [B, C, H, W] and ``indices`` of shape [B].

    Returns:
        L2-normalized representations [N, D], ordered by index.
    """
    num_samples = len(dataloader.dataset)
    output_dim = model.cluster_prototypes.shape[1]
    teacher_param = next(
        model.backbone.teacher.parameters(), model.backbone.ema_coefficient
    )
    device = teacher_param.device

    features = torch.empty(
        num_samples, output_dim, device=device, dtype=model._clustering_dtype
    )
    visited = torch.zeros(num_samples, dtype=torch.bool, device=device)

    was_training = model.training

    try:
        model.eval()

        for batch in dataloader:
            images = batch["image"].to(teacher_param)
            indices = batch["indices"].to(device=device, dtype=torch.long)

            if indices.ndim != 1:
                raise ValueError("indices must have shape [B]")
            if indices.numel() != images.shape[0]:
                raise ValueError("indices and images batch sizes differ")
            if not torch.all((indices >= 0) & (indices < num_samples)).item():
                raise ValueError("Dataset index out of range")
            if torch.unique(indices).numel() != indices.numel():
                raise ValueError("Duplicate dataset indices in batch")
            if visited[indices].any().item():
                raise ValueError("Dataset index visited more than once")

            embeddings = model.backbone.forward_teacher(images)
            projections = model.projector.forward_teacher(embeddings)
            features[indices] = F.normalize(projections.to(features.dtype), dim=-1)
            visited[indices] = True

        if not visited.all().item():
            raise ValueError("Feature extraction did not visit every dataset sample")

        return features

    finally:
        model.train(was_training)


@dataclass
class PCLOutput(ModelOutput):
    """Output of the Prototypical Contrastive Learning method."""

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    queries: Optional[torch.Tensor] = None
    keys: Optional[torch.Tensor] = None
    instance_loss: Optional[torch.Tensor] = None
    prototype_loss: Optional[torch.Tensor] = None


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


class PCL(Module):
    """Train with instance InfoNCE and, after warm-up, multi-resolution ProtoNCE.

    Use :class:`PCLClusteringCallback` to refresh cluster assignments and
    :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to update
    the momentum encoder.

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

    def forward(
        self,
        view1: torch.Tensor | dict[str, torch.Tensor],
        view2: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        stage: str | None = None,
    ) -> PCLOutput | dict[str, torch.Tensor]:
        """Compute contrastive losses for two views or embed a single view.

        Args:
            view1: First image tensor or a batch dictionary containing
                ``view1`` and, for training, ``view2`` and any required ``indices``.
            view2: Second image tensor for direct two-view calls. Omit it
                to extract embeddings from the momentum encoder.
            indices: Dataset indices for direct two-view calls. Required once
                cluster assignments are available.
            stage: For dictionary inputs, ``"fit"`` selects two-view training
                and other stages select embedding extraction. It may also be
                passed positionally, ``model(batch, "fit")``, as callbacks that
                wrap ``forward`` (e.g. ``OnlineProbe``) call it.

        Returns:
            A dictionary for batch inputs or a ``PCLOutput`` for tensor inputs.
            Both contain the embedding and loss. Single-view loss is zero.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return pcl(self, view1, stage)

        batch = {"view1": view1, "view2": view2, "indices": indices}
        return PCLOutput(**pcl(self, batch, stage="fit"))


class PCLClusteringCallback(Callback):
    """Refresh PCL clustering at configured epoch boundaries.

    Under DDP, rank 0 uses the full clustering dataloader and broadcasts each
    resolution's results to the other ranks. The loader must be unsharded and
    visit every dataset index once, even when training uses a distributed sampler.

    Args:
        dataloader: Full dataset loader providing ``image`` and ``indices``.
        num_clusters: Number of clusters or a sequence of counts for
            multi-resolution clustering. Each count must be at least two.
        warmup_epochs: Number of epochs before the first clustering refresh.
        refresh_every: Interval in epochs between successive refreshes.
        num_iterations: Maximum number of k-means iterations per resolution.
        seed: Base seed for k-means, offset by epoch and resolution index.
    """

    def __init__(
        self,
        dataloader: DataLoader,
        num_clusters: Union[int, Sequence[int]],
        warmup_epochs: int = 1,
        refresh_every: int = 1,
        num_iterations: int = 20,
        seed: int = 0,
    ) -> None:
        super().__init__()

        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be nonnegative")
        if refresh_every < 1:
            raise ValueError("refresh_every must be positive")
        if num_iterations < 1:
            raise ValueError("num_iterations must be positive")

        if isinstance(num_clusters, int):
            cluster_counts = (num_clusters,)
        else:
            cluster_counts = tuple(num_clusters)

        if not cluster_counts:
            raise ValueError("At least one cluster count is required")

        if any(not isinstance(k, int) or k < 2 for k in cluster_counts):
            raise ValueError("Cluster counts must be integers >= 2")

        self.dataloader = dataloader
        self.cluster_counts = cluster_counts
        self.warmup_epochs = warmup_epochs
        self.refresh_every = refresh_every
        self.num_iterations = num_iterations
        self.seed = seed

    def on_train_epoch_start(self, trainer: Trainer, pl_module: PCL) -> None:
        """Refresh cluster assignments when the current epoch is due.

        Args:
            trainer: Lightning trainer providing the epoch and distributed strategy.
            pl_module: PCL model that receives the new clustering levels.
        """
        epoch = trainer.current_epoch

        if epoch < self.warmup_epochs:
            return

        if (epoch - self.warmup_epochs) % self.refresh_every != 0:
            return

        if trainer.world_size == 1:
            pl_module.set_clusterings(self._cluster(pl_module, epoch))
            return

        clusterings = []
        error = None
        if trainer.is_global_zero:
            try:
                clusterings = self._cluster(pl_module, epoch)
            except Exception as exc:
                error = exc

        # Propagate loader and clustering errors before entering tensor collectives.
        failure = trainer.strategy.broadcast(
            f"{type(error).__name__}: {error}" if error is not None else None,
            src=0,
        )
        if failure is not None:
            raise RuntimeError(f"PCL clustering failed on rank 0: {failure}") from error

        if not trainer.is_global_zero:
            num_samples = len(self.dataloader.dataset)
            dim = pl_module.cluster_prototypes.shape[1]
            device = pl_module.device
            dtype = pl_module._clustering_dtype
            clusterings = [
                (
                    torch.empty(num_samples, dtype=torch.long, device=device),
                    torch.empty(num_clusters, dim, device=device, dtype=dtype),
                    torch.empty(num_clusters, device=device, dtype=dtype),
                )
                for num_clusters in self.cluster_counts
            ]

        for clustering in clusterings:
            for tensor in clustering:
                dist.broadcast(tensor, src=0)

        pl_module.set_clusterings(clusterings)

    def _cluster(
        self, pl_module: PCL, epoch: int
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        features = extract_clustering_features(pl_module, self.dataloader)
        clusterings = []
        for level, num_clusters in enumerate(self.cluster_counts):
            assignments, prototypes, concentrations = kmeans(
                features,
                num_clusters=num_clusters,
                num_iterations=self.num_iterations,
                seed=self.seed + epoch + level,
                temperature=pl_module.temperature,
            )

            clusterings.append((assignments, prototypes, concentrations))

        return clusterings
