"""Forward functions for self-supervised learning methods.

This module provides pre-defined forward functions for various SSL methods
that can be used with the Module class. These functions define the training
logic for each method and can be specified in YAML configs or Python code.

Available forward functions:
    - ``supervised`` — standard supervised training
    - ``align_uniform`` — alignment and uniformity self-supervised learning
    - ``diet`` — sample-index classification for DIET
    - ``simclr`` — SimCLR contrastive learning
    - ``poly_view`` — Poly-View contrastive learning with M views
    - ``adnce`` — adaptive negative weighting for contrastive learning
    - ``mmcr`` — maximum manifold capacity representations
    - ``bayesncl`` — Bayesian gated nonnegative contrastive learning
    - ``flatnce`` — FlatNCE self-normalized contrastive learning
    - ``costar`` — COSTAR contrastive learning over history prefixes
    - ``flip`` — FLIP masked image-text contrastive learning
    - ``spectral`` — spectral contrastive learning
    - ``directclr`` — contrastive learning without a trainable projector
    - ``byol`` — BYOL momentum self-distillation
    - ``directpred`` — DirectPred, BYOL with a directly set linear predictor
    - ``resa`` — ReSA contrastive learning with Sinkhorn self-assignment
    - ``mec`` — MEC maximum entropy coding
    - ``sfrik`` — SFRIK spherical distribution matching
    - ``vicreg`` — VICReg variance-invariance-covariance regularization
    - ``simco`` — SimCo dual-temperature cross-view contrastive learning
    - ``sce`` — SCE similarity contrastive estimation
    - ``corinfomax`` — agreement and running-covariance log-determinants
    - ``frossl`` — FroSSL multiview objective
    - ``lpjepa`` — Rectified LpJEPA invariance and distribution matching
    - ``barlow_twins`` — Barlow Twins cross-correlation alignment
    - ``cplearn`` — CPLearn prior matching over a frozen random code dictionary
    - ``swav`` — SwAV online clustering
    - ``twist`` — TWIST twin class distribution estimation
    - ``nnclr`` — NNCLR nearest-neighbor contrastive learning
    - ``all4one`` — All4One neighbour, centroid, and feature contrast
    - ``msf`` — MSF mean shift toward memory-bank nearest neighbors
    - ``dino`` — DINO self-distillation with multi-crop
    - ``dinov2`` — DINOv2 with iBOT masked patch prediction
    - ``rotnet`` — RotNet image-rotation prediction
    - ``pcl`` — Prototypical Contrastive Learning
    - ``rcaux`` — reachability-calibrated latent world-model training
    - ``equimod`` — EquiMod augmentation-equivariance module on SimCLR
    - ``jem`` — JEM patch-level alignment across views on one patch grid
    - ``local_dim`` — local Deep InfoMax (JSD estimator, optional prior)
    - ``dcl`` — decoupled contrastive learning
    - ``simdinov2`` — SimDINOv2 coding-rate self-distillation with masked patches
    - ``lambda_jepa`` — λ-JEPA multi-view invariance with SACReg
    - ``lehami`` — LeHami symplectic Hamiltonian world model on video clips
    - ``cmc`` — CMC contrastive multiview coding across color-space channels
    - ``subjepa`` — action-conditioned latent world modeling
    - ``point_jepa`` — Point-JEPA latent prediction on XYZ point clouds
    - ``iwm`` — IWM action-conditioned latent prediction across views
    - ``siglip`` — SigLIP image-text pretraining with a pairwise sigmoid loss

These are the lightweight composable form of each method. For full
``LightningModule`` implementations of 30+ SSL methods (BYOL, DINO, MAE,
iBOT, MoCo, SimMIM, VICRegL, etc.), see ``stable_pretraining/methods/``
and the complete catalog in ``METHODS.md``.

Example:
    Using in a YAML config::

        module:
          _target_: stable_pretraining.Module
          forward: stable_pretraining.forward.simclr
          backbone: ...
          projector: ...

    Using in Python code::

        from stable_pretraining import Module
        from stable_pretraining.forward import simclr

        module = Module(forward=simclr, backbone=backbone, projector=projector)
"""

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .callbacks.queue import find_or_create_queue_callback, OnlineQueue
from .losses.bayesncl import straight_through_gate
from .losses.pcl import select_prototypes
from .utils import all_gather, get_rank, get_world_size


def _get_views_list(batch: dict):
    """Convert multi-view batch to list of views."""
    if "views" in batch:
        return batch["views"]
    elif "image" not in batch:
        # Dict of named views - convert to list. Non-dict entries are metadata
        # such as the ``batch_idx`` that ``Module.training_step`` injects.
        return [v for v in batch.values() if isinstance(v, dict)]
    else:
        # Single view, return None as sentinel
        return None


def _gather_pcl_keys(keys: torch.Tensor) -> torch.Tensor:
    if get_world_size() == 1:
        return keys

    local_size = keys.new_tensor([len(keys)], dtype=torch.long)
    sizes = [part.item() for part in all_gather(local_size)]
    # Gloo requires equal tensor sizes even when ranks have different local batches.
    padded_keys = F.pad(keys, (0, 0, 0, max(sizes) - len(keys)))
    return torch.cat(
        [part[:size] for part, size in zip(all_gather(padded_keys), sizes)]
    )


def pcl(self, batch: dict[str, Any], stage: str | None) -> dict[str, torch.Tensor]:
    """Compute PCL instance InfoNCE and, after clustering, ProtoNCE.

    Args:
        self: Module with teacher/student backbone and projector, a key queue,
            a ProtoNCE loss, and PCL clustering state.
        batch: A dictionary with ``view1``, ``view2`` for training, and dataset
            ``indices`` once clustering is active. Evaluation uses ``image``
            (falling back to ``view1``) and passes ``label`` through.
        stage: Training (``"fit"``) requires both view keys. Other stages
            extract the momentum encoder's embedding.

    Returns:
        Training returns the total loss, teacher embedding, queries, keys,
        instance loss and, after clustering, prototype loss. Evaluation
        returns the teacher embedding and a scalar zero loss.

    Note:
        Introduced in :cite:`li2021prototypical`. Under DDP, the instance
        queue contains keys from all ranks. Each rank
        computes ProtoNCE using its own batch's positive prototypes and samples
        its own negatives from the shared clustering results.
    """
    if stage != "fit":
        # Evaluation: prefer the deterministic ``image`` used by the rest of the
        # library, falling back to ``view1``.
        images = batch["image"] if "image" in batch else batch["view1"]
        with torch.no_grad():
            embedding = self.backbone.forward_teacher(images)
        out = {"loss": embedding.new_zeros(()), "embedding": embedding.detach()}
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    view1 = batch["view1"]
    view2 = batch["view2"]
    indices = batch.get("indices")

    if view2 is None:
        with torch.no_grad():
            embedding = self.backbone.forward_teacher(view1)

        return {"loss": embedding.new_zeros(()), "embedding": embedding.detach()}

    embedding_student = self.backbone.forward_student(view1)
    q = self.projector.forward_student(embedding_student)
    q = F.normalize(q, dim=-1)

    with torch.no_grad():
        embedding_teacher = self.backbone.forward_teacher(view2)
        k = self.projector.forward_teacher(embedding_teacher)
        k = F.normalize(k, dim=-1)

    # Snapshot the queue so this batch's keys cannot act as their own negatives.
    with torch.no_grad():
        negatives = (
            self.queue.get()
            .detach()
            .clone()
            .to(
                device=q.device,
                dtype=q.dtype,
            )
        )

    positive_logits = (q * k).sum(dim=-1, keepdim=True)

    if negatives.shape[0] > 0:
        negative_logits = q @ negatives.T
        logits = torch.cat([positive_logits, negative_logits], dim=1)
    else:
        logits = positive_logits

    logits = logits / self.temperature

    targets = torch.zeros(
        q.shape[0],
        device=q.device,
        dtype=torch.long,
    )

    instance_loss = F.cross_entropy(logits, targets)

    prototype_loss = None
    total_loss = instance_loss

    if self.cluster_assignments.numel() > 0:
        if indices is None:
            raise ValueError("Dataset indices are required after clustering")

        if indices.ndim != 1 or indices.shape[0] != q.shape[0]:
            raise ValueError("Invalid batch indices shape")

        if indices.dtype != torch.long:
            raise ValueError("indices must have dtype torch.long")

        indices = indices.to(self.cluster_assignments.device)

        if not torch.all(
            (indices >= 0) & (indices < self.cluster_assignments.numel())
        ).item():
            raise ValueError("Dataset index out of range")

        clusterings = [
            (
                self.cluster_assignments,
                self.cluster_prototypes,
                self.cluster_concentrations,
            )
        ]

        for state in self.additional_clusterings:
            clusterings.append(
                (
                    state.assignments,
                    state.prototypes,
                    state.concentrations,
                )
            )

        losses = []

        for assignments, prototypes, concentrations in clusterings:
            batch_assignments = assignments[indices]

            pos, neg, pos_phi, neg_phi = select_prototypes(
                prototypes=prototypes,
                assignments=batch_assignments,
                concentrations=concentrations,
                num_negatives=self.num_proto_negatives,
            )

            level_loss = self.prototype_loss_fn(
                queries=q,
                positive_prototypes=pos,
                negative_prototypes=neg,
                positive_concentrations=pos_phi,
                negative_concentrations=neg_phi,
            )

            losses.append(level_loss)

        prototype_loss = torch.stack(losses).mean()
        total_loss = instance_loss + prototype_loss

    if self.training:
        with torch.no_grad():
            self.queue.append(_gather_pcl_keys(k.detach().to(torch.float32)))

    output = {
        "loss": total_loss,
        "instance_loss": instance_loss,
        "embedding": embedding_teacher.detach(),
        "queries": q,
        "keys": k.detach(),
    }
    if prototype_loss is not None:
        output["prototype_loss"] = prototype_loss
    self.log(
        f"{stage}/loss",
        total_loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    self.log(f"{stage}/instance_loss", instance_loss, on_step=True, sync_dist=True)
    if prototype_loss is not None:
        self.log(
            f"{stage}/prototype_loss", prototype_loss, on_step=True, sync_dist=True
        )
    return output


def _get_views_by_prefix(
    batch: dict, global_prefix: str = "global", local_prefix: str = "local"
):
    """Separate views by key prefix into global and local views.

    Args:
        batch: Input batch, either:
            - {"views": {"global_1": ..., "local_1": ...}}
            - {"global_1": ..., "local_1": ...} (direct dict)
            - {"image": ...} (single view, returns (None, None))
        global_prefix: Prefix for global view keys (default: "global")
        local_prefix: Prefix for local view keys (default: "local")

    Returns:
        Tuple of (global_views_list, local_views_list, all_views_list), or (None, None, None) for single view.

    Raises:
        ValueError: If views are in list format or if no keys with global_prefix are found
    """
    # Get views dict
    if "views" in batch:
        views_data = batch["views"]
        if isinstance(views_data, list):
            raise ValueError(
                f"Expected dict of named views with '{global_prefix}' and '{local_prefix}' key prefixes, "
                f"but got a list of {len(views_data)} views. "
                "Please use MultiViewTransform with a dict of named views "
                f"(e.g., {{'{global_prefix}_1': ..., '{global_prefix}_2': ..., '{local_prefix}_1': ...}})."
            )
        views_dict = views_data
    elif "image" not in batch:
        # Direct dict of named views
        views_dict = batch
    else:
        # Single view
        return None, None, None

    # Separate views by prefix
    global_views = []
    local_views = []

    for key, view in views_dict.items():
        if key.startswith(global_prefix):
            global_views.append(view)
        elif key.startswith(local_prefix):
            local_views.append(view)

    # Validate that global views exist
    if len(global_views) == 0:
        raise ValueError(
            f"No views with '{global_prefix}' prefix found in keys: {list(views_dict.keys())}. "
            f"Please ensure keys contain '{global_prefix}' (e.g., '{global_prefix}_1', '{global_prefix}_2')."
        )

    all_views = global_views + local_views
    return global_views, local_views, all_views


def rcaux(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for RC-aux latent world-model training.

    The world model owns the architecture-specific encoding and rollout logic.
    It must return ``embedding`` with shape ``(batch, time, dim)`` and, during
    training, ``prediction`` with shape ``(batch, horizon, dim)``. The first
    predicted target defaults to the final ``horizon`` states of ``embedding``;
    set ``module.context_index`` to use another alignment. An optional scalar
    ``regularization_loss`` is included according to the weight in ``RCauxLoss``.

    Under DDP, cross-trajectory negatives are local to each rank (per GPU).
    No latent all-gather is performed; ``sync_dist`` only aggregates logged
    diagnostics. A local batch of one has no cross-trajectory negatives.

    Args:
        self: Module instance with ``world_model`` and ``rcaux_loss`` attributes.
        batch: Trajectory batch consumed by ``world_model``.
        stage: Training stage, such as ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        World-model outputs augmented with the RC-aux loss terms during training
        and a batch label when one is available.

    Raises:
        TypeError: If the world model does not return a dictionary.
        KeyError: If a required world-model output is missing.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import rcaux
            from stable_pretraining.losses import RCauxLoss

            module = spt.Module(
                forward=rcaux,
                world_model=world_model,
                rcaux_loss=RCauxLoss(embedding_dim=256, max_horizon=5),
                optim={"optimizer": {"type": "AdamW", "lr": 3e-4}},
            )
    """
    world_output = self.world_model(batch)
    if not isinstance(world_output, dict):
        raise TypeError("world_model must return a dictionary")
    if "embedding" not in world_output:
        raise KeyError("world_model output must contain 'embedding'")

    out = dict(world_output)
    if "label" in batch and "label" not in out:
        out["label"] = batch["label"]

    if self.training:
        if "prediction" not in world_output:
            raise KeyError(
                "world_model output must contain 'prediction' during training"
            )
        context_index = getattr(self, "context_index", None)
        losses = self.rcaux_loss(
            encoded=world_output["embedding"],
            predicted=world_output["prediction"],
            context_index=context_index,
            regularization_loss=world_output.get("regularization_loss"),
        )
        out.update(losses)
        for name, value in losses.items():
            self.log(
                f"{stage}/{name}",
                value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=name == "loss",
            )

    return out


def supervised(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for standard supervised training.

    This function implements traditional supervised learning with labels,
    useful for baseline comparisons and fine-tuning pre-trained models.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - classifier: Classification head (e.g., Linear layer)
            - supervised_loss: Loss function for supervised learning
        batch: Input batch dictionary containing:
            - 'image': Tensor of images [N, C, H, W]
            - 'label': Ground truth labels [N] (optional, for loss computation)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'logits': Classification predictions
            - 'loss': Supervised loss (if labels provided)

    Note:
        Unlike SSL methods, this function uses actual labels for training
        and is primarily used for evaluation or supervised baselines.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import supervised

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=supervised,
                backbone=backbone,
                classifier=torch.nn.Linear(2048, 10),
                supervised_loss=torch.nn.CrossEntropyLoss(),
                optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
            )
    """
    out = {}
    out["embedding"] = self.backbone(batch["image"])
    out["logits"] = self.classifier(out["embedding"])

    if "label" in batch:
        if not hasattr(self, "supervised_loss"):
            raise ValueError(
                "supervised requires 'supervised_loss' to be provided (e.g., nn.CrossEntropyLoss()). "
                "Pass it when constructing the Module: Module(..., supervised_loss=nn.CrossEntropyLoss(), ...)"
            )
        out["loss"] = self.supervised_loss(out["logits"], batch["label"])
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    return out


def _diet_index_loss(
    self, embedding: torch.Tensor, sample_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return DIET's ``(logits, loss)`` for embeddings and their dataset indices."""
    if sample_idx.ndim != 1 or sample_idx.shape[0] != embedding.shape[0]:
        raise ValueError("sample_idx must have shape [batch_size]")
    targets = sample_idx.to(device=embedding.device, dtype=torch.long)
    if torch.any((targets < 0) | (targets >= self.num_samples)):
        raise ValueError("sample_idx values must be in [0, num_samples)")
    logits = self.index_classifier(embedding)
    loss = torch.nn.functional.cross_entropy(
        logits, targets, label_smoothing=self.label_smoothing
    )
    return logits, loss


def diet(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DIET (Datum Index as Target).

    DIET trains a backbone without a projector by classifying each training
    image into its own class, its stable dataset index, with a bias-free
    linear classifier and a label-smoothed cross-entropy. Semantic labels are
    passed through only for downstream evaluation callbacks.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - index_classifier: Bias-free ``nn.Linear(embed_dim, num_samples)``
            - num_samples: Number of training examples (index classes)
            - label_smoothing: Cross-entropy label smoothing (0.8 in the paper)
        batch: Single-view dict with ``image`` and, during training, the stable
            dataset index ``sample_idx`` (added by ``spt.data`` datasets)
        stage: Lightning stage ('fit', 'validate', 'test' or 'predict')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from the backbone
            - 'loss': Index-classification loss (zero outside training)
            - 'logits': Index logits (``None`` outside training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in :cite:`balestriero2023unsupervised`. Every training
        example is its own class, so ``index_classifier`` has
        ``embed_dim * num_samples`` parameters.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import diet

            backbone = spt.backbone.from_timm("resnet18", num_classes=0)
            module = spt.Module(
                forward=diet,
                backbone=backbone,
                index_classifier=torch.nn.Linear(512, 50_000, bias=False),
                num_samples=50_000,
                label_smoothing=0.8,
                optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
            )
    """
    embedding = self.backbone(batch["image"])
    logits = None
    if self.training and stage not in {"validate", "test", "predict"}:
        sample_idx = batch.get("sample_idx")
        if sample_idx is None:
            raise ValueError("DIET training requires stable sample_idx targets")
        logits, loss = _diet_index_loss(self, embedding, sample_idx)
        if getattr(self, "_trainer", None) is not None:
            self.log(
                f"{stage}/loss",
                loss,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        loss = embedding.new_zeros(())

    return {
        "loss": loss,
        "embedding": embedding,
        "logits": logits,
        "label": batch.get("label"),
    }


def directclr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Train on a fixed subspace and expose full backbone features for evaluation.

    Args:
        self: Module with ``backbone``, ``subspace_dim`` and ``directclr_loss``.
        batch: Two view dictionaries under ``views`` during training, or an
            ``image`` tensor during evaluation. Optional labels are used only
            by evaluation callbacks and are repeated in view order.
        stage: Lightning stage: ``fit``, ``validate``, ``test`` or ``predict``.

    Returns:
        Full ``embedding`` and optional ``label`` tensors. During training,
        also returns scalar ``loss`` and the selected ``projection`` subspace.

    Note:
        Implements DirectCLR from Jing et al., ICLR 2022. Views pass through
        the backbone separately, preserving per-view BatchNorm statistics.
        Selecting dimensions is a fixed operation, not a trainable projector.
    """
    if (
        isinstance(self.subspace_dim, bool)
        or not isinstance(self.subspace_dim, int)
        or self.subspace_dim < 1
    ):
        raise ValueError("subspace_dim must be a positive integer")
    views = _get_views_list(batch)
    if views is None:
        if self.training:
            raise ValueError("DirectCLR training requires exactly two views")
        out = {"embedding": self.backbone(batch["image"])}
        if "label" in batch:
            out["label"] = batch["label"]
        return out
    if len(views) != 2:
        raise ValueError("DirectCLR requires exactly two views")

    embeddings = [self.backbone(view["image"]) for view in views]
    if (
        embeddings[0].ndim != 2
        or embeddings[0].shape != embeddings[1].shape
        or not 1 <= self.subspace_dim <= embeddings[0].shape[-1]
    ):
        raise ValueError(
            "backbone must return matching [N, D] with 1 <= subspace_dim <= D"
        )
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if any("label" in view for view in views):
        if not all(
            "label" in view and view["label"].shape[0] == emb.shape[0]
            for view, emb in zip(views, embeddings)
        ):
            raise ValueError("both views must supply labels aligned with embeddings")
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [embedding[:, : self.subspace_dim] for embedding in embeddings]
        out["projection"] = torch.cat(projections, dim=0)
        out["loss"] = self.directclr_loss(*projections)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=embeddings[0].shape[0],
        )
    return out


def simclr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SimCLR (Simple Contrastive Learning of Representations).

    SimCLR learns representations by maximizing agreement between differently
    augmented views of the same image via a contrastive loss in the latent space.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head mapping features to latent space
            - simclr_loss: NT-Xent contrastive loss function
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': NT-Xent contrastive loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the SimCLR paper :cite:`chen2020simple`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import simclr

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=simclr,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                simclr_loss=spt.losses.NTXEntLoss(temperature=0.5),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - SimCLR requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"SimCLR requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.simclr_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def poly_view(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Poly-View contrastive learning.

    Generalizes :func:`simclr` from 2 to ``M`` augmented views per sample. All
    views are encoded and projected in one call, and the ``M`` projections are
    passed together to a poly-view loss.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - projector: Projection head mapping features to latent space
            - poly_view_loss: :class:`~stable_pretraining.losses.PVCLoss` or
              :class:`~stable_pretraining.losses.SufficientStatisticsLoss`

        batch: Either ``M >= 2`` views (from MultiViewTransform, as a list or a
            dict of named views) or a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features of all views, ``[M * B, D]``,
              view-major (all samples of view 0, then view 1, ...)
            - 'loss': Poly-view contrastive loss (during training only)
            - 'label': Labels aligned with 'embedding' (if present)

    Raises:
        ValueError: If a multi-view batch has fewer than 2 views, or views of
            different shapes.

    Note:
        Introduced in the Poly-View paper :cite:`shidani2024polyview`. With two
        views every poly-view loss equals NT-Xent.

        The views are concatenated and encoded in a single backbone call, so
        BatchNorm normalizes over all ``M * B`` views together rather than over
        each view's ``B`` samples. This follows the paper (one ``net(X_a)`` call
        over all views in Algorithm 1, with synchronized BatchNorm) and
        SimCLR's `reference implementation
        <https://github.com/google-research/simclr/blob/master/tf2/model.py>`_,
        and keeps the BatchNorm batch the
        same size as ``M`` varies. :func:`simclr` encodes each view separately,
        so with two views the two functions agree exactly only for backbones
        and projectors without BatchNorm.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import poly_view

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=poly_view,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                poly_view_loss=spt.losses.PVCLoss(temperature=0.1),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) < 2:
            raise ValueError(
                f"Poly-view requires at least 2 views, got {len(views)}. "
                "Use MultiViewTransform with M >= 2 transforms."
            )

        images = [view["image"] for view in views]
        if any(img.shape != images[0].shape for img in images):
            raise ValueError(
                "Poly-view encodes all views in one backbone call, so every view "
                "must have the same shape; got "
                f"{[tuple(img.shape) for img in images]}."
            )
        # One call over all views (view-major), so BatchNorm statistics cover
        # all M * B views, as in the paper, instead of B samples per view.
        out["embedding"] = self.backbone(torch.cat(images, dim=0))

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = self.projector(out["embedding"]).chunk(len(views))
            out["loss"] = self.poly_view_loss(list(projections))
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def adnce(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Run ADNCE on two augmented views, or extract single-view features.

    Args:
        self: Bound Module with ``backbone``, ``projector``, and ``adnce_loss``.
            The backbone must return a tensor of shape ``[B, D]`` and the
            projector must return a tensor of shape ``[B, P]``.
        batch: Dictionary containing ``views`` as a list, tuple, or dictionary
            of two view dictionaries, or two directly named view dictionaries.
            Each view contains ``image`` and optionally ``label``. A shared
            top-level ``label`` is also supported. Evaluation additionally
            accepts a single dictionary containing ``image``. Other top-level
            metadata, including the runtime's ``batch_idx``, is ignored.
        stage: Runtime stage: ``fit``, ``validate``, ``test``, or ``predict``.
            The aliases ``train`` and ``val`` are also accepted.

    Returns:
        Encoder ``embedding`` and optional aligned ``label``. For two views,
        outputs are concatenated in view order, with shape ``[2B, D]`` for
        embeddings. Training additionally returns the scalar ``loss``.

    Raises:
        ValueError: If the stage, views, or labels do not follow this contract.

    Note:
        Labels are provided only for evaluation callbacks and never enter the
        contrastive loss. The encoder and projector both learn during training.
    """
    if stage not in ("fit", "train", "validate", "val", "test", "predict"):
        raise ValueError(f"ADNCE received an unsupported stage: {stage!r}")
    if not isinstance(batch, dict):
        raise ValueError("ADNCE expects a dictionary batch.")
    training = self.training and stage in ("fit", "train")
    single_view = "image" in batch and "views" not in batch
    if single_view:
        views = [batch]
    else:
        views = batch.get("views", batch)
        if isinstance(views, dict):
            views = [
                view
                for view in views.values()
                if isinstance(view, dict) and "image" in view
            ]
        if not isinstance(views, (list, tuple)) or len(views) != 2:
            raise ValueError("ADNCE requires exactly two view dictionaries.")
    if training and single_view:
        raise ValueError("ADNCE training requires exactly two views.")
    if any(not isinstance(view, dict) or "image" not in view for view in views):
        raise ValueError("Each ADNCE view must be a dictionary containing 'image'.")
    images = [view["image"] for view in views]
    if any(not isinstance(image, torch.Tensor) or image.ndim < 2 for image in images):
        raise ValueError("ADNCE images must be batched tensors.")
    batch_size = images[0].shape[0]
    if any(image.shape[0] != batch_size for image in images):
        raise ValueError("ADNCE views must have equal batch sizes.")

    labels = [view.get("label", batch.get("label")) for view in views]
    has_labels = any(label is not None for label in labels)
    if has_labels and any(
        not isinstance(label, torch.Tensor)
        or label.ndim == 0
        or label.shape[0] != batch_size
        for label in labels
    ):
        raise ValueError(
            "ADNCE labels must be present and batch-aligned for every view."
        )

    embeddings = [self.backbone(image) for image in images]
    if any(
        not isinstance(embedding, torch.Tensor)
        or embedding.ndim != 2
        or embedding.shape[0] != batch_size
        for embedding in embeddings
    ):
        raise ValueError(
            "ADNCE backbone must return a [batch_size, feature_dim] tensor."
        )
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if has_labels:
        out["label"] = torch.cat(labels, dim=0)
    if training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["loss"] = self.adnce_loss(*projections)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
    return out


def simco(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode two augmented views and apply SimCo's dual-temperature objective.

    Args:
        self: Module with ``backbone``, ``projector``, and ``simco_loss``.
        batch: Two view dictionaries under ``views``, or one image dictionary
            for evaluation. Optional labels and sample indices must be tensors
            in both views, or missing/None in both views.
        stage: Runtime stage supplied by Module (fit, validate, or test).

    Returns:
        Backbone embeddings, optional labels and sample indices; training also
        returns the scalar symmetric dual-temperature loss.

    Note:
        Introduced in :cite:`zhang2022dual`. Both views receive gradients.
        The hardness ratio is detached inside the loss. Evaluation bypasses
        the projector. Labels only feed probes.
    """
    views = _get_views_list(batch)
    if views is None:
        out = {"embedding": self.backbone(batch["image"])}
        for key in ("label", "sample_idx"):
            if batch.get(key) is not None:
                out[key] = batch[key]
        return out
    if isinstance(views, dict):
        views = list(views.values())
    if len(views) != 2:
        raise ValueError(f"SimCo requires exactly 2 views, got {len(views)}")
    embeddings = [self.backbone(view["image"]) for view in views]
    out = {"embedding": torch.cat(embeddings)}
    for key in ("label", "sample_idx"):
        values = [view.get(key) for view in views]
        if all(value is None for value in values):
            continue
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise ValueError(
                f"SimCo '{key}' must be a tensor in both views, "
                "or missing/None in both views"
            )
        if (
            any(
                value.ndim == 0 or value.shape[0] != embedding.shape[0]
                for value, embedding in zip(values, embeddings)
            )
            or values[0].shape[1:] != values[1].shape[1:]
        ):
            raise ValueError(
                f"SimCo '{key}' must have matching shapes after the batch "
                "dimension and one entry per image in each view"
            )
        out[key] = torch.cat(values)
    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        loss = self.simco_loss(*projections)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SimCo loss")
        out["loss"] = loss
        self.log_dict(
            {
                f"{stage}/loss": loss,
            },
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=embeddings[0].shape[0],
        )
    return out


def mmcr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute MMCR from aligned multi-view dictionaries.

    Args:
        self: Module with ``backbone``, ``projector``, and ``mmcr_loss``.
        batch: ``{"views": [view, ...]}``, a dict of named views (optionally
            under ``views``), or a single ``{"image": tensor}`` for evaluation.
            Each view contains ``image`` and optionally ``label``. Sample
            order must agree across views; image resolutions may differ.
        stage: Runtime stage, e.g. ``fit``, ``validate``, ``test`` or ``predict``.

    Returns:
        Dict with view-major ``embedding`` and optional ``label``. Training
        also returns view-major raw ``projection`` and scalar ``loss``.

    Raises:
        ValueError: If training lacks two aligned views, batch sizes differ,
            labels are only partially provided, or outputs are not matrices.

    Note:
        Introduced in the MMCR paper :cite:`yerxa2023learning`.
        ``self.training`` controls loss computation. Evaluation skips the
        projector. Projections are stacked along the view axis for MMCR,
        while callback outputs remain concatenated in view-major order.
    """
    views = _get_views_list(batch)
    if isinstance(views, dict):
        views = list(views.values())
    if views is None:
        if self.training:
            raise ValueError("MMCR training requires at least two views")
        out = {"embedding": self.backbone(batch["image"])}
        if "label" in batch:
            out["label"] = batch["label"]
        return out
    if not views or (self.training and len(views) < 2):
        raise ValueError(
            "MMCR training requires at least two views; evaluation needs one"
        )
    batch_size = views[0]["image"].shape[0]
    if batch_size < 1 or any(view["image"].shape[0] != batch_size for view in views):
        raise ValueError("MMCR views must have equal nonempty batch sizes")
    labelled = ["label" in view for view in views]
    if any(labelled) and not all(labelled):
        raise ValueError("Labels must be provided in all views or in none")
    if all(labelled) and any(view["label"].shape[0] != batch_size for view in views):
        raise ValueError("Each view needs one label per sample")
    embeddings = [self.backbone(view["image"]) for view in views]
    if any(emb.ndim != 2 or emb.shape[0] != batch_size for emb in embeddings):
        raise ValueError("MMCR backbone must return [B, D] embeddings")
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if all(labelled):
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [self.projector(emb) for emb in embeddings]
        if any(z.ndim != 2 or z.shape[0] != batch_size for z in projections):
            raise ValueError("MMCR projector must return [B, D] projections")
        out["projection"] = torch.cat(projections, dim=0)
        out["loss"] = self.mmcr_loss(torch.stack(projections, dim=1))
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
    return out


def _bayesncl_objective(
    self, embeddings: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gate the nonnegative projections of two stacked views and score them.

    Shared by :func:`bayesncl` and :class:`~stable_pretraining.methods.BayesNCL`.

    Args:
        self: Module with ``projector``, ``gating_head``, ``bayesncl_loss``,
            ``gate_temperature`` and ``gate_threshold``.
        embeddings: Encoder features of both views, stacked as ``[2B, D]``.

    Returns:
        Normalized gated projections ``[2B, P]``, sigmoid gate probabilities
        ``[2B, P]`` and the scalar BayesNCL loss.
    """
    projected = self.projector(embeddings)
    smooth = F.gelu(projected)
    nonnegative = F.relu(projected).detach() + (smooth - smooth.detach())
    projections = F.normalize(nonnegative, dim=-1)
    gates, probabilities = straight_through_gate(
        self.gating_head(embeddings.detach()),
        temperature=self.gate_temperature,
        threshold=self.gate_threshold,
    )
    projections = F.normalize(projections * gates.float(), dim=-1)
    z_i, z_j = projections.chunk(2)
    p_i, p_j = probabilities.chunk(2)
    return projections, probabilities, self.bayesncl_loss(z_i, z_j, p_i, p_j)


def bayesncl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for BayesNCL.

    BayesNCL learns nonnegative representations with binary feature gates and
    a contrastive objective regularized by a Bernoulli KL penalty.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head mapping features to latent space
            - gating_head: Head predicting binary feature gate probabilities
            - bayesncl_loss: Contrastive loss with Bernoulli KL regularization
            - gate_temperature: Sigmoid temperature for the feature gates
            - gate_threshold: Probability threshold for opening a gate
        batch: Dictionary of two views (from MultiViewTransform), each containing
            'image' and optionally 'label', or a single image dictionary for evaluation
        stage: Runtime stage name used as the logging prefix.

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': Contrastive loss plus weighted KL penalty (during training only)
            - 'label': Labels if present (for probes/callbacks)
            - 'projection': Normalized gated projections (during training only)
            - 'gate_probabilities': Sigmoid gate probabilities (during training only)

        Multi-view embeddings, labels, projections, and gate probabilities are
        concatenated in view order.

    Note:
        Follows the reference's default STE and rep_relu configuration. The
        nonnegative projection uses ReLU values with GELU gradients. Gates
        receive detached encoder features. Both views must have the same size.

    Example:
        ::

            import torch
            import stable_pretraining as spt

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=spt.forward.bayesncl,
                backbone=backbone,
                projector=torch.nn.Sequential(
                    torch.nn.Linear(2048, 2048),
                    torch.nn.ReLU(),
                    torch.nn.Linear(2048, 256),
                ),
                gating_head=torch.nn.Sequential(
                    torch.nn.Linear(2048, 2048),
                    torch.nn.ReLU(),
                    torch.nn.Linear(2048, 256),
                ),
                bayesncl_loss=spt.losses.BayesNCLLoss(),
                gate_temperature=1.0,
                gate_threshold=0.5,
                optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is None:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(f"BayesNCL requires exactly 2 views, got {len(views)}")
    if views[0]["image"].size(0) != views[1]["image"].size(0):
        raise ValueError("BayesNCL views must have matching batch sizes")

    embeddings = torch.cat([self.backbone(view["image"]) for view in views], dim=0)
    out["embedding"] = embeddings
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if self.training:
        projections, probabilities, out["loss"] = _bayesncl_objective(self, embeddings)
        out["projection"] = projections
        out["gate_probabilities"] = probabilities
        if self._trainer is not None:
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=views[0]["image"].size(0),
            )
    return out


def flatnce(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Learn two-view representations using the FlatNCE objective.

    Args:
        self: Module with ``backbone``, ``projector``, and ``flatnce_loss``
            attributes, normally a :class:`~stable_pretraining.losses.FlatNCELoss`.
        batch: Two view dicts under ``views`` (a list or named dict), or a
            single ``image`` dict for evaluation. Views may include ``label``.
        stage: Logging stage, e.g. ``fit``, ``validate``, or ``test``.

    Returns:
        Dict with backbone ``embedding``, optional ``label``, and a scalar
        ``loss`` for two-view training. Embeddings and labels are concatenated
        in view order.

    Note:
        Introduced in :cite:`chen2021flatnce`. Uses SimCLR's encoder/projector
        and callback contract. The loss is numerically one even while
        gradients train the model; use probes to measure representation
        quality. Single-view evaluation skips the loss.
    """
    out = {}
    views = _get_views_list(batch)
    if views is not None:
        if isinstance(views, dict):
            views = list(views.values())
        if len(views) != 2:
            raise ValueError(
                f"FlatNCE requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.flatnce_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def cmc(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for CMC (Contrastive Multiview Coding).

    CMC learns representations by maximizing agreement between two "views"
    of the same image that are different channels of CIE Lab color space —
    the L (luminance) channel and the ab (chrominance) channels — rather
    than between two independently augmented copies. Because the two views
    have a different number of channels, each is processed by its own
    encoder/projector pair.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone_l: Feature extraction network for the L (1-channel) view
            - backbone_ab: Feature extraction network for the ab (2-channel) view
            - projector_l: Projection head for the L embedding
            - projector_ab: Projection head for the ab embedding
            - cmc_loss: Bidirectional InfoNCE loss (e.g. ``spt.losses.CLIPLoss``)
            - queue_l / queue_ab (optional): :class:`~stable_pretraining.callbacks.queues.UnsortedQueue`
              FIFO queues of past L / ab projections. If both are present,
              each view is additionally contrasted against the *other* view's
              queue (extra negatives only; the paper instead samples 16384
              negatives from a per-instance momentum memory bank); if absent,
              negatives are only the in-batch/cross-GPU candidates (see Note
              below).

        batch: A list of exactly 2 view dicts produced by
            ``stable_pretraining.data.transforms.RGBToLabViews`` — the L
            view first, the ab view second.
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Concatenation of the L and ab embeddings
            - 'loss': Bidirectional InfoNCE loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the CMC paper :cite:`tian2020contrastive`. Negatives are
        the *other* samples of the batch, gathered across all DDP ranks (via
        ``cmc_loss``, e.g. :class:`~stable_pretraining.losses.CLIPLoss`'s own
        ``all_gather``) — so under DDP every anchor is contrasted against
        every other rank's batch, not just its own. When ``queue_l`` /
        ``queue_ab`` are set, each rank *additionally* contrasts against its
        own FIFO memory bank of earlier projections; the bank itself is
        **not** gathered or synchronized across ranks (each rank keeps and
        checkpoints its own, following
        :class:`~stable_pretraining.methods.pirl.PIRL`'s ``UnsortedQueue``
        usage) — it only adds more negatives, it does not change which
        in-batch candidates are shared across GPUs.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import cmc
            from stable_pretraining.callbacks.queues import UnsortedQueue

            module = spt.Module(
                forward=cmc,
                backbone_l=spt.backbone.from_torchvision(
                    "resnet18", low_resolution=True, in_channels=1
                ),
                backbone_ab=spt.backbone.from_torchvision(
                    "resnet18", low_resolution=True, in_channels=2
                ),
                projector_l=torch.nn.Linear(512, 128),
                projector_ab=torch.nn.Linear(512, 128),
                cmc_loss=spt.losses.CLIPLoss(temperature=0.07),
                # Optional memory-bank negatives (paper uses 16384); omit
                # queue_l/queue_ab to use in-batch negatives only.
                queue_l=UnsortedQueue(max_length=16384, shape=(128,)),
                queue_ab=UnsortedQueue(max_length=16384, shape=(128,)),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is None or len(views) != 2:
        raise ValueError(
            "CMC requires exactly 2 views (L and ab), produced by "
            "stable_pretraining.data.transforms.RGBToLabViews. "
            f"Got {0 if views is None else len(views)} view(s)."
        )

    l_view, ab_view = views
    l_features = self.backbone_l(l_view["image"])
    ab_features = self.backbone_ab(ab_view["image"])
    out["embedding"] = torch.cat([l_features, ab_features], dim=-1)

    if "label" in l_view:
        out["label"] = l_view["label"]

    if self.training:
        l_proj = self.projector_l(l_features)
        ab_proj = self.projector_ab(ab_features)

        queue_l = getattr(self, "queue_l", None)
        queue_ab = getattr(self, "queue_ab", None)
        if queue_l is not None and queue_ab is not None:
            bank_l = queue_l.get().detach()
            bank_ab = queue_ab.get().detach()
            out["loss"] = _cmc_bidirectional_loss(
                self.cmc_loss, l_proj, ab_proj, bank_l, bank_ab
            )
            queue_l.append(l_proj.detach())
            queue_ab.append(ab_proj.detach())
        else:
            out["loss"] = _cmc_bidirectional_loss(self.cmc_loss, l_proj, ab_proj)

        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    return out


def spectral(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute spectral contrastive learning outputs from a batch dictionary.

    Args:
        self: Module instance with ``backbone``, ``projector``, and
            ``spectral_loss`` attributes. The loss is typically
            :class:`~stable_pretraining.losses.SpectralContrastiveLoss`.
        batch: Two view dictionaries under ``"views"`` or arbitrary named keys
            during training. Evaluation accepts a single ``"image"`` batch or
            multiple views. Each view may carry a ``"label"`` tensor.
        stage: Lightning stage, used to name the loss metric.

    Returns:
        Dictionary with concatenated ``"embedding"`` tensors, ``"label"`` when
        supplied, and a scalar ``"loss"`` during training.

    Raises:
        ValueError: If training does not receive exactly two views, or an
            evaluation batch contains no images.

    Note:
        Non-view metadata such as the ``batch_idx`` injected by Module is
        ignored. Evaluation uses only the backbone, without a projector or
        distributed loss collective. This function also implements the batch
        dictionary interface of :class:`~stable_pretraining.SpectralCL`.
        Introduced in :cite:`haochen2021provable`.
    """
    if "views" in batch:
        views = list(batch["views"])
    elif "image" in batch:
        views = [batch]
    else:
        views = [v for v in batch.values() if isinstance(v, dict) and "image" in v]

    if self.training and len(views) != 2:
        raise ValueError(
            f"SpectralCL training needs exactly 2 views per sample, got {len(views)}"
        )
    if not views:
        raise ValueError("SpectralCL evaluation needs at least one image view")

    embeddings = [self.backbone(view["image"]) for view in views]
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["loss"] = self.spectral_loss(projections[0], projections[1])
        if self._trainer is not None:
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=embeddings[0].size(0),
            )
    return out


def byol(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for BYOL (Bootstrap Your Own Latent).

    BYOL learns representations without negative pairs by using a momentum-based
    target network and predicting target projections from online projections.

    Args:
        self: Module instance with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - predictor: Online network predictor
            - byol_loss: BYOL loss function (optional, uses MSE if not provided)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone (EMA target)
            - 'loss': BYOL loss between predictions and targets (during training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the BYOL paper :cite:`grill2020bootstrap`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import byol

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.from_torchvision("resnet50")
            )
            projector = spt.TeacherStudentWrapper(torch.nn.Linear(2048, 256))
            module = spt.Module(
                forward=byol,
                backbone=backbone,
                projector=projector,
                predictor=torch.nn.Linear(256, 256),
                byol_loss=spt.losses.BYOLLoss(),
                optim={"optimizer": {"type": "Adam", "lr": 3e-4}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - BYOL requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"BYOL requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = [view["image"] for view in views]

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        # Get online embeddings for both views
        online_features = [self.backbone.forward_student(img) for img in images]

        # Return early if not training
        if not self.training:
            with torch.no_grad():
                all_images = torch.cat(images, dim=0)
                target_only_features = self.backbone.forward_teacher(all_images)
            return {"embedding": target_only_features.detach(), **out}

        # Process online network
        online_proj = [self.projector.forward_student(feat) for feat in online_features]
        online_pred = [self.predictor(proj) for proj in online_proj]

        # Process target network
        with torch.no_grad():
            target_features = [self.backbone.forward_teacher(img) for img in images]
            target_proj = [
                self.projector.forward_teacher(feat) for feat in target_features
            ]

        if not hasattr(self, "byol_loss"):
            raise ValueError(
                "byol requires 'byol_loss' to be provided (e.g., spt.losses.BYOLLoss()). "
                "Pass it when constructing the Module: Module(..., byol_loss=spt.losses.BYOLLoss(), ...)"
            )

        # Compute loss between view pairs
        loss = (
            self.byol_loss(online_pred[0], target_proj[1])
            + self.byol_loss(online_pred[1], target_proj[0])
        ) / 2

        out["embedding"] = torch.cat(target_features, dim=0).detach()
        out["loss"] = loss
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    else:
        # Single-view validation
        images = batch["image"]

        if "label" in batch:
            out["label"] = batch["label"]

        # Just return embeddings for validation
        with torch.no_grad():
            target_only_features = self.backbone.forward_teacher(images)
        out["embedding"] = target_only_features.detach()

    return out


def directpred(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DirectPred (BYOL with a directly set predictor).

    DirectPred trains like BYOL (online network, EMA target network, symmetric
    normalized MSE), but its linear predictor is not learned: it is set in
    closed form from a running correlation estimate of the online projections,
    sharing its eigenvectors with square-root eigenvalues. After the
    predictions of a step are computed, the predictor is refreshed with that
    step's projections and the new weight is used from the next step on.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - predictor: :class:`~stable_pretraining.backbone.DirectPredictor`
            - byol_loss: BYOL loss function
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone
            - 'loss': DirectPred (BYOL) loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in :cite:`tian2021understanding`. Like BYOL, it requires
        the ``TeacherStudentCallback`` to update the EMA target network.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import directpred

            module = spt.Module(
                forward=directpred,
                backbone=spt.backbone.TeacherStudentWrapper(backbone),
                projector=spt.backbone.TeacherStudentWrapper(projector),
                predictor=spt.backbone.DirectPredictor(128, rho=0.3, eps=0.1),
                byol_loss=spt.losses.BYOLLoss(),
                optim={"optimizer": {"type": "SGD", "lr": 0.03, "momentum": 0.9}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - DirectPred requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"DirectPred requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = [view["image"] for view in views]

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if not self.training:
            with torch.no_grad():
                target_only_features = self.backbone.forward_teacher(
                    torch.cat(images, dim=0)
                )
            return {"embedding": target_only_features.detach(), **out}

        # Online network: backbone -> projector -> directly set predictor
        online_features = [self.backbone.forward_student(img) for img in images]
        online_proj = [self.projector.forward_student(feat) for feat in online_features]
        online_pred = [self.predictor(proj) for proj in online_proj]

        # Target network (EMA, no gradient)
        with torch.no_grad():
            target_features = [self.backbone.forward_teacher(img) for img in images]
            target_proj = [
                self.projector.forward_teacher(feat) for feat in target_features
            ]

        if not hasattr(self, "byol_loss"):
            raise ValueError(
                "directpred requires 'byol_loss' to be provided (e.g., spt.losses.BYOLLoss()). "
                "Pass it when constructing the Module: Module(..., byol_loss=spt.losses.BYOLLoss(), ...)"
            )

        loss = (
            self.byol_loss(online_pred[0], target_proj[1])
            + self.byol_loss(online_pred[1], target_proj[0])
        ) / 2

        # Refresh the predictor from this step's projections (used next step)
        self.predictor.update(torch.cat(online_proj, dim=0))

        out["embedding"] = torch.cat(target_features, dim=0).detach()
        out["loss"] = loss
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    else:
        # Single-view validation
        if "label" in batch:
            out["label"] = batch["label"]
        with torch.no_grad():
            out["embedding"] = self.backbone.forward_teacher(batch["image"]).detach()

    return out


def resa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for ReSA (Representation Self-Assignment).

    ReSA trains the student to predict soft targets built from its own
    similarity structure. Sinkhorn-Knopp balances the cosine similarities
    between the student's and the teacher's backbone features of the first
    view, and each student projection is compared with the teacher projections
    of the other views (see :class:`~stable_pretraining.losses.ReSALoss`).

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for the projection head
            - resa_loss: ReSALoss instance
        batch: Either a list of view dicts (from MultiViewTransform) or a single
            dict (for validation/single-view). The first view is the assignment
            view (weakly augmented in the paper); the teacher sees the first two
            views.
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Teacher backbone features (EMA target)
            - 'loss': ReSA loss (during training only)
            - 'resa_assignment': Detached soft targets, for monitoring callbacks
              (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the ReSA paper :cite:`weng2025clustering`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import resa

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.from_torchvision("resnet18", low_resolution=True)
            )
            projector = spt.TeacherStudentWrapper(torch.nn.Linear(512, 512))
            module = spt.Module(
                forward=resa,
                backbone=backbone,
                projector=projector,
                resa_loss=spt.losses.ReSALoss(),
                optim={"optimizer": {"type": "SGD", "lr": 0.3, "momentum": 0.9}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) < 2:
            raise ValueError(
                f"ReSA requires at least 2 views (the assignment view first), "
                f"got {len(views)}."
            )
        images = [view["image"] for view in views]

        if not self.training:
            if "label" in views[0]:
                out["label"] = torch.cat([view["label"] for view in views], dim=0)
            with torch.no_grad():
                features = [self.backbone.forward_teacher(img) for img in images]
            out["embedding"] = torch.cat(features, dim=0).detach()
            return out

        if not hasattr(self, "resa_loss"):
            raise ValueError(
                "resa requires 'resa_loss' to be provided (e.g., spt.losses.ReSALoss()). "
                "Pass it when constructing the Module: "
                "Module(..., resa_loss=spt.losses.ReSALoss(), ...)"
            )

        # One backbone call per view keeps BatchNorm statistics per view.
        student_features = [self.backbone.forward_student(img) for img in images]
        student_proj = [self.projector.forward_student(f) for f in student_features]
        with torch.no_grad():
            teacher_features = [
                self.backbone.forward_teacher(img) for img in images[:2]
            ]
            teacher_proj = [self.projector.forward_teacher(f) for f in teacher_features]

        assignment = self.resa_loss.assignment(student_features[0], teacher_features[0])
        out["loss"] = self.resa_loss(
            student_features[0],
            teacher_features[0],
            student_proj,
            teacher_proj,
            assignment=assignment,
        )
        out["resa_assignment"] = assignment
        out["embedding"] = torch.cat(teacher_features, dim=0).detach()
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views[:2]], dim=0)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
    else:
        # Single-view validation
        if "label" in batch:
            out["label"] = batch["label"]
        with torch.no_grad():
            out["embedding"] = self.backbone.forward_teacher(batch["image"]).detach()

    return out


def _mec_lambda_inv_scale(self) -> float:
    """Return the warm-up multiplier on ``1/λ`` for the current epoch.

    Args:
        self: Module instance; reads ``current_epoch`` and the optional
            ``mec_warmup_epochs`` (default 0) and ``mec_warmup_lambda_scale``
            (default 8.0) attributes.

    Returns:
        float: Decays linearly from ``mec_warmup_lambda_scale`` at epoch 0 to
        1.0 at ``mec_warmup_epochs``, and stays at 1.0 afterwards.
    """
    warmup_epochs = getattr(self, "mec_warmup_epochs", 0)
    if self.current_epoch >= warmup_epochs:
        return 1.0
    start_scale = getattr(self, "mec_warmup_lambda_scale", 8.0)
    progress = self.current_epoch / warmup_epochs
    return start_scale + progress * (1.0 - start_scale)


def mec(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MEC (Maximum Entropy Coding).

    MEC uses the BYOL architecture (online network with predictor, EMA target
    network) but replaces the alignment loss with the coding length of the
    cross-view correlation, which both aligns views and maximizes the entropy
    of the representation.

    Args:
        self: Module instance with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - predictor: Online network predictor
            - mec_loss: MEC loss function (e.g., spt.losses.MECLoss())
            - mec_warmup_epochs (int, optional): ``1/λ`` warm-up epochs (default 0)
            - mec_warmup_lambda_scale (float, optional): Warm-up start (default 8.0)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone (EMA target)
            - 'loss': MEC loss between predictions and targets (during training)
            - 'prediction': Online predictor outputs ``[2B, P]`` (during training)
            - 'target': Target projector outputs ``[2B, P]``, detached (during training)
            - 'entropy': Coding-length entropy estimate, detached (during training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the MEC paper :cite:`liu2022self`. During the warm-up,
        ``1/λ`` decays linearly from ``mec_warmup_lambda_scale / λ`` to
        ``1/λ``. The reference implementation warms from 8x down to 1x over 10
        epochs to keep the Taylor expansion convergent; set
        ``mec_warmup_epochs=10`` to match. The warm-up here steps once per
        epoch rather than once per iteration.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import mec

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.from_torchvision("resnet50")
            )
            projector = spt.TeacherStudentWrapper(torch.nn.Linear(2048, 2048))
            module = spt.Module(
                forward=mec,
                backbone=backbone,
                projector=projector,
                predictor=torch.nn.Linear(2048, 2048),
                mec_loss=spt.losses.MECLoss(),
                mec_warmup_epochs=10,
                optim={"optimizer": {"type": "SGD", "lr": 0.5, "momentum": 0.9}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) != 2:
            raise ValueError(
                f"MEC requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = [view["image"] for view in views]

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if not self.training:
            with torch.no_grad():
                target_only_features = self.backbone.forward_teacher(
                    torch.cat(images, dim=0)
                )
            return {"embedding": target_only_features.detach(), **out}

        if not hasattr(self, "mec_loss"):
            raise ValueError(
                "mec requires 'mec_loss' to be provided (e.g., spt.losses.MECLoss()). "
                "Pass it when constructing the Module: Module(..., mec_loss=spt.losses.MECLoss(), ...)"
            )

        online_features = [self.backbone.forward_student(img) for img in images]
        online_proj = [self.projector.forward_student(feat) for feat in online_features]
        online_pred = [self.predictor(proj) for proj in online_proj]

        with torch.no_grad():
            target_features = [self.backbone.forward_teacher(img) for img in images]
            target_proj = [
                self.projector.forward_teacher(feat) for feat in target_features
            ]

        lambda_inv_scale = _mec_lambda_inv_scale(self)
        loss = (
            self.mec_loss(online_pred[0], target_proj[1], lambda_inv_scale)
            + self.mec_loss(online_pred[1], target_proj[0], lambda_inv_scale)
        ) / 2

        # Coding length μ · tr(log(I + λC)) / m, the paper's entropy estimate;
        # it should rise during training, unlike the λ-rescaled loss.
        batch_size = online_pred[0].size(0) * get_world_size()
        dim = online_pred[0].size(1)
        lambda_inv = self.mec_loss.lambda_inv(batch_size, dim) * lambda_inv_scale
        entropy = -loss.detach() * (batch_size + dim) / 2 / lambda_inv

        out["embedding"] = torch.cat(target_features, dim=0).detach()
        out["prediction"] = torch.cat(online_pred, dim=0)
        out["target"] = torch.cat(target_proj, dim=0).detach()
        out["entropy"] = entropy
        out["loss"] = loss
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        self.log(
            f"{stage}/mec_entropy",
            entropy,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(f"{stage}/mec_lambda_inv_scale", lambda_inv_scale, on_epoch=True)

    else:
        images = batch["image"]

        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            target_only_features = self.backbone.forward_teacher(images)
        out["embedding"] = target_only_features.detach()

    return out


def sfrik(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode paired views and apply SFRIK's spherical distribution objective.

    Args:
        self: Module with ``backbone``, ``projector`` and ``sfrik_loss``.
        batch: Two view dictionaries under ``views`` (a list or named mapping),
            a direct mapping of two named views, or one ``image`` dictionary
            for evaluation. Each view may include ``label`` for callbacks.
        stage: Stage name used for logging, e.g. ``fit``, ``validate``, ``test``.

    Returns:
        Backbone ``embedding`` and optional ``label`` concatenated in view
        order. Training also returns raw ``projection`` and scalar ``loss``.

    Raises:
        ValueError: Training receives a single view, or a multi-view batch
            does not contain exactly two views.

    Note:
        Training is determined by ``self.training``, as in the other forward
        functions. Evaluation bypasses both the projector and distributed loss.
        Introduced in the SFRIK paper :cite:`zheng2023sfrik`.
    """
    views = _get_views_list(batch)
    if views is None:
        if self.training:
            raise ValueError("SFRIK training requires exactly two views")
        out = {"embedding": self.backbone(batch["image"])}
        if "label" in batch:
            out["label"] = batch["label"]
        return out
    if isinstance(views, dict):
        views = list(views.values())
    if len(views) != 2:
        raise ValueError(f"SFRIK requires exactly two views, got {len(views)}")
    embeddings = [self.backbone(view["image"]) for view in views]
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if all("label" in view for view in views):
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["projection"] = torch.cat(projections, dim=0)
        out["loss"] = self.sfrik_loss(*projections)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=embeddings[0].shape[0],
        )
    return out


def _sce_step(self, view1, view2, update_queue: bool):
    """Compute the SCE loss of one step and optionally enqueue the keys.

    Shared by :func:`sce` and :class:`~stable_pretraining.methods.SCE`. The
    loss uses only the keys queued by previous steps; the current teacher keys
    (gathered from all ranks under DDP) are appended afterwards.

    Args:
        self: Module with ``backbone``/``projector`` teacher-student wrappers,
            ``sce_loss`` and ``queue``.
        view1: Student (query) view.
        view2: Teacher (key) view.
        update_queue: Whether to append the current keys to the queue.

    Returns:
        Tuple ``(loss, queries, keys)``; queries and keys are L2-normalised.
    """
    # Student representations
    q = self.projector.forward_student(self.backbone.forward_student(view1))
    q = F.normalize(q, dim=-1)

    # Momentum teacher representations
    with torch.no_grad():
        k = self.projector.forward_teacher(self.backbone.forward_teacher(view2))
        k = F.normalize(k, dim=-1)

    # Use only previously stored teacher keys
    queue_keys = self.queue.get().detach().clone().to(device=q.device, dtype=q.dtype)
    loss = self.sce_loss(q, k, queue_keys)

    # Gather teacher keys from all ranks before updating the queue
    if update_queue:
        with torch.no_grad():
            global_keys = torch.cat(all_gather(k.detach()), dim=0)
            self.queue.append(global_keys.to(dtype=torch.float32))
    return loss, q, k


def sce(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Similarity Contrastive Estimation.

    Args:
        self: Module with student/teacher backbone and projector,
            an SCELoss instance, and an embedding queue.
        batch: Two augmented views for training, or a single
            image for evaluation. Labels are optional.
        stage: Training stage, such as "fit" or "validate".

    Returns:
        Dictionary containing embeddings, optional labels,
        and SCE loss, queries, and keys during training.

    Note:
        Introduced in :cite:`denize2023similarity`. Requires the
        ``TeacherStudentCallback`` to update the EMA teacher.
        The queue is read before inserting current keys.
        Under DDP, teacher keys are gathered from all ranks
        and inserted in rank order, so all ranks maintain
        the same queue. Equal per-rank batch sizes are required.
    """
    # 1. Read the images and optional labels
    if "views" in batch:
        views = batch["views"]

        if len(views) != 2:
            raise ValueError("SCE requires exactly two augmented views.")

        view1 = views[0]["image"]
        view2 = views[1]["image"]
        label = batch.get("label", views[0].get("label"))

    elif "view1" in batch:
        view1 = batch["view1"]
        view2 = batch.get("view2")
        label = batch.get("label")

    elif "image" in batch:
        view1 = batch["image"]
        view2 = None
        label = batch.get("label")

    else:
        raise ValueError("SCE received an unsupported batch format.")

    # 2. Extract features for probes and evaluation
    with torch.no_grad():
        embedding = self.backbone.forward_teacher(view1).detach()

    out = {"embedding": embedding}

    if label is not None:
        out["label"] = label

    # 3. Evaluation never modifies the queue
    is_training = self.training and stage in ("fit", "train", None)

    if not is_training:
        return out

    if view2 is None:
        raise ValueError("SCE training requires two augmented views.")

    # 4. Loss against previously queued keys, then enqueue the current keys
    loss, q, k = _sce_step(self, view1, view2, update_queue=True)

    out["loss"] = loss
    out["queries"] = q
    out["keys"] = k
    self.log(
        f"{stage}/loss",
        loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )

    return out


def frossl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for FroSSL.

    Args:
        self: Module with ``backbone``, ``projector``, and ``frossl_loss``.
        batch: Aligned views from ``MultiViewTransform`` (a list under
            ``views`` or a dict of named views), or one ``image`` dictionary
            during evaluation.
        stage: Lightning stage (``fit``, ``validate``, or ``test``).

    Returns:
        Dictionary with backbone ``embedding`` and optional ``label``;
        training also supplies a scalar ``loss``.

    Note:
        View order is preserved in the concatenated embeddings and labels so
        evaluation callbacks receive matching rows. ``sample_idx`` is checked
        across views when the dataset provides it.
        Introduced by Skean et al. :cite:`skean2024frossl`.
    """
    if "views" in batch:
        raw_views = batch["views"]
    elif "image" in batch:
        raw_views = None
    else:
        # Module.training_step adds batch_idx beside named views.
        raw_views = {
            key: value
            for key, value in batch.items()
            if key != "batch_idx" and isinstance(value, dict)
        }

    if raw_views is None:
        if self.training:
            raise ValueError("FroSSL training requires at least two augmented views")
        out = {"embedding": self.backbone(batch["image"])}
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    views = list(raw_views.values()) if isinstance(raw_views, dict) else raw_views
    if not isinstance(views, (list, tuple)):
        raise ValueError("FroSSL views must be a list or a dict of view dictionaries")
    if len(views) < 2:
        raise ValueError("FroSSL requires at least two aligned views")
    if any(not isinstance(view, dict) or "image" not in view for view in views):
        raise ValueError("each FroSSL view must be a dictionary with an image")

    for key in ("label", "sample_idx"):
        present = [key in view for view in views]
        if any(present) and not all(present):
            raise ValueError(f"FroSSL views must all contain {key} or all omit it")
    if "sample_idx" in views[0] and any(
        not torch.equal(view["sample_idx"], views[0]["sample_idx"])
        for view in views[1:]
    ):
        raise ValueError("FroSSL views must have aligned sample_idx values")

    embeddings = [self.backbone(view["image"]) for view in views]
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["loss"] = self.frossl_loss(projections)
        self.log(
            f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True
        )
    return out


def vicreg(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for VICReg (Variance-Invariance-Covariance Regularization).

    VICReg learns representations using three criteria: variance (maintaining
    information), invariance (to augmentations), and covariance (decorrelating
    features).

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head for embedding transformation
            - vicreg_loss: VICReg loss with variance, invariance, covariance terms
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': Combined VICReg loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the VICReg paper :cite:`bardes2021vicreg`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import vicreg

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=vicreg,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 2048),
                vicreg_loss=spt.losses.VICRegLoss(),
                optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - VICReg requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"VICReg requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.vicreg_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def align_uniform(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Alignment and Uniformity self-supervised learning.

    The two-view objective minimizes the distance between positive pairs and
    spreads all normalized projected embeddings over the unit hypersphere.

    Args:
        self: Module instance with ``backbone``, ``projector``, and
            ``align_uniform_loss`` attributes.
        batch: A two-view batch from ``MultiViewTransform`` or a single-view
            dictionary for evaluation.
        stage: Training stage (``"train"``, ``"val"``, or ``"test"``).

    Returns:
        A dictionary containing the backbone ``embedding`` and, during
        training, ``loss``, ``alignment``, and ``uniformity``. Labels are
        included when present in the input.

    Note:
        Introduced by Wang and Isola :cite:`wang2020understanding`.
        In distributed training, uniformity gathers both views across ranks;
        alignment is computed only between the paired local views.
    """
    out = {}
    views = _get_views_list(batch)
    if views is None:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(f"AlignUniform requires exactly 2 views, got {len(views)}")

    embeddings = [self.backbone(view["image"]) for view in views]
    out["embedding"] = torch.cat(embeddings, dim=0)
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        loss, alignment, uniformity = self.align_uniform_loss.loss_and_terms(
            *projections
        )
        out["loss"] = loss
        out["alignment"] = alignment
        out["uniformity"] = uniformity
        self.log(
            f"{stage}/loss",
            loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/alignment",
            alignment,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/uniformity",
            uniformity,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )

    return out


def corinfomax(self: Any, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute CorInfoMax on two views, or return evaluation embeddings.

    Args:
        self: Bound Module with ``backbone``, ``projector``, and
            ``corinfomax_loss`` (a CorInfoMaxLoss instance).
        batch: Single ``image`` dictionary, two view dictionaries under
            ``views`` (sequence or mapping), or direct named view dictionaries.
        stage: Runtime stage: ``fit``, ``validate``, ``test``, or ``predict``.

    Returns:
        Dictionary with local view-major ``embedding`` and optional ``label``.
        Training also returns scalar ``loss`` and raw ``projection``.

    Note:
        Views pass through the encoder separately to preserve per-view BatchNorm
        statistics. Normalization and running state belong to the loss module.
        Evaluation bypasses both projector and loss, leaving loss history intact.
    """
    if stage not in ("fit", "validate", "test", "predict"):
        raise ValueError(f"Unsupported CorInfoMax stage: {stage!r}")
    if not isinstance(batch, dict):
        raise TypeError("CorInfoMax expects a batch dictionary")
    training = self.training and stage == "fit"
    if "views" in batch:
        views = batch["views"]
        if isinstance(views, dict):
            views = list(views.values())
    elif "image" in batch:
        if training:
            raise ValueError("CorInfoMax training requires exactly two views")
        views = [batch]
    else:
        # Module injects batch_idx alongside direct named views.
        views = [value for value in batch.values() if isinstance(value, dict)]
    if not isinstance(views, (tuple, list)) or len(views) not in (1, 2):
        raise ValueError("Expected one evaluation view or two paired views")
    if len(views) != 2 and (training or "image" not in batch):
        raise ValueError("CorInfoMax multi-view batches require exactly two views")
    for view in views:
        if not isinstance(view, dict) or not torch.is_tensor(view.get("image")):
            raise ValueError("Each CorInfoMax view must contain an image tensor")
        if view["image"].ndim < 2 or view["image"].shape[0] == 0:
            raise ValueError("CorInfoMax views must have a nonempty batch dimension")
    n = views[0]["image"].shape[0]
    if any(view["image"].shape[0] != n for view in views):
        raise ValueError("Paired views must have equal batch sizes")
    labelled = ["label" in view for view in views]
    if any(labelled) and not all(labelled):
        raise ValueError("Labels must be present in all views or none")
    out = {}
    if all(labelled):
        for view in views:
            label = view["label"]
            if not torch.is_tensor(label) or label.ndim == 0 or label.shape[0] != n:
                raise ValueError("Each label tensor must match its view's batch size")
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    embeddings = [self.backbone(view["image"]) for view in views]
    if any(
        not torch.is_tensor(embedding) or embedding.ndim != 2 or embedding.shape[0] != n
        for embedding in embeddings
    ):
        raise ValueError("CorInfoMax backbones must return [N, embed_dim] tensors")
    out["embedding"] = torch.cat(embeddings, dim=0)
    if training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["loss"] = self.corinfomax_loss(*projections)
        out["projection"] = torch.cat(projections, dim=0)
        if getattr(self, "_trainer", None) is not None:
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=n,
            )
    return out


def vibcreg(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for VIbCReg (Variance-Invariance-better-Covariance Regularization).

    VIbCReg keeps VICReg's two-view setup and invariance/variance criteria, but
    whitens the projector output with :class:`~stable_pretraining.backbone.IterNorm`
    and replaces the covariance penalty with a scale-invariant feature
    decorrelation term.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - projector: Projection head, typically ending in ``IterNorm``
            - vibcreg_loss: VIbCReg loss with invariance, variance and
              feature decorrelation terms

        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': Combined VIbCReg loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the VIbCReg paper :cite:`lee2021vibcreg`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import vibcreg

            backbone = spt.backbone.from_torchvision("resnet18", low_resolution=True)
            backbone.fc = torch.nn.Identity()
            module = spt.Module(
                forward=vibcreg,
                backbone=backbone,
                projector=torch.nn.Sequential(
                    torch.nn.Linear(512, 2048),
                    spt.backbone.IterNorm(2048, num_groups=64),
                ),
                vibcreg_loss=spt.losses.VIbCRegLoss(),
                optim={"optimizer": {"type": "LARS", "lr": 0.3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) != 2:
            raise ValueError(
                f"VIbCReg requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            # Each view is projected separately so IterNorm whitens per view,
            # as in the reference implementation.
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.vibcreg_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def lpjepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Rectified LpJEPA.

    Each view is encoded and projected separately, then rectified with ReLU.
    Training combines two-view mean squared error with rectified distribution
    matching. Evaluation returns both feature spaces for online probes.

    Args:
        self: Module instance (automatically bound) with ``backbone``,
            ``projector``, ``rdmreg``, ``inv_weight``, and ``rdmreg_weight``
            attributes. ``rdmreg`` accepts two rectified projection tensors.
        batch: Dictionary of named views, or a ``"views"`` entry containing
            a list or dictionary of views. Each view contains a batched
            ``"image"`` tensor and optionally a batched ``"label"`` tensor.
            Training requires two views of the same images in matching row
            order. Evaluation accepts one or two views, including a single
            image dictionary. View order follows list or dictionary order.
            Labels must be present for every view or omitted for all views.
        stage: Logging prefix, such as ``"fit"`` or ``"validate"``.
            Loss computation is controlled by ``self.training``.

    Returns:
        Dictionary containing ``"embedding"`` (backbone features) and
        ``"projection"`` (rectified projector features), concatenated along
        the batch dimension in view order. For two batches of size B, these
        have shapes [2B, D] and [2B, P]. A single evaluation view returns
        [B, D] and [B, P]. ``"label"`` is included when provided, concatenated
        in the same view order. Training also returns the scalar
        unweighted ``"inv_loss"`` and ``"rdmreg_loss"``, and their weighted
        sum as ``"loss"``. Evaluation omits all loss keys.

    Raises:
        ValueError: If the number of views is unsupported for the current mode.

    Note:
        ReLU is applied after both default and custom projectors. Evaluation
        runs the projector for probing but does not call the regularizer or
        advance its sampling state.
    """
    views = _get_views_list(batch)
    if views is None:
        views = [batch]
    elif isinstance(views, dict):
        views = list(views.values())

    if self.training and len(views) != 2:
        raise ValueError(
            f"LpJEPA requires exactly 2 views in training, got {len(views)}."
        )
    if not self.training and len(views) not in (1, 2):
        raise ValueError(
            f"LpJEPA requires 1 or 2 views in evaluation, got {len(views)}."
        )

    embeddings = [self.backbone(view["image"]) for view in views]
    projections = [self.projector(embedding).relu() for embedding in embeddings]
    out = {
        "embedding": torch.cat(embeddings, dim=0),
        "projection": torch.cat(projections, dim=0),
    }
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if self.training:
        z1, z2 = projections
        out["inv_loss"] = torch.nn.functional.mse_loss(z1, z2)
        out["rdmreg_loss"] = self.rdmreg(z1, z2)
        out["loss"] = (
            self.inv_weight * out["inv_loss"] + self.rdmreg_weight * out["rdmreg_loss"]
        )
        self.log_dict(
            {f"{stage}/{key}": out[key] for key in ("loss", "inv_loss", "rdmreg_loss")},
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=views[0]["image"].shape[0],
        )

    return out


def barlow_twins(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Barlow Twins.

    Barlow Twins learns representations by making the cross-correlation matrix
    between embeddings of augmented views as close to the identity matrix as
    possible, reducing redundancy while maintaining invariance.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head (typically with BN and high dimension)
            - barlow_loss: Barlow Twins loss function
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': Barlow Twins loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the Barlow Twins paper :cite:`zbontar2021barlow`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import barlow_twins

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=barlow_twins,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 8192),
                barlow_loss=spt.losses.BarlowTwinsLoss(lambda_coeff=5e-3),
                optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - Barlow Twins requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"Barlow Twins requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.barlow_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def ressl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for ReSSL (Relational Self-Supervised Learning).

    ReSSL learns representations by matching student and momentum-teacher
    similarity distributions over a memory queue. The teacher processes a
    weakly augmented view, while the student processes a strongly augmented
    view of the same images.

    During training, teacher projections are gathered across distributed
    processes and appended to the queue after computing the loss.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Teacher-student wrapper for feature extraction.
            - projector: Teacher-student wrapper for projection.
            - ressl_loss: ReSSL relational distribution matching loss.
            - queue: Memory queue containing teacher projections.
        batch: Input batch containing either two augmented views or a single
            image. Multi-view batches must provide exactly two views:
            - views[0]: Weak augmentation for the teacher.
            - views[1]: Strong augmentation for the student.
            Each view contains an "image" tensor of shape [N, C, H, W]
            and may contain a "label" tensor of shape [N].
        stage: Training stage ("train", "val", or "test").

    Returns:
        Dictionary containing:
            - "embedding": Detached student backbone features.
            - "loss": ReSSL loss during multi-view training only.
            - "label": Labels if present in the input batch.

    Raises:
        ValueError: If a multi-view batch does not contain exactly two views.

    Notes:
        Teacher features are computed without gradients. The local teacher
        batch is shuffled before encoding to randomize SplitBatchNorm groups.
        The memory queue is updated only during training.

        Single-view evaluation returns student embeddings without computing
        the ReSSL loss. Multi-view evaluation returns student embeddings for
        the strongly augmented view, also without computing the loss.

        Teacher parameters are updated via EMA of student parameters by the
        TeacherStudentCallback, independently of this function.
    """
    out = {}
    views = _get_views_list(batch)

    if views is None:
        # Single-view evaluation returns student features without SSL loss.
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            features = self.backbone.forward_student(batch["image"])

        out["embedding"] = features.detach()
        return out

    if len(views) != 2:
        raise ValueError(f"ReSSL requires two views, got {len(views)}")

    weak_view = views[0]["image"]
    strong_view = views[1]["image"]

    if "label" in views[0]:
        out["label"] = views[0]["label"]

    if not self.training:
        with torch.no_grad():
            student_features = self.backbone.forward_student(strong_view)
        out["embedding"] = student_features.detach()
        return out

    student_features = self.backbone.forward_student(strong_view)
    out["embedding"] = student_features.detach()

    # Shuffle the local teacher batch to randomize SplitBatchNorm groups.
    with torch.no_grad():
        shuffle = torch.randperm(weak_view.shape[0], device=weak_view.device)
        unshuffle = torch.argsort(shuffle)
        teacher_features = self.backbone.forward_teacher(weak_view[shuffle])
        teacher_projection = self.projector.forward_teacher(teacher_features)
        teacher_projection = torch.nn.functional.normalize(teacher_projection, dim=-1)[
            unshuffle
        ]

    student_projection = self.projector.forward_student(student_features)
    student_projection = torch.nn.functional.normalize(student_projection, dim=-1)

    # Clone the queue to protect autograd from the subsequent in-place update.
    queue_snapshot = self.queue.get().detach().clone()
    out["loss"] = self.ressl_loss(
        student_projection,
        teacher_projection,
        queue_snapshot,
    )

    with torch.no_grad():
        keys = torch.cat(all_gather(teacher_projection.detach()), dim=0)
        self.queue.append(keys)

    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    return out


def cplearn(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for CPLearn (Collapse-Proof Non-Contrastive SSL).

    CPLearn projects embeddings onto a frozen dictionary of random bipolar
    codes and minimizes the cross-entropy between the code assignments of two
    views plus a term matching the batch-averaged assignment to a uniform
    prior. This avoids collapse without stop-gradient, momentum encoder or
    predictor.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Code projector returning logits (``CPLearnProjector``)
            - cplearn_loss: CPLearn loss (``CPLearnLoss``)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': CPLearn loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

        During training the invariance and prior terms are also logged as
        ``{stage}/cplearn_invariance`` and ``{stage}/cplearn_prior``.

    Note:
        Introduced in the CPLearn paper :cite:`sansone2025collapse`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import cplearn
            from stable_pretraining.methods.cplearn import CPLearnProjector

            backbone = spt.backbone.from_torchvision("resnet18", low_resolution=True)
            backbone.fc = torch.nn.Identity()
            module = spt.Module(
                forward=cplearn,
                backbone=backbone,
                projector=CPLearnProjector(
                    512, projector_dim=2048, dictionary_size=16384
                ),
                cplearn_loss=spt.losses.CPLearnLoss(beta=1.0),
                optim={"optimizer": {"type": "Adam", "lr": 1e-3, "weight_decay": 1e-4}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - CPLearn requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"CPLearn requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            logits = [self.projector(emb) for emb in embeddings]
            terms = self.cplearn_loss.terms(logits[0], logits[1])
            out["loss"] = terms["loss"]
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
            # The paper tunes beta so that both terms decrease.
            self.log_dict(
                {
                    f"{stage}/cplearn_invariance": terms["invariance"].detach(),
                    f"{stage}/cplearn_prior": terms["prior"].detach(),
                },
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def swav(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SwAV (Swapping Assignments between Views).

    SwAV learns representations by predicting the cluster assignment (code) of one
    view from the representation of another view. For small-batch training, this function
    manages a feature queue to stabilize the training process.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import swav

            backbone = spt.backbone.from_torchvision("resnet50")
            prototypes = torch.nn.Linear(128, 3000, bias=False)
            module = spt.Module(
                forward=swav,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                prototypes=prototypes,
                swav_loss=spt.losses.SwAVLoss(),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}
    views = _get_views_list(batch)

    if views is not None:
        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            proj1, proj2 = projections[0], projections[1]

            queue_feats = None
            use_queue_logic = hasattr(self, "use_queue") and self.use_queue

            if use_queue_logic:
                if not hasattr(self, "_swav_queue_callback"):
                    self._swav_queue_callback = find_or_create_queue_callback(
                        self.trainer,
                        key="swav_queue",
                        queue_length=self.queue_length,
                        dim=self.projection_dim,
                    )
                queue = OnlineQueue._shared_queues.get(self._swav_queue_callback.key)

                if (
                    queue is not None
                    and len(queue.get()) > 0
                    and self.trainer.current_epoch >= self.start_queue_at_epoch
                ):
                    queue_feats = queue.get().clone().detach().to(proj1.device)

                out["swav_queue"] = torch.cat(projections).detach()

            out["loss"] = self.swav_loss(proj1, proj2, self.prototypes, queue_feats)
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

    else:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def twist(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for TWIST (Twin Class Distribution Estimation).

    TWIST classifies two augmented views of an image into ``C`` latent classes
    with a shared network and trains it end-to-end so that the two class
    distributions agree (consistency), each one is confident (sharpness), and
    the classes are used evenly across the batch (diversity). No stop-gradient,
    momentum encoder, or negative pairs are needed.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Classification head ending with ``BatchNorm1d(C, affine=False)``
            - twist_loss: TWIST loss function (``spt.losses.TWISTLoss``)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': TWIST loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the TWIST paper :cite:`wang2021self`. As in the official
        implementation, both views go through the backbone and the projector
        in a single concatenated pass, so every batch-normalisation layer
        (including the final one before the softmax) sees the two views
        jointly. The three unweighted loss terms are logged as
        ``{stage}/twist_consistency``, ``{stage}/twist_sharpness`` and
        ``{stage}/twist_diversity``.

        Under DDP the diversity term of the loss uses the global batch, but
        plain ``BatchNorm1d`` layers in ``projector``, including the one
        before the softmax, use the statistics of their own process (per
        GPU). Create the Trainer with ``sync_batchnorm=True`` to make those
        statistics global.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import twist

            backbone = spt.backbone.from_torchvision("resnet50")
            projector = torch.nn.Sequential(
                torch.nn.Linear(2048, 4096, bias=False),
                torch.nn.BatchNorm1d(4096),
                torch.nn.ReLU(inplace=True),
                torch.nn.Linear(4096, 4096, bias=False),
                torch.nn.BatchNorm1d(4096),
                torch.nn.ReLU(inplace=True),
                torch.nn.Linear(4096, 4096, bias=False),
                torch.nn.BatchNorm1d(4096, affine=False),
            )
            module = spt.Module(
                forward=twist,
                backbone=backbone,
                projector=projector,
                twist_loss=spt.losses.TWISTLoss(),
                optim={"optimizer": {"type": "LARS", "lr": 0.5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - TWIST requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"TWIST requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = torch.cat([view["image"] for view in views], dim=0)
        out["embedding"] = self.backbone(images)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            logits_1, logits_2 = self.projector(out["embedding"]).chunk(2, dim=0)
            terms = self.twist_loss.terms(logits_1, logits_2)
            out["loss"] = terms["loss"]
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
            for name in ("consistency", "sharpness", "diversity"):
                self.log(
                    f"{stage}/twist_{name}",
                    terms[name],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def _find_nearest_neighbors(query, support_set):
    """Find the nearest neighbor for each query embedding in the support set."""
    query_norm = torch.nn.functional.normalize(query, dim=1)
    support_norm = torch.nn.functional.normalize(support_set, dim=1)
    similarity = torch.mm(query_norm, support_norm.t())
    _, indices = similarity.max(dim=1)
    return support_set[indices]


def nnclr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for NNCLR (Nearest-Neighbor Contrastive Learning).

    NNCLR learns representations by using the nearest neighbor of an augmented
    view from a support set of past embeddings as a positive pair. This encourages
    the model to learn representations that are similar for semantically similar
    instances, not just for different augmentations of the same instance.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head for embedding transformation
            - predictor: Prediction head used for the online view
            - nnclr_loss: NTXent contrastive loss function
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': NTXent contrastive loss (during training only)
            - 'nnclr_support_set': Projections to be added to the support set queue
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the NNCLR paper :cite:`dwibedi2021little`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import nnclr

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=nnclr,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 256),
                predictor=torch.nn.Linear(256, 256),
                nnclr_loss=spt.losses.NTXEntLoss(temperature=0.5),
                support_set_size=16384,
                projection_dim=256,
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - NNCLR requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"NNCLR requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = [self.backbone(view["image"]) for view in views]
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            if not hasattr(self, "_nnclr_queue_callback"):
                self._nnclr_queue_callback = find_or_create_queue_callback(
                    self.trainer,
                    key="nnclr_support_set",
                    queue_length=self.hparams.support_set_size,
                    dim=self.hparams.projection_dim,
                )
            queue_callback = self._nnclr_queue_callback

            projections = [self.projector(emb) for emb in embeddings]
            proj_q, proj_k = projections[0], projections[1]

            support_set = OnlineQueue._shared_queues.get(queue_callback.key).get()

            if support_set is not None and len(support_set) > 0:
                pred_q = self.predictor(proj_q)
                pred_k = self.predictor(proj_k)

                nn_k = _find_nearest_neighbors(proj_k, support_set).detach()
                nn_q = _find_nearest_neighbors(proj_q, support_set).detach()

                loss_a = self.nnclr_loss(pred_q, nn_k)
                loss_b = self.nnclr_loss(pred_k, nn_q)
                out["loss"] = (loss_a + loss_b) / 2.0
            else:
                # Fallback to SimCLR style loss if queue is empty
                out["loss"] = self.nnclr_loss(proj_q, proj_k)

            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

            # The key here must match the `key` argument of the `OnlineQueue` callback
            out["nnclr_support_set"] = torch.cat(projections)

    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def all4one(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute All4One representations and its three self-supervised objectives.

    Args:
        self: Module with parameter-only, step-scheduled ``TeacherStudentWrapper``
            attributes ``backbone`` and ``projector``; ``predictor`` and
            ``centroid_predictor`` MLPs; ``attention`` (All4OneAttention);
            ``queue`` (All4OneQueue); and ``all4one_loss`` (All4OneLoss).
        batch: Single-view ``{'image': tensor}`` for evaluation, or two view
            dictionaries supplied as ``{'views': list_or_dict}`` or a direct
            dictionary of named views. Each view may contain ``label``.
        stage: ``"fit"`` (Module's training stage) or ``"train"`` for training;
            other stages return student backbone embeddings only.

    Returns:
        Dict with detached ``embedding`` and optional aligned ``label`` tensors.
        Training also returns scalar loss terms and view-concatenated
        ``projection``, ``momentum_projection``, ``prediction``,
        ``centroid_prediction``, ``neighbours``, ``nn_index``, ``centroid``,
        and ``shifted_centroid`` tensors. The first batch-size rows belong
        to the first view.

    Note:
        Training requires two equally sized batches with at least two samples
        for the projection heads' BatchNorm layers. Both views retrieve from
        the same queue snapshot; only first-view momentum projections are
        enqueued, after loss computation. Evaluation does not update the queue.
        EMA updates require TeacherStudentCallback, automatically added by
        Manager. Both centroid branches retain gradients through attention.
    """
    views = _get_views_list(batch)
    if isinstance(views, dict):
        views = list(views.values())
    training = self.training and stage in ("fit", "train")
    if training and (views is None or len(views) != 2):
        raise ValueError("All4One training requires exactly two views")
    if views is None:
        views = [batch]
    if not views or any(
        not isinstance(view, dict) or "image" not in view for view in views
    ):
        raise ValueError("All4One expects view dictionaries containing 'image'")
    labels = (
        {"label": torch.cat([view["label"] for view in views])}
        if all("label" in view for view in views)
        else {}
    )
    if not training:
        embeddings = [self.backbone.forward_student(view["image"]) for view in views]
        return {"embedding": torch.cat(embeddings).detach(), **labels}

    out = _all4one_train_step(self, views[0]["image"], views[1]["image"])
    out.update(labels)
    for name in ("loss", "neighbour_loss", "centroid_loss", "feature_loss"):
        self.log(
            f"{stage}/{name}",
            out[name],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=views[0]["image"].shape[0],
        )
    return out


def _all4one_train_step(
    self, image1: torch.Tensor, image2: torch.Tensor, enqueue: bool = True
) -> dict[str, torch.Tensor]:
    """Run the All4One training computation on two views (no logging).

    Shared by :func:`all4one` and :meth:`~stable_pretraining.methods.All4One.forward`.

    Args:
        self: Module holding the All4One components (see :func:`all4one`).
        image1: First view batch.
        image2: Second view batch, same batch size as ``image1``.
        enqueue: Whether to push first-view momentum projections into the
            queue after the loss is computed.

    Returns:
        Dict with the detached student ``embedding``, the loss terms, and the
        view-concatenated representation tensors listed in :func:`all4one`.
    """
    if image1.shape[0] < 2 or image1.shape[0] != image2.shape[0]:
        raise ValueError(
            "All4One training requires equal view batch sizes of at least two"
        )
    images = (image1, image2)
    embeddings = [self.backbone.forward_student(image) for image in images]
    out = {"embedding": torch.cat(embeddings).detach()}
    projections = tuple(self.projector.forward_student(value) for value in embeddings)
    predictions = tuple(self.predictor(value) for value in projections)
    centroid_predictions = tuple(
        self.centroid_predictor(value) for value in projections
    )
    with torch.no_grad():
        momentum = tuple(
            self.projector.forward_teacher(self.backbone.forward_teacher(image))
            for image in images
        )
    retrieved = [self.queue(value) for value in momentum]
    neighbours = tuple(result["neighbours"] for result in retrieved)
    centroids = tuple(self.attention(value) for value in neighbours)
    shifted = tuple(
        self.attention(value, prediction)
        for value, prediction in zip(neighbours, centroid_predictions)
    )
    out.update(
        self.all4one_loss(
            projections=projections,
            momentum_projections=momentum,
            neighbours=tuple(value[:, 0] for value in neighbours),
            predictions=predictions,
            centroids=centroids,
            shifted_centroids=shifted,
        )
    )
    out.update(
        {
            "projection": torch.cat(projections),
            "momentum_projection": torch.cat(momentum),
            "prediction": torch.cat(predictions),
            "centroid_prediction": torch.cat(centroid_predictions),
            "neighbours": torch.cat(neighbours),
            "nn_index": torch.cat([result["indices"] for result in retrieved]),
            "centroid": torch.cat(centroids),
            "shifted_centroid": torch.cat(shifted),
        }
    )
    if enqueue:
        self.queue.enqueue(momentum[0])
    return out


def _msf_enqueue(queue, target: torch.Tensor) -> torch.Tensor:
    """Enqueue the MSF targets of all ranks and return the memory bank.

    Under DDP the targets are gathered across ranks first, so every rank
    appends the same global batch and holds the same bank (DDP also
    broadcasts rank 0's buffers at each forward, which would otherwise
    overwrite the other ranks' entries).
    """
    from .utils.distributed import all_gather

    return queue.append(torch.cat(all_gather(target.contiguous()), dim=0))


def msf(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MSF (Mean Shift for Self-Supervised Learning).

    MSF extends BYOL: instead of matching only the teacher projection of the
    other view, the student prediction is pulled toward the ``topk`` nearest
    neighbours of that target in a memory bank of past teacher projections.

    Args:
        self: Module instance with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - predictor: Online network predictor
            - queue: UnsortedQueue memory bank of teacher projections
            - msf_loss: MSFLoss with the number of nearest neighbours ``topk``
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone (EMA target)
            - 'loss': MSF loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the MSF paper :cite:`koohpayegani2021mean`.
        The loss is asymmetric as in the paper: ``views[0]`` is the query and
        ``views[1]`` is the target. Only the target's teacher projection is
        added to the memory bank before the neighbour search, so the query
        view's own teacher embedding is never in the bank.
        Under DDP the target projections of all ranks are gathered before
        they are enqueued, so every rank holds the same global memory bank.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.callbacks.queues import UnsortedQueue
            from stable_pretraining.forward import msf

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.from_torchvision("resnet50")
            )
            projector = spt.TeacherStudentWrapper(torch.nn.Linear(2048, 256))
            module = spt.Module(
                forward=msf,
                backbone=backbone,
                projector=projector,
                predictor=torch.nn.Linear(256, 256),
                queue=UnsortedQueue(max_length=16384, shape=(256,)),
                msf_loss=spt.losses.MSFLoss(topk=5),
                optim={"optimizer": {"type": "LARS", "lr": 0.5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) != 2:
            raise ValueError(
                f"MSF requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = [view["image"] for view in views]

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        with torch.no_grad():
            target_features = [self.backbone.forward_teacher(img) for img in images]
        out["embedding"] = torch.cat(target_features, dim=0).detach()

        if not self.training:
            return out

        with torch.no_grad():
            target_proj = torch.nn.functional.normalize(
                self.projector.forward_teacher(target_features[1]), dim=-1
            ).float()
            # Enqueue only the target view (of all ranks) before the search
            bank = _msf_enqueue(self.queue, target_proj)

        online_feature = self.backbone.forward_student(images[0])
        online_pred = self.predictor(self.projector.forward_student(online_feature))

        # Asymmetric loss: the query view predicts the target view
        out["loss"] = self.msf_loss(online_pred, target_proj, bank)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    else:
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            out["embedding"] = self.backbone.forward_teacher(batch["image"]).detach()

    return out


def dino(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DINO (self-DIstillation with NO labels).

    DINO learns representations through self-distillation where a student network
    is trained to match the output of a teacher network (EMA of student) on
    different augmented views. Global views are processed by both networks while
    local views are only processed by the student.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - dino_loss: DINOv1Loss instance (required, pass spt.losses.DINOv1Loss())
            - warmup_temperature_teacher (float): Starting teacher temperature
            - temperature_teacher (float): Final teacher temperature
            - warmup_epochs_temperature_teacher (int): Epochs to warm up temperature
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view).
            For multi-crop: First 2 views should be global crops, rest are local crops
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone
            - 'loss': DINO distillation loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the DINO paper :cite:`caron2021emerging`.
        Requires TeacherStudentWrapper for both backbone and projector,
        and assumes first 2 views in batch are global views.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import dino

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.vit_hf("google/vit-base-patch16-224")
            )
            projector = spt.TeacherStudentWrapper(spt.backbone.MLP(768, [2048], 65536))
            module = spt.Module(
                forward=dino,
                backbone=backbone,
                projector=projector,
                dino_loss=spt.losses.DINOv1Loss(out_dim=65536),
                warmup_temperature_teacher=0.04,
                temperature_teacher=0.07,
                warmup_epochs_temperature_teacher=30,
                optim={"optimizer": {"type": "Adam", "lr": 5e-4}},
            )
    """
    out = {}

    # Use prefix-based view separation for DINO's global/local distinction
    global_views, local_views, all_views = _get_views_by_prefix(
        batch, global_prefix="global", local_prefix="local"
    )

    if all_views is not None:
        # Multi-view training
        n_global = len(global_views)
        n_local = len(local_views)
    else:
        # Single view validation
        images = batch["image"]
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Multi-view processing
    batch_size = all_views[0]["image"].shape[0]

    # Concatenate labels for callbacks - only from global views for probes
    if "label" in all_views[0]:
        # For training, only use labels from global views since we only return global embeddings
        if self.training:
            out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
        else:
            # For validation, use all labels since we return all embeddings
            out["label"] = torch.cat([view["label"] for view in all_views], dim=0)

    if not self.training:
        # During validation, just process all views through teacher
        all_images = torch.cat([view["image"] for view in all_views], dim=0)
        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(all_images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Training: separate processing for global and local views
    global_images = torch.cat([view["image"] for view in global_views], dim=0)

    # Teacher processes only global views
    with torch.no_grad():
        teacher_features = self.backbone.forward_teacher(global_images)
        # Extract CLS token from HF output
        if hasattr(teacher_features, "last_hidden_state"):
            teacher_cls_features = teacher_features.last_hidden_state[:, 0, :]
        else:
            teacher_cls_features = (
                teacher_features[:, 0, :]
                if teacher_features.ndim == 3
                else teacher_features
            )
        teacher_logits = self.projector.forward_teacher(teacher_cls_features)
        teacher_logits = teacher_logits.view(n_global, batch_size, -1)

    # Student processes all views
    student_logits_list = []

    # Process global views through student
    student_features = self.backbone.forward_student(global_images)
    # Extract CLS token from HF output
    if hasattr(student_features, "last_hidden_state"):
        student_cls_features = student_features.last_hidden_state[:, 0, :]
    else:
        student_cls_features = (
            student_features[:, 0, :]
            if student_features.ndim == 3
            else student_features
        )
    student_global_logits = self.projector.forward_student(student_cls_features)
    student_global_logits = student_global_logits.view(n_global, batch_size, -1)
    student_logits_list.append(student_global_logits)

    # Process local views through student (if any)
    if n_local > 0:
        local_images = torch.cat([view["image"] for view in local_views], dim=0)
        student_features = self.backbone.forward_student(
            local_images, interpolate_pos_encoding=True
        )
        # Extract CLS token from HF output
        if hasattr(student_features, "last_hidden_state"):
            student_local_cls_features = student_features.last_hidden_state[:, 0, :]
        else:
            student_local_cls_features = (
                student_features[:, 0, :]
                if student_features.ndim == 3
                else student_features
            )
        student_local_logits = self.projector.forward_student(
            student_local_cls_features
        )
        student_local_logits = student_local_logits.view(n_local, batch_size, -1)
        student_logits_list.append(student_local_logits)

    # Concatenate student logits along the view dimension
    student_logits = torch.cat(student_logits_list, dim=0)

    if not hasattr(self, "dino_loss"):
        raise ValueError(
            "dino requires 'dino_loss' to be provided (e.g., spt.losses.DINOv1Loss()). "
            "Pass it when constructing the Module: Module(..., dino_loss=spt.losses.DINOv1Loss(), ...)"
        )

    if not hasattr(self, "projector"):
        raise ValueError(
            "dino requires 'projector' to be provided. "
            "This should be a TeacherStudentWrapper containing the projector (MLP + normalize + prototypes). "
            "Pass it when constructing the Module: Module(..., projector=wrapped_projector, ...)"
        )

    # Temperature scheduling for teacher
    if (
        hasattr(self, "warmup_epochs_temperature_teacher")
        and hasattr(self, "warmup_temperature_teacher")
        and hasattr(self, "temperature_teacher")
    ):
        if self.current_epoch < self.warmup_epochs_temperature_teacher:
            # Linear warmup from warmup_temperature_teacher to temperature_teacher
            progress = self.current_epoch / self.warmup_epochs_temperature_teacher
            temperature_teacher = self.warmup_temperature_teacher + progress * (
                self.temperature_teacher - self.warmup_temperature_teacher
            )
        else:
            temperature_teacher = self.temperature_teacher
    else:
        # Default temperature if attributes not set
        temperature_teacher = getattr(self, "temperature_teacher", 0.07)

    # Process teacher logits with classical centering (DINOv1 approach)
    teacher_probs = self.dino_loss.softmax_center_teacher(
        teacher_logits, teacher_temp=temperature_teacher
    )

    # Compute DINO loss
    loss = self.dino_loss(student_logits, teacher_probs)

    # Queue async center update (will be applied next iteration)
    self.dino_loss.update_center(teacher_logits)

    out["embedding"] = teacher_cls_features.detach()
    out["loss"] = loss
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )

    return out


def dinov2(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DINOv2 with iBOT.

    DINOv2 combines two self-supervised losses:
    - DINO: CLS token distillation between global views
    - iBOT: Masked patch prediction

    Both losses use Sinkhorn-Knopp normalization for optimal transport.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction (ViT)
            - projector: TeacherStudentWrapper for CLS token projection head
            - patch_projector: TeacherStudentWrapper for patch projection head
            - dinov2_loss: DINOv2Loss instance combining DINO + iBOT
            - warmup_temperature_teacher (float): Starting teacher temperature
            - temperature_teacher (float): Final teacher temperature
            - warmup_epochs_temperature_teacher (int): Epochs to warm up temperature
            - mask_ratio (float): Ratio of patches to mask for iBOT (default: 0.3)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view).
            For multi-crop: First 2 views should be global crops, rest are local crops
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone
            - 'loss': Combined DINOv2 loss (DINO + iBOT)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the DINOv2 paper.
        Requires TeacherStudentWrapper for backbone, projector, and patch_projector.
        Assumes first 2 views in batch are global views.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import dinov2

            vit = spt.backbone.vit_hf(
                "google/vit-base-patch16-224", use_mask_token=True
            )
            backbone = spt.TeacherStudentWrapper(vit)
            projector = spt.TeacherStudentWrapper(spt.backbone.MLP(768, [2048], 65536))
            patch_projector = spt.TeacherStudentWrapper(
                spt.backbone.MLP(768, [2048], 65536)
            )
            module = spt.Module(
                forward=dinov2,
                backbone=backbone,
                projector=projector,
                patch_projector=patch_projector,
                dinov2_loss=spt.losses.DINOv2Loss(out_dim=65536),
                warmup_temperature_teacher=0.04,
                temperature_teacher=0.07,
                warmup_epochs_temperature_teacher=30,
                mask_ratio=0.3,
                optim={"optimizer": {"type": "Adam", "lr": 5e-4}},
            )
    """
    out = {}

    # Use prefix-based view separation for DINOv2's global/local distinction
    global_views, local_views, all_views = _get_views_by_prefix(
        batch, global_prefix="global", local_prefix="local"
    )

    if all_views is not None:
        # Multi-view training
        n_global = len(global_views)
        n_local = len(local_views)
    else:
        # Single view validation
        images = batch["image"]
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Multi-view processing
    batch_size = all_views[0]["image"].shape[0]

    # Concatenate labels for callbacks - only from global views for probes
    if "label" in all_views[0]:
        if self.training:
            out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
        else:
            out["label"] = torch.cat([view["label"] for view in all_views], dim=0)

    if not self.training:
        # During validation, just process all views through teacher
        all_images = torch.cat([view["image"] for view in all_views], dim=0)
        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(all_images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Training: separate processing for global and local views
    global_images = torch.cat([view["image"] for view in global_views], dim=0)

    # Temperature scheduling for teacher
    if (
        hasattr(self, "warmup_epochs_temperature_teacher")
        and hasattr(self, "warmup_temperature_teacher")
        and hasattr(self, "temperature_teacher")
    ):
        if self.current_epoch < self.warmup_epochs_temperature_teacher:
            progress = self.current_epoch / self.warmup_epochs_temperature_teacher
            temperature_teacher = self.warmup_temperature_teacher + progress * (
                self.temperature_teacher - self.warmup_temperature_teacher
            )
        else:
            temperature_teacher = self.temperature_teacher
    else:
        temperature_teacher = getattr(self, "temperature_teacher", 0.04)

    # Get underlying backbones (handle TeacherStudentWrapper)
    teacher_backbone = getattr(self.backbone, "teacher", self.backbone)
    student_backbone = getattr(self.backbone, "student", self.backbone)

    # ===== Extract tokens ONCE from teacher (used for both CLS and patches) =====

    with torch.no_grad():
        # Extract teacher tokens for global views
        # Support both HuggingFace ViT (returns dict with last_hidden_state) and timm ViT
        teacher_output = teacher_backbone(global_images)

        if hasattr(teacher_output, "last_hidden_state"):
            # HuggingFace ViT: output.last_hidden_state is [B, num_patches+1, hidden_size]
            teacher_cls_features = teacher_output.last_hidden_state[
                :, 0, :
            ]  # CLS token
            teacher_patches_all = teacher_output.last_hidden_state[
                :, 1:, :
            ]  # Patch tokens
        else:
            # Fallback to timm or custom ViT (assumes returns tensor [B, num_patches+1, hidden_size])
            teacher_cls_features = teacher_output[:, 0, :]
            teacher_patches_all = teacher_output[:, 1:, :]

        # Reshape CLS features for multi-view: [n_global * batch_size, dim] -> [n_global, batch_size, dim]
        teacher_cls_features = teacher_cls_features.view(n_global, batch_size, -1)

        # CLS token projection
        teacher_cls_logits = self.projector.forward_teacher(
            teacher_cls_features.view(n_global * batch_size, -1)
        )
        teacher_cls_logits = teacher_cls_logits.view(n_global, batch_size, -1)

        # Apply Sinkhorn-Knopp to CLS tokens
        flat_cls_logits = teacher_cls_logits.view(-1, teacher_cls_logits.shape[-1])
        teacher_cls_probs = self.dinov2_loss.dino_loss.sinkhorn_knopp_teacher(
            flat_cls_logits,
            teacher_temp=temperature_teacher,
            num_samples=n_global * batch_size,
        )
        teacher_cls_probs = teacher_cls_probs.view(n_global, batch_size, -1)

    # Student processes all views for CLS tokens
    student_logits_list = []

    # Process global views through student
    student_output = self.backbone.forward_student(global_images)
    if hasattr(student_output, "last_hidden_state"):
        student_cls_features = student_output.last_hidden_state[:, 0, :]
    else:
        student_cls_features = (
            student_output[:, 0, :] if student_output.ndim == 3 else student_output
        )

    student_global_cls_logits = self.projector.forward_student(student_cls_features)
    student_global_cls_logits = student_global_cls_logits.view(n_global, batch_size, -1)
    student_logits_list.append(student_global_cls_logits)

    # Process local views through student (if any)
    if n_local > 0:
        local_images = torch.cat([view["image"] for view in local_views], dim=0)
        # For HF ViT: need to pass interpolate_pos_encoding=True for different sized images
        student_local_output = self.backbone.forward_student(
            local_images, interpolate_pos_encoding=True
        )
        if hasattr(student_local_output, "last_hidden_state"):
            student_local_cls_features = student_local_output.last_hidden_state[:, 0, :]
        else:
            student_local_cls_features = (
                student_local_output[:, 0, :]
                if student_local_output.ndim == 3
                else student_local_output
            )

        student_local_cls_logits = self.projector.forward_student(
            student_local_cls_features
        )
        student_local_cls_logits = student_local_cls_logits.view(
            n_local, batch_size, -1
        )
        student_logits_list.append(student_local_cls_logits)

    # Concatenate student CLS logits along the view dimension
    student_cls_logits = torch.cat(student_logits_list, dim=0)

    # ===== Patch Processing (iBOT) =====

    if hasattr(self, "patch_projector"):
        mask_ratio = getattr(self, "mask_ratio", 0.3)

        try:
            # Process first global view only for iBOT
            first_view = global_images[:batch_size]

            with torch.no_grad():
                # Extract teacher patches from first view (already computed above)
                teacher_patches = teacher_patches_all[
                    :batch_size
                ]  # [batch_size, n_patches, dim]

                # Create random mask: True = masked, False = visible (vectorized exact-k per sample)
                B, N, C = teacher_patches.shape
                n_masked = int(N * mask_ratio)

                bool_masked_pos = torch.zeros(
                    B, N, dtype=torch.bool, device=teacher_patches.device
                )
                # Efficient: topk on random values (O(N) vs argsort O(N log N))
                _, mask_indices = torch.topk(
                    torch.rand(B, N, device=teacher_patches.device), n_masked, dim=1
                )
                bool_masked_pos.scatter_(1, mask_indices, True)

                # Extract patches that WERE masked (these are visible to teacher, masked for student)
                teacher_masked_patches = teacher_patches[
                    bool_masked_pos
                ]  # [B*n_masked, C]
                teacher_patch_logits = self.patch_projector.forward_teacher(
                    teacher_masked_patches
                )

                # Apply Sinkhorn-Knopp to masked patches
                n_masked_total = teacher_masked_patches.shape[0]
                teacher_patch_probs = self.dinov2_loss.ibot_loss.sinkhorn_knopp_teacher(
                    teacher_patch_logits,
                    teacher_temp=temperature_teacher,
                    num_samples=n_masked_total,
                )

            # Student sees MASKED input (mask tokens injected at masked positions)
            # HuggingFace ViT handles masking natively via bool_masked_pos parameter
            student_output_masked = student_backbone(
                first_view, bool_masked_pos=bool_masked_pos
            )

            if hasattr(student_output_masked, "last_hidden_state"):
                student_patches = student_output_masked.last_hidden_state[
                    :, 1:, :
                ]  # Skip CLS
            else:
                # If not HF ViT, assume it's a raw tensor
                student_patches = (
                    student_output_masked[:, 1:, :]
                    if student_output_masked.ndim == 3
                    else student_output_masked
                )

            # Extract the MASK TOKEN OUTPUTS from student (at masked positions)
            student_masked_patches = student_patches[bool_masked_pos]  # [B*n_masked, C]
            student_patch_logits = self.patch_projector.forward_student(
                student_masked_patches
            )

            if not hasattr(self, "dinov2_loss"):
                raise ValueError(
                    "dinov2 requires 'dinov2_loss' to be provided (e.g., spt.losses.DINOv2Loss()). "
                    "Pass it when constructing the Module: Module(..., dinov2_loss=spt.losses.DINOv2Loss(), ...)"
                )

            loss = self.dinov2_loss(
                student_cls_logits=student_cls_logits,
                teacher_cls_probs=teacher_cls_probs,
                student_patch_logits=student_patch_logits,
                teacher_patch_probs=teacher_patch_probs,
            )

        except (RuntimeError, TypeError) as e:
            # Backbone doesn't support HF ViT masking - provide clear error message
            raise RuntimeError(
                f"DINOv2 with iBOT (patch_projector) requires a HuggingFace ViT backbone that supports "
                f"the 'bool_masked_pos' parameter for masking. "
                f"\n\nPlease use: backbone = spt.backbone.vit_hf('tiny', use_mask_token=True)"
                f"\n\nOriginal error: {e}"
            ) from e
    else:
        # No patch_projector provided - raise error instead of falling back to DINO-only
        raise ValueError(
            "dinov2 requires 'patch_projector' for iBOT loss. "
            "Either provide a patch_projector: Module(..., patch_projector=...) "
            "or use dino instead if you only want the DINO (CLS token) loss without iBOT."
        )

    # Return flattened CLS features for callbacks (probes expect [n_global * batch_size, dim])
    out["embedding"] = teacher_cls_features.view(n_global * batch_size, -1).detach()
    out["loss"] = loss
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )

    return out


ROTNET_ROTATIONS = (0, 90, 180, 270)


def _rotate_batch(
    images: torch.Tensor, rotations: tuple[int, ...] = ROTNET_ROTATIONS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack every rotation of a batch along the batch dimension.

    Args:
        images: Square images ``[B, C, H, W]``.
        rotations: Counter-clockwise angles in degrees, each a multiple of 90.

    Returns:
        ``(rotated, labels)``: ``rotated`` is ``[R*B, C, H, W]`` where block
        ``r`` holds ``images`` rotated by ``rotations[r]``, and ``labels`` is
        ``[R*B]`` with value ``r`` for that block.
    """
    if images.shape[-1] != images.shape[-2]:
        raise ValueError(
            f"RotNet needs square images, got {tuple(images.shape[-2:])}: a 90 "
            "degree rotation would change the input shape."
        )
    bad = [r for r in rotations if r % 90 != 0]
    if bad:
        raise ValueError(f"rotations must be multiples of 90 degrees, got {bad}")
    rotated = torch.cat(
        [torch.rot90(images, k=(r // 90) % 4, dims=(2, 3)) for r in rotations]
    )
    labels = torch.arange(len(rotations), device=images.device)
    return rotated, labels.repeat_interleave(images.shape[0])


def _rotnet_step(
    backbone: torch.nn.Module,
    rotation_head: torch.nn.Module,
    images: torch.Tensor,
    rotations: tuple[int, ...],
    loss_fn: Any,
) -> dict[str, torch.Tensor]:
    """Rotation-prediction loss shared by :func:`rotnet` and ``methods.RotNet``.

    Args:
        backbone: Feature extractor returning ``[N, C, H, W]`` or ``[N, D]``.
        rotation_head: Maps backbone features to one logit per rotation.
        images: Square images ``[B, C, H, W]``.
        rotations: Angles in degrees, each a multiple of 90.
        loss_fn: Callable on ``(logits, rotation_labels)``.

    Returns:
        Dictionary with 'loss', 'embedding' (unrotated images, pooled to
        ``[B, D]``), 'rotation_logits' and 'rotation_accuracy'.
    """
    rotated, rotation_labels = _rotate_batch(images, rotations)
    features = backbone(rotated)
    logits = rotation_head(features)
    loss = loss_fn(logits, rotation_labels)

    batch_size = images.shape[0]
    if 0 in rotations:
        start = rotations.index(0) * batch_size
        embedding = features[start : start + batch_size]
    else:
        # Eval mode so this probe-only pass leaves batch-norm statistics untouched.
        was_training = backbone.training
        backbone.eval()
        with torch.no_grad():
            embedding = backbone(images)
        backbone.train(was_training)
    if embedding.ndim == 4:
        embedding = embedding.mean(dim=(2, 3))

    with torch.no_grad():
        accuracy = (logits.argmax(dim=1) == rotation_labels).float().mean()
    return {
        "loss": loss,
        "embedding": embedding,
        "rotation_logits": logits,
        "rotation_accuracy": accuracy,
    }


def rotnet(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for RotNet (rotation-prediction pretext task).

    Every image is rotated by each angle in ``self.rotations`` (default 0, 90,
    180 and 270 degrees) and the network classifies which rotation it sees.
    All rotations go through the backbone in one pass, so they share
    batch-norm statistics as in the official implementation.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extractor returning ``[N, C, H, W]`` or ``[N, D]``
            - rotation_head: Maps backbone features to one logit per rotation
            - rotnet_loss: Rotation loss, e.g. ``nn.CrossEntropyLoss()``
            - rotations (optional): Angles; defaults to ``(0, 90, 180, 270)``
        batch: Input batch dictionary containing:
            - 'image': Square images ``[B, C, H, W]``, already cropped and flipped
            - 'label': Class labels ``[B]`` (optional, passed through for probes)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Features of the unrotated images ``[B, D]``,
              globally average-pooled when the backbone returns a feature map
            - 'loss': Rotation-classification loss, in every stage so the
              rotation accuracy can be tracked on validation data
            - 'rotation_logits': Logits ``[R*B, R]``
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in :cite:`gidaris2018unsupervised`. The loss has no cross-sample
        terms, so under DDP each rank computes it on its local batch and only
        gradients are averaged. Probes see only the unrotated images. If
        ``rotations`` excludes 0, the embedding comes from an extra no-grad,
        eval-mode pass over the unrotated images, so batch-norm statistics
        still come only from the rotations being trained on.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import rotnet

            nin = spt.backbone.NetworkInNetwork(num_blocks=4, pool=False)
            module = spt.Module(
                forward=rotnet,
                backbone=torch.nn.Sequential(*nin.blocks[:2]),
                rotation_head=torch.nn.Sequential(
                    *nin.blocks[2:],
                    torch.nn.AdaptiveAvgPool2d(1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(192, 4),
                ),
                rotnet_loss=torch.nn.CrossEntropyLoss(),
                optim={"optimizer": {"type": "SGD", "lr": 0.1, "momentum": 0.9}},
            )
    """
    if not hasattr(self, "rotnet_loss"):
        raise ValueError(
            "rotnet requires 'rotnet_loss' to be provided (e.g., nn.CrossEntropyLoss()). "
            "Pass it when constructing the Module: Module(..., rotnet_loss=nn.CrossEntropyLoss(), ...)"
        )
    rotations = tuple(getattr(self, "rotations", ROTNET_ROTATIONS))
    step = _rotnet_step(
        self.backbone,
        self.rotation_head,
        batch["image"],
        rotations,
        self.rotnet_loss,
    )
    out = {
        "embedding": step["embedding"],
        "loss": step["loss"],
        "rotation_logits": step["rotation_logits"],
    }
    if "label" in batch:
        out["label"] = batch["label"]

    self.log(
        f"{stage}/loss",
        step["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    self.log(
        f"{stage}/rotation_accuracy",
        step["rotation_accuracy"],
        on_step=False,
        on_epoch=True,
        sync_dist=True,
    )
    return out


def densecl(
    self: torch.nn.Module,
    batch: dict[str, Any],
    stage: str = "fit",
) -> dict[str, torch.Tensor]:
    """Compute DenseCL embeddings and contrastive loss.

    Args:
        self: Module containing the online and momentum encoders, projection
            heads, DenseCL loss, and queues.
        batch: Input batch containing either a single image or exactly two
            augmented views. Each view contains an image tensor and may
            optionally contain labels.
        stage: Current execution stage used to prefix logged metrics.
            Defaults to "fit".

    Returns:
        A dictionary containing:
            - ``embedding``: Detached pooled backbone features from both views.
            - ``label``: Concatenated labels when provided in the input batch.
            - ``loss``: Scalar DenseCL contrastive loss during training.
            - ``densecl_global_queue``: Detached global keys for queue updates.
            - ``densecl_dense_queue``: Detached dense keys for queue updates.

    Raises:
        ValueError: If the batch contains a number of views other than two.
        RuntimeError: If queues cannot be initialized for a plain spt.Module
            without an attached Trainer.

    Note:
        Unlike the official implementation (one query view, one key view),
        the loss is symmetrized over the two views and both views' keys are
        enqueued. While the queues are empty, the other images of the local
        batch are the negatives.
    """
    out = {}
    views = _get_views_list(batch)

    if views is None:
        features = self.backbone(batch["image"])
        out["embedding"] = features.mean(dim=(-2, -1))
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(
            f"DenseCL requires exactly 2 views, got {len(views)}. "
            "For other configurations, please implement a custom forward function."
        )

    images = [view["image"] for view in views]

    def pool(feature_map: torch.Tensor) -> torch.Tensor:
        return feature_map.mean(dim=(-2, -1))

    def shuffle_batch(images: torch.Tensor):
        batch_size = images.shape[0]
        permutation = torch.randperm(batch_size, device=images.device)
        inverse_permutation = torch.argsort(permutation)
        return images[permutation], inverse_permutation

    def unshuffle_batch(
        feature_maps: torch.Tensor,
        inverse_permutation: torch.Tensor,
    ):
        return feature_maps[inverse_permutation]

    # Online/query encoder.
    q_maps = [self.backbone(image) for image in images]

    out["embedding"] = torch.cat(
        [pool(feature_map) for feature_map in q_maps], dim=0
    ).detach()

    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if not self.training:
        return out

    # Online projections.
    q = [self.global_projector(pool(feature_map)) for feature_map in q_maps]
    r = [self.local_projector(feature_map) for feature_map in q_maps]

    online_modules = (
        self.backbone,
        self.global_projector,
        self.local_projector,
    )
    target_modules = (
        self.momentum_backbone,
        self.momentum_global_projector,
        self.momentum_local_projector,
    )

    # EMA-update momentum encoder parameters.
    with torch.no_grad():
        for online, target in zip(online_modules, target_modules):
            online_parameters = dict(online.named_parameters())
            target_parameters = dict(target.named_parameters())

            if online_parameters.keys() != target_parameters.keys():
                raise RuntimeError(
                    "Online and momentum encoders have different parameter structures."
                )

            for name, target_parameter in target_parameters.items():
                target_parameter.mul_(self.momentum).add_(
                    online_parameters[name],
                    alpha=1.0 - self.momentum,
                )

        shuffled_images_1, inverse_1 = shuffle_batch(images[1])
        shuffled_images_0, inverse_0 = shuffle_batch(images[0])

        shuffled_k_maps_1 = self.momentum_backbone(shuffled_images_1)
        shuffled_k_maps_0 = self.momentum_backbone(shuffled_images_0)

        k_maps = [
            unshuffle_batch(shuffled_k_maps_1, inverse_1),
            unshuffle_batch(shuffled_k_maps_0, inverse_0),
        ]

        k = [
            self.momentum_global_projector(pool(feature_map)) for feature_map in k_maps
        ]
        t = [self.momentum_local_projector(feature_map) for feature_map in k_maps]

    # Resolve the queues.
    queues_managed_by_callbacks = False
    callbacks_modules = getattr(self, "callbacks_modules", None)

    if (
        callbacks_modules is not None
        and "densecl_global_queue" in callbacks_modules
        and "densecl_dense_queue" in callbacks_modules
    ):
        # DenseCL instances initialize their queues in __init__.
        global_queue = callbacks_modules["densecl_global_queue"]
        dense_queue = callbacks_modules["densecl_dense_queue"]

    else:
        # Plain spt.Module: create/find OnlineQueue callbacks.
        queues_managed_by_callbacks = True

        trainer_attached = (
            getattr(self, "_trainer", None) is not None
            or getattr(self, "_fabric", None) is not None
        )

        if not trainer_attached:
            raise RuntimeError(
                "DenseCL requires initialized queues when called without a Trainer."
            )

        queue_length = getattr(
            getattr(self, "hparams", None),
            "queue_length",
            65536,
        )

        if not hasattr(self, "_densecl_global_queue_callback"):
            self._densecl_global_queue_callback = find_or_create_queue_callback(
                self.trainer,
                key="densecl_global_queue",
                queue_length=queue_length,
                dim=k[0].shape[-1],
            )

        if not hasattr(self, "_densecl_dense_queue_callback"):
            self._densecl_dense_queue_callback = find_or_create_queue_callback(
                self.trainer,
                key="densecl_dense_queue",
                queue_length=queue_length,
                dim=t[0].shape[1],
            )

        global_queue = self.callbacks_modules[
            f"ordered_queue_{self._densecl_global_queue_callback.key}"
        ]
        dense_queue = self.callbacks_modules[
            f"ordered_queue_{self._densecl_dense_queue_callback.key}"
        ]

    # Read historical keys before this batch is appended.
    queue_global = None
    if len(global_queue.get()) > 0:
        queue_global = global_queue.get().clone().detach().to(k[0].device)

    queue_dense = None
    if len(dense_queue.get()) > 0:
        queue_dense = dense_queue.get().clone().detach().to(t[0].device)

    loss_12 = self.densecl_loss(
        q[0],
        k[0],
        r[0],
        t[0],
        q_maps[0],
        k_maps[0],
        queue_global=queue_global,
        queue_dense=queue_dense,
    )

    loss_21 = self.densecl_loss(
        q[1],
        k[1],
        r[1],
        t[1],
        q_maps[1],
        k_maps[1],
        queue_global=queue_global,
        queue_dense=queue_dense,
    )

    out["loss"] = (loss_12 + loss_21) / 2

    # Gather detached keys across ranks for queue updates.
    with torch.no_grad():
        current_global_keys = torch.cat(k, dim=0).detach()
        current_dense_keys = torch.cat(
            [pool(feature_map) for feature_map in t],
            dim=0,
        ).detach()

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()

            gathered_global = [
                torch.empty_like(current_global_keys) for _ in range(world_size)
            ]
            gathered_dense = [
                torch.empty_like(current_dense_keys) for _ in range(world_size)
            ]

            torch.distributed.all_gather(
                gathered_global,
                current_global_keys.contiguous(),
            )
            torch.distributed.all_gather(
                gathered_dense,
                current_dense_keys.contiguous(),
            )

            current_global_keys = torch.cat(gathered_global, dim=0)
            current_dense_keys = torch.cat(gathered_dense, dim=0)

        # Direct DenseCL queues have no OnlineQueue callback to update them.
        if not queues_managed_by_callbacks:
            global_queue.append(current_global_keys)
            dense_queue.append(current_dense_keys)

        # Plain spt.Module queues are updated by their OnlineQueue callbacks.
        out["densecl_global_queue"] = current_global_keys
        out["densecl_dense_queue"] = current_dense_keys

    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )

    return out


def equimod(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for EquiMod (SimCLR plus an equivariance module).

    EquiMod keeps SimCLR's invariance loss between two augmented views and adds
    an equivariance loss: an augmentation-conditioned predictor maps the
    embedding of the un-augmented image to the embedding of each augmented view,
    given the parameters of the augmentation that produced it. The parameters
    are read from the records the library's transforms write into each view.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head for the invariance loss
            - simclr_loss: NT-Xent loss for the invariance term
            - equi: EquivarianceModule (heads, parameter projector, loss weight)
            - equi_loss: NT-Xent loss for the equivariance term
        batch: Exactly three view dicts (from MultiViewTransform, as a list
            or as named views): ``[un-augmented, augmented, augmented]``. The
            two augmented views must carry the parameter records of
            ``RandomResizedCrop``, ``RandomHorizontalFlip``, ``ColorJitter``
            and ``RandomGrayscale``. A single dict is treated as validation /
            single-view input.
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Backbone features of the two augmented views, [2B, D]
            - 'loss': invariance + lambda * equivariance (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the EquiMod paper :cite:`devillers2023equimod`. The
        backbone runs once over ``[original, view1, view2]`` so batch-norm
        statistics are shared, as in the official implementation.
        :class:`~stable_pretraining.methods.equimod.EquiMod` runs this
        function when called with a batch dict and a stage.

        Under DDP both NT-Xent terms, invariance and equivariance, use
        negatives gathered from all ranks (``NTXEntLoss`` scores the local
        anchors against the candidates of every rank). Batch-norm statistics
        are per GPU, including the standardisation of the augmentation
        parameters when ``equi`` was built without ``param_stats``, unless
        the module is converted to ``SyncBatchNorm``.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import equimod
            from stable_pretraining.methods.equimod import EquivarianceModule

            backbone = spt.backbone.from_torchvision("resnet18", low_resolution=True)
            module = spt.Module(
                forward=equimod,
                backbone=backbone,
                projector=torch.nn.Linear(512, 128),
                simclr_loss=spt.losses.NTXEntLoss(temperature=0.5),
                equi=EquivarianceModule(512, projector_dims=(2048, 2048, 128)),
                equi_loss=spt.losses.NTXEntLoss(temperature=0.2),
                optim={"optimizer": {"type": "LARS", "lr": 4.0}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if isinstance(views, dict):  # named views: keep insertion order
            views = list(views.values())
        # Module.training_step adds ``batch_idx`` beside top-level named views
        views = [view for view in views if isinstance(view, dict)]
        if len(views) != 3:
            raise ValueError(
                f"EquiMod requires exactly 3 views [original, view1, view2], got "
                f"{len(views)}. Use a MultiViewTransform whose first pipeline "
                "applies no augmentation."
            )
        original, view1, view2 = views
        B = original["image"].shape[0]
        # One pass over [original, view1, view2] so batch-norm statistics are
        # shared by the three, as in the official implementation.
        h = self.backbone(
            torch.cat([original["image"], view1["image"], view2["image"]], dim=0)
        )
        h_views = h[B:]
        out["embedding"] = h_views

        if "label" in view1:
            out["label"] = torch.cat([view1["label"], view2["label"]], dim=0)

        if self.training:
            z = self.projector(h_views)
            invariance = self.simclr_loss(z[:B], z[B:])
            params = torch.cat(
                [self.equi.params_from_view(view1), self.equi.params_from_view(view2)],
                dim=0,
            )
            y_views, y_hat, gain = self.equi(h[:B], h_views, params)
            equivariance = self.equi_loss(y_views, y_hat)
            out["loss"] = invariance + self.equi.weight * equivariance
            for name, value in (
                ("inv", invariance),
                ("equi", equivariance),
                ("equi_gain", gain),
                ("loss", out["loss"]),
            ):
                self.log(
                    f"{stage}/{name}",
                    value,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def _jem_features(
    vit: torch.nn.Module,
    images: torch.Tensor,
    layers: set[int],
    mask: torch.Tensor | None = None,
    mask_token: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """Patch tokens of a timm ViT or Eva after the given blocks, registers left out.

    Layer 0 is the output of the patch embedding, layer ``k`` the output of
    block ``k``; the last block's output goes through the final norm.
    """
    x = vit.patch_embed(images)
    features = {0: x.flatten(1, 2)}
    if mask is not None:
        x = torch.where(mask.view(*x.shape[:3], 1), mask_token.to(x.dtype), x)
    x = vit._pos_embed(x)
    # Encoders with rotary positions (timm's Eva, as in DINOv3) return them beside the tokens
    x, rope = x if isinstance(x, tuple) else (x, None)
    x = vit.norm_pre(x)
    for index, block in enumerate(vit.blocks, start=1):
        x = block(x) if rope is None else block(x, rope=rope)
        if index in layers:
            tokens = vit.norm(x) if index == len(vit.blocks) else x
            features[index] = tokens[:, vit.num_prefix_tokens :]
    return features


def _jem_mask(
    views: int, rows: int, columns: int, ratio: float, blocks: bool
) -> torch.Tensor:
    """Patches to mask in each view, bool ``[views, rows * columns]``.

    With ``blocks``, rectangles of random area and aspect ratio are added
    until ``ratio`` of the patches is covered, then the mask is rolled by a
    random shift so that blocks wrap around the borders: the multi-block
    masking of iBOT with the cyclic shifts of CAPI. Without, a random
    ``ratio`` of the patches.
    """
    target = round(ratio * rows * columns)
    if not blocks:
        return torch.rand(views, rows * columns).argsort(1).argsort(1) < target
    masks = torch.zeros(views, rows, columns, dtype=torch.bool)
    for mask in masks:
        while (missing := target - int(mask.sum())) > 0:
            area = torch.empty(()).uniform_(min(4, missing), missing).item()
            aspect = math.exp(
                torch.empty(()).uniform_(-math.log(3), math.log(3)).item()
            )
            height = min(rows, max(1, round(math.sqrt(area * aspect))))
            width = min(columns, max(1, round(math.sqrt(area / aspect))))
            top = torch.randint(rows - height + 1, ()).item()
            left = torch.randint(columns - width + 1, ()).item()
            mask[top : top + height, left : left + width] = True
        shift = (torch.randint(rows, ()).item(), torch.randint(columns, ()).item())
        mask.copy_(mask.roll(shift, dims=(0, 1)))
    return masks.flatten(1)


def jem(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for JEM, a patch-level student-teacher method.

    Each student view is aligned with the teacher view on the patches the two
    share: the student's categorical distribution of a patch is pulled to the
    teacher's (KL divergence), at several depths of the encoder. Two
    regularizers on the student prevent collapse: one keeps the categories
    informative over the batch, one keeps the patch-to-patch similarities of
    earlier teacher layers readable from the final student patches.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper of a timm ``VisionTransformer``
              or ``Eva`` built with ``dynamic_img_size=True`` and without
              class token
            - projector: TeacherStudentWrapper of a ModuleList with one head
              per entry of ``target_layers``, mapping patches to category logits
            - structure_projector: ModuleList with one head per entry of
              ``structure_layers``, applied to the final student patches
            - jem_loss: JEMLoss instance
            - mask_token: Parameter that replaces masked patch embeddings
            - global_mask_ratio (float): Share of patches masked, in blocks, in
              a student view of the teacher's size
            - local_mask_ratio (float): Share of patches masked at random in a
              smaller student view
            - mask_probability (float): Share of the student views that is masked
            - target_layers (tuple[int]): Aligned blocks, the last block last
            - layer_weights (tuple[float]): Alignment weight of each target layer
            - structure_layers (tuple[int]): Teacher layers whose similarities
              are matched; 0 is the patch embedding
            - global_weight (float): Weight of the global regularizer after warm-up
            - structure_weight (tuple[float, float]): Weight of the structural
              regularizer after warm-up and at the end of training
            - warmup_fraction (float): Share of the training steps over which
              the two regularizer weights warm up

        batch: For training, a dict of views as ``AlignedMultiCrop`` makes
            them: ``"teacher"`` and any number of student views, each a dict
            with ``"image"`` and ``"offset"``, the patch row and column of
            its corner on the grid all views share. Otherwise a dict with a
            single ``"image"`` tensor.
        stage: Training stage ('fit', 'validate', 'test' or 'predict')

    Returns:
        Dictionary containing:

            - 'embedding': Mean of the teacher's final patches, ``[B, D]``
            - 'patch_features': The teacher's final patches, ``[B, N, D]``
            - 'label': Labels if present (for probes/callbacks)
            - 'loss', 'alignment_loss', 'global_loss', 'structure_loss': With
              views only

    Note:
        Introduced in Seitzer et al., "Scalable Patch-Level Self-Supervised
        Learning" (2026). Requires ``TeacherStudentCallback`` for the EMA
        teacher. The batch-mean distribution of the global regularizer is
        gathered across GPUs under DDP; the alignment and the structural
        regularizer are per GPU (see ``JEMLoss``). The global regularizer
        starts at weight 1 and the structural one at 0; both reach their
        configured weights after ``warmup_fraction`` of the training steps.
    """
    out = {}
    depth = len(self.backbone.student.blocks)
    views = {
        name: view
        for name, view in batch.items()
        if isinstance(view, dict) and "offset" in view
    }
    teacher_view = views.pop("teacher", batch)
    if "label" in teacher_view:
        out["label"] = teacher_view["label"]

    layers = {*self.target_layers, *self.structure_layers}
    with torch.no_grad():
        teacher = _jem_features(self.backbone.teacher, teacher_view["image"], layers)
        out["patch_features"] = teacher[depth]
        out["embedding"] = teacher[depth].mean(1)
        if not views:
            return out
        teacher_log_probs = {
            layer: self.jem_loss.log_probabilities(head(teacher[layer]))
            for layer, head in zip(self.target_layers, self.projector.teacher)
        }

    patch = self.backbone.student.patch_embed.patch_size[0]
    teacher_rows, teacher_columns = (
        size // patch for size in teacher_view["image"].shape[-2:]
    )
    alignment = global_term = structure = 0.0
    for view in views.values():
        images = view["image"]
        rows, columns = (size // patch for size in images.shape[-2:])
        full = (rows, columns) == (teacher_rows, teacher_columns)
        ratio = self.global_mask_ratio if full else self.local_mask_ratio
        masked = _jem_mask(len(images), rows, columns, ratio, blocks=full)
        masked = masked.to(images.device) & (
            torch.rand(len(images), 1, device=images.device) < self.mask_probability
        )
        student = _jem_features(
            self.backbone.student,
            images,
            set(self.target_layers),
            masked,
            self.mask_token,
        )

        shift = view["offset"] - teacher_view["offset"]
        row = shift[:, :1] + torch.arange(rows, device=images.device)
        column = shift[:, 1:] + torch.arange(columns, device=images.device)
        overlap = (
            ((row >= 0) & (row < teacher_rows))[:, :, None]
            & ((column >= 0) & (column < teacher_columns))[:, None, :]
        ).flatten(1)
        index = (
            row.clamp(0, teacher_rows - 1)[:, :, None] * teacher_columns
            + column.clamp(0, teacher_columns - 1)[:, None, :]
        ).flatten(1)

        def matching(tokens: torch.Tensor) -> torch.Tensor:
            return tokens.gather(1, index[:, :, None].expand(-1, -1, tokens.shape[-1]))

        for layer, weight, head in zip(
            self.target_layers, self.layer_weights, self.projector.student
        ):
            log_probs = self.jem_loss.log_probabilities(head(student[layer]))
            alignment = alignment + weight * self.jem_loss.alignment(
                log_probs, matching(teacher_log_probs[layer]), masked, overlap
            )
            global_term = global_term + self.jem_loss.global_regularizer(log_probs)
        for layer, head in zip(self.structure_layers, self.structure_projector):
            structure = structure + self.jem_loss.structural_regularizer(
                head(student[depth]), matching(teacher[layer]), overlap
            )

    alignment = alignment / len(views)
    global_term = global_term / (len(views) * len(self.target_layers))
    structure = structure / (len(views) * len(self.structure_layers))

    attached = self._trainer is not None
    progress = (
        self.global_step / self.trainer.estimated_stepping_batches if attached else 0.0
    )
    warmup = min(progress / self.warmup_fraction, 1.0)
    start, end = self.structure_weight
    global_weight = 1.0 + warmup * (self.global_weight - 1.0)
    structure_weight = warmup * start + max(progress - self.warmup_fraction, 0.0) / (
        1.0 - self.warmup_fraction
    ) * (end - start)

    out["alignment_loss"] = alignment
    out["global_loss"] = global_term
    out["structure_loss"] = structure
    out["loss"] = alignment + global_weight * global_term + structure_weight * structure
    if attached:
        self.log_dict(
            {
                f"{stage}/{name}": out[name]
                for name in ("loss", "alignment_loss", "global_loss", "structure_loss")
            },
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    return out


def ssley(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode two augmented views and optimize the SSL-EY objective.

    Args:
        self: Module with backbone, projector, and ssley_loss attributes.
        batch: Two view dictionaries under ``views`` (list or named mapping),
            a direct mapping of named views, or a single image dictionary.
            Labels are optional and are passed through for evaluation callbacks.
        stage: Framework stage, such as ``fit``, ``validate``, or ``test``.

    Returns:
        Backbone embeddings, optional labels, and a loss during training.

    Note:
        Single-view batches are supported for evaluation only. The projector
        is skipped during evaluation; no labels enter the SSL objective.
    """
    views = _get_views_list(batch)
    if views is None:
        if self.training:
            raise ValueError("SSL-EY training requires exactly two views")
        out = {"embedding": self.backbone(batch["image"])}
        if "label" in batch:
            out["label"] = batch["label"]
        return out
    if isinstance(views, dict):
        views = list(views.values())
    if len(views) != 2:
        raise ValueError("SSL-EY requires exactly two views")
    embeddings = [self.backbone(view["image"]) for view in views]
    out = {"embedding": torch.cat(embeddings, dim=0)}
    if all("label" in view for view in views):
        out["label"] = torch.cat([view["label"] for view in views], dim=0)
    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["loss"] = self.ssley_loss(*projections)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=projections[0].shape[0],
        )
    return out


def local_dim(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for local Deep InfoMax (DIM).

    Local DIM maximizes a Jensen-Shannon estimate of the mutual information
    between the global feature of an image and every location of an
    intermediate feature map of the same image. Negatives pair the global
    feature with feature maps of the other images in the batch, so a single
    un-augmented view per image is enough. An adversarial term can
    optionally match the global feature to a uniform prior.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: ``HiddenStateExtractor`` wrapping the encoder
            - local_layer: Name of the hooked layer giving the local feature map
            - dim_critic: Critic scoring global/local pairs (``LocalGlobalCritic``)
            - dim_loss: Local DIM loss (``LocalDIMLoss``)
            - prior_loss (optional): Prior matching loss (``DIMPriorLoss``)
            - prior_weight (optional): Prior weight ``gamma`` (default 0: no prior)
        batch: Input batch dictionary containing:
            - 'image': Tensor of images [N, C, H, W]
            - 'label': Labels [N] (optional, passed through for callbacks)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Global features from the backbone
            - each hooked layer name: its captured hidden state (for probes)
            - 'loss': Local DIM loss plus prior terms (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the Deep InfoMax paper :cite:`hjelm2019learningdeeprepresentationsmutual`. Only
        the local objective (and optional prior) is implemented; the global
        DIM objective is not. The discriminator loss of the prior term is
        added to ``loss`` with weight 1, as in the reference implementation;
        it never reaches the encoder. Negatives are the other images of each
        GPU's local batch: under DDP they are not gathered across GPUs, so the
        number of negatives depends on the per-GPU batch size.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import local_dim

            backbone = spt.backbone.HiddenStateExtractor(encoder, ["layer1"])
            module = spt.Module(
                forward=local_dim,
                backbone=backbone,
                local_layer="layer1",
                dim_critic=spt.backbone.LocalGlobalCritic(128, 64),
                dim_loss=spt.losses.LocalDIMLoss(),
                prior_loss=spt.losses.DIMPriorLoss(
                    spt.backbone.MLP(64, [1000, 200, 1])
                ),
                prior_weight=0.1,
                optim={
                    "optimizer": {"type": "Adam", "lr": 1e-4, "betas": (0.5, 0.999)}
                },
            )
    """
    features = self.backbone(batch["image"])
    out = dict(features.hidden_states)
    out["embedding"] = features.last_hidden_state
    if "label" in batch:
        out["label"] = batch["label"]

    if self.training:
        local_features = features.hidden_states[self.local_layer]
        local_loss = self.dim_loss(self.dim_critic(local_features, out["embedding"]))
        out["loss"] = local_loss

        prior_weight = getattr(self, "prior_weight", 0.0)
        if prior_weight > 0:
            prior = self.prior_loss(out["embedding"])
            out["loss"] = (
                out["loss"] + prior_weight * prior["encoder"] + prior["discriminator"]
            )
            self.log(
                f"{stage}/prior_encoder_loss",
                prior["encoder"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"{stage}/prior_discriminator_loss",
                prior["discriminator"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

        self.log(
            f"{stage}/local_dim_loss",
            local_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    return out


def dcl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DCL (Decoupled Contrastive Learning).

    Aligns positive views while contrasting against other samples, excluding
    both self-similarities and positive pairs from the loss denominator.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head mapping features to latent space
            - dcl_loss: Decoupled contrastive loss function
        batch: Dictionary with two view dictionaries under "views", two named
            view dictionaries, or a single "image" dictionary for evaluation.
        stage: Runtime stage. "fit" and "train" compute the loss when the module
            is in training mode; "validate", "val", "test", and "predict"
            return embeddings without computing the loss.

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'projection': Projected embeddings (during training only)
            - 'loss': Decoupled contrastive loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Raises:
        ValueError: If the multi-view batch does not contain exactly two views,
            or a single-view batch is supplied during training.

    Note:
        Introduced by Yeh et al., "Decoupled Contrastive Learning" (ECCV 2022).
        https://arxiv.org/abs/2110.06848

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import dcl

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=dcl,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                dcl_loss=spt.losses.DCLLoss(temperature=0.1),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}
    compute_loss = self.training and stage in ("fit", "train")
    # Module adds batch_idx before forwarding; it is metadata, not a named view.
    views = _get_views_list({k: v for k, v in batch.items() if k != "batch_idx"})

    if views is None:
        if compute_loss:
            raise ValueError("DCL requires exactly 2 views during training")

        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(f"DCL requires exactly 2 views, got {len(views)}")

    embeddings = [self.backbone(view["image"]) for view in views]
    out["embedding"] = torch.cat(embeddings, dim=0)
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if compute_loss:
        projections = [self.projector(embedding) for embedding in embeddings]
        out["projection"] = torch.cat(projections, dim=0)
        out["loss"] = self.dcl_loss(projections[0], projections[1])
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    return out


def simdinov2(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SimDINOv2.

    SimDINOv2 replaces DINOv2's prototypes, softmax, centering and Sinkhorn-Knopp
    with three plain terms: cosine compression between student and teacher CLS
    features, a coding-rate expansion term on the student's global views, and
    cosine similarity at masked patch positions. The training step is shared
    with :class:`~stable_pretraining.methods.SimDINOv2`, so both entry points
    compute the same loss.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper around a timm ViT built with
              ``dynamic_img_size=True`` (needed for local crops)
            - cls_head: TeacherStudentWrapper for the CLS projection head
            - patch_head: TeacherStudentWrapper for the patch projection head
            - mask_token: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
            - simdinov2_loss: SimDINOv2Loss instance

            Optional masking attributes (defaults in brackets):
            ``mask_ratio_min_max`` [(0.1, 0.5)], ``mask_sample_probability``
            [0.5], ``min_num_patches`` [4], ``max_num_patches`` [n_patches // 2],
            ``min_aspect`` [0.3], ``max_aspect`` [1 / min_aspect].
        batch: Either a dict of named views whose keys start with ``"global"``
            or ``"local"`` (from MultiViewTransform), or a single-view dict with
            ``"image"`` for validation.
        stage: Stage name passed by :class:`~stable_pretraining.Module`
            (e.g. ``"fit"`` or ``"validate"``), used as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Teacher backbone CLS features, ``[n_global * B, D]``
              for multi-view batches and ``[B, D]`` for single-view batches
            - 'loss': Combined SimDINOv2 loss (training only)
            - 'label': Labels if present, repeated to match 'embedding'
            - loss diagnostics: component terms during training

    Note:
        Introduced in Wu et al., "Simplifying DINO via Coding Rate
        Regularization" (arXiv:2502.10385). Requires
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` for the
        EMA teacher updates.

    Example:
        ::

            import timm
            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import simdinov2

            vit = timm.create_model(
                "vit_small_patch16_224", num_classes=0, dynamic_img_size=True
            )


            def head():
                return spt.TeacherStudentWrapper(
                    torch.nn.Sequential(
                        torch.nn.Linear(384, 2048),
                        torch.nn.GELU(),
                        torch.nn.Linear(2048, 256),
                        spt.backbone.L2Norm(),
                    )
                )


            module = spt.Module(
                forward=simdinov2,
                backbone=spt.TeacherStudentWrapper(vit),
                cls_head=head(),
                patch_head=head(),
                mask_token=torch.nn.Parameter(torch.zeros(1, 1, 384)),
                simdinov2_loss=spt.losses.SimDINOv2Loss(),
                optim={"optimizer": {"type": "AdamW", "lr": 5e-4}},
            )
    """
    # Deferred: ``methods`` imports the package root, which imports this module.
    from .methods.simdinov2 import _has_cls_token, _simdinov2_forward

    return _simdinov2_forward(
        self,
        batch,
        stage,
        loss_fn=getattr(self, "simdinov2_loss", None),
        has_cls=_has_cls_token(self.backbone.student),
    )


def lfr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Learning From Randomness (LFR).

    The encoder sees a single, unaugmented view. Each predictor head maps the
    embedding to the output of one frozen random projector, and the batch-wise
    Barlow Twins loss is averaged over projectors.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Encoder returning ``[B, E]`` embeddings
            - projectors: ``nn.ModuleList`` of frozen random target networks
            - predictors: ``nn.ModuleList`` with one head per projector
            - lfr_loss: :class:`~stable_pretraining.losses.BatchwiseBarlowTwinsLoss`
            - input_key (optional): Batch key of the inputs, ``"image"`` by default
        batch: Single-view dictionary with inputs and, optionally, ``label``
        stage: Lightning stage (``"fit"``, ``"validate"``, ``"test"`` or
            ``"predict"``); the loss is skipped for ``"predict"``

    Returns:
        Dictionary containing:
            - 'embedding': Encoder representations
            - 'loss': LFR loss averaged over projectors (all stages except
              ``"predict"``)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the LFR paper :cite:`sui2024lfr`. The alternating
        encoder/predictor schedule lives in :class:`~stable_pretraining.LFR`;
        a plain :class:`~stable_pretraining.Module` with this forward trains
        both halves jointly, which the paper reports to be less stable.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import lfr
            from stable_pretraining.methods.lfr import random_image_projector

            module = spt.Module(
                forward=lfr,
                backbone=spt.backbone.from_timm("resnet18", num_classes=0),
                projectors=torch.nn.ModuleList([random_image_projector(256)]),
                predictors=torch.nn.ModuleList([torch.nn.Linear(512, 256)]),
                lfr_loss=spt.losses.BatchwiseBarlowTwinsLoss(),
            )
    """
    if not hasattr(self, "lfr_loss"):
        raise ValueError(
            "lfr requires 'lfr_loss' to be provided (e.g., spt.losses.BatchwiseBarlowTwinsLoss()). "
            "Pass it when constructing the Module: Module(..., lfr_loss=spt.losses.BatchwiseBarlowTwinsLoss(), ...)"
        )
    inputs = batch[getattr(self, "input_key", "image")]
    embedding = self.backbone(inputs)
    if embedding.ndim != 2:
        raise ValueError(
            f"LFR encoder must return [B, E] embeddings, got {tuple(embedding.shape)}"
        )
    out = {"embedding": embedding}
    if "label" in batch:
        out["label"] = batch["label"]
    if stage == "predict":
        return out

    # Frozen random targets are cheap; computing them outside autocast keeps
    # their large untrained activations exact under mixed precision. Inputs
    # follow each projector's dtype, which true-precision modes change.
    targets = []
    with torch.no_grad(), torch.autocast(inputs.device.type, enabled=False):
        for projector in self.projectors:
            weight = next(projector.parameters(), None)
            target_inputs = inputs
            if weight is not None and inputs.is_floating_point():
                target_inputs = inputs.to(weight.dtype)
            targets.append(projector(target_inputs))
    # Average over projectors as in the authors' code: the paper's Eq. 5 sums,
    # which scales gradients by the number of projectors and makes the
    # published learning rate diverge with 40 projectors.
    out["loss"] = torch.stack(
        [
            # Validation/test batches may differ in size across ranks, so only
            # training gathers negatives from every rank.
            self.lfr_loss(predictor(embedding), target, gather=stage == "fit")
            for predictor, target in zip(self.predictors, targets)
        ]
    ).mean()
    # Direct calls (outside a running Trainer stage) must not log.
    if self._trainer is not None and self.trainer.state.stage is not None:
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=stage == "fit",
            on_epoch=True,
            batch_size=inputs.shape[0],
            sync_dist=True,
            prog_bar=True,
        )
    return out


def _lambda_jepa_invariance(
    z: torch.Tensor, target: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Mean squared distance between all pairs of view projections.

    The mean over view pairs equals ``2V / (V - 1)`` times the mean squared
    distance to the view center; with ``target`` the center is replaced by it.

    Args:
        z: View projections of shape ``[V, N, K]``.
        target: Optional per-image target of shape ``[N, K]``.

    Returns:
        Scalar invariance loss.
    """
    n_views = z.size(0)
    center = z.mean(0, keepdim=True) if target is None else target.unsqueeze(0)
    return (z - center).square().mean() * (2 * n_views / (n_views - 1))


def _generator_device(device: torch.device) -> torch.device:
    """Return the device to create a seeded generator on for tensors on ``device``.

    Neuron rejects explicit device generators, so its generators live on CPU and
    the draws are moved to the device afterwards.
    """
    device = torch.device(device)
    return torch.device("cpu") if device.type == "neuron" else device


def _sacreg_generator(self, device: torch.device) -> torch.Generator:
    """Return a generator seeded with the training step for the SACReg bases.

    Args:
        self: Module with a ``slice_step`` long buffer, advanced by one per call.
        device: Device of the embeddings.

    Returns:
        Generator seeded with rank 0's step, so that all ranks draw the same bases.
    """
    with torch.no_grad():
        step = self.slice_step.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(step, src=0)
        self.slice_step.add_(1)
    return torch.Generator(device=_generator_device(device)).manual_seed(step.item())


def lambda_jepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for λ-JEPA (multi-view invariance with SACReg).

    λ-JEPA makes the projections of several augmented views of an image agree,
    while SACReg pushes the view centers of the projections and of the backbone
    representations toward an isotropic Gaussian::

        loss = w_inv * invariance + beta_z * SACReg(z̄) + beta_h * SACReg(h̄)

    The invariance term is the mean squared distance between all pairs of
    projected views, or, when ``backbone`` and ``projector`` are
    :class:`~stable_pretraining.TeacherStudentWrapper`, the squared distance of
    each view to the mean projection of the views under the EMA teacher.

    Args:
        self: Module instance with required attributes:

            - backbone: Feature extraction network, or a TeacherStudentWrapper
              for the EMA target
            - projector: Projection head, wrapped like ``backbone``
            - sacreg_z: SACRegLoss on the view centers of the projections
            - sacreg_h: SACRegLoss on the view centers of the backbone features
            - slice_step: Long buffer counting the steps (seeds the SACReg bases)
            - w_inv, beta_z, beta_h: Weights of the three loss terms

        batch: Either ``{"views": [view dicts]}`` (from MultiViewTransform with
            a list of transforms, at least two views of the same size) or a
            single dict with ``"image"`` (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Backbone features (of the student when using an EMA target)
            - 'loss': Combined loss (during training only)
            - 'inv_loss', 'sacreg_z_loss', 'sacreg_h_loss': Loss terms (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the λ-JEPA paper :cite:`demirel2026lambda`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import lambda_jepa

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=lambda_jepa,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 256),
                sacreg_z=spt.losses.SACRegLoss(slice_dim=128),
                sacreg_h=spt.losses.SACRegLoss(slice_dim=256),
                w_inv=22.81,
                beta_z=222.26,
                beta_h=4.054,
                optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
            )
            module.register_buffer("slice_step", torch.zeros((), dtype=torch.long))
    """
    out = {}
    ema_target = hasattr(self.backbone, "forward_teacher")
    student = self.backbone.forward_student if ema_target else self.backbone

    views = _get_views_list(batch)
    if views is None:
        # Single-view validation
        out["embedding"] = student(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) < 2:
        raise ValueError(f"λ-JEPA requires at least 2 views, got {len(views)}.")
    n_views, batch_size = len(views), views[0]["image"].shape[0]
    images = torch.cat([view["image"] for view in views], dim=0)
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    features = student(images)
    out["embedding"] = features.detach()
    if not self.training:
        return out

    if ema_target:
        projected = self.projector.forward_student(features)
        with torch.no_grad():
            target = self.projector.forward_teacher(
                self.backbone.forward_teacher(images)
            )
        target = target.view(n_views, batch_size, -1).mean(0)
    else:
        projected = self.projector(features)
        target = None

    h = features.view(n_views, batch_size, -1)
    z = projected.view(n_views, batch_size, -1)
    generator = _sacreg_generator(self, z.device)
    out["inv_loss"] = _lambda_jepa_invariance(z, target)
    out["sacreg_z_loss"] = self.sacreg_z(z.mean(0), generator)
    out["sacreg_h_loss"] = self.sacreg_h(h.mean(0), generator)
    out["loss"] = (
        self.w_inv * out["inv_loss"]
        + self.beta_z * out["sacreg_z_loss"]
        + self.beta_h * out["sacreg_h_loss"]
    )
    for name in ("inv_loss", "sacreg_z_loss", "sacreg_h_loss", "loss"):
        self.log(
            f"{stage}/{name}",
            out[name],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=name == "loss",
        )
    return out


def lehami(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for LeHami (symplectic Hamiltonian latent dynamics).

    Encodes every frame of a clip to a position ``q``, estimates momenta ``p``
    with Savitzky-Golay stencils, rolls the leapfrog flow out on its own
    predictions from a causal anchor at frame 3, and scores each step against
    the encoder's positions and the centered-stencil momenta. SIGReg on the
    encoder's latents keeps them from collapsing.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: Maps frames ``[N, C, H, W]`` to features ``[N, D]``
            - projector: Maps features ``[N, D]`` to positions ``[N, d]``
            - flow: :class:`~stable_pretraining.methods.lehami.SeparableHamiltonianFlow`;
              its ``dt`` is also the frame spacing of the momentum stencils
            - lehami_loss: :class:`~stable_pretraining.losses.LeHamiLoss`
            - action_encoder (optional): Maps actions ``[B, T - 1, a]`` to the
              flow's action embedding; absent or ``None`` for passive dynamics

        batch: Dict with ``"video"`` frames ``[B, T, C, H, W]`` and, when the
            module has an action encoder, ``"action"`` ``[B, T - 1, a]`` or
            longer, where action ``t`` leads from frame ``t`` to frame ``t + 1``.
        stage: ``"fit"``, ``"validate"``, ``"test"`` or ``"predict"``.

    Returns:
        Dictionary containing:

            - 'embedding': Detached positions ``q`` for every frame ``[B, T, d]``
            - 'loss': ``pos_loss + momentum_weight * mom_loss + lamb * sigreg_loss``
            - 'pos_loss', 'mom_loss', 'sigreg_loss': Its terms, see
              :class:`~stable_pretraining.losses.LeHamiLoss`

        The losses are computed in every stage but ``"predict"``, and need
        clips of at least 7 frames: ``T = 14`` gives the paper's 8-step unroll.

    Note:
        Introduced in Yalovetzky, Balestriero & LeCun, "LeHami: Symplectic
        Latent Dynamics Toward Long-Horizon Rollouts in World Models", 2026
        (arXiv:2610.15267). Under DDP, SIGReg's statistics are averaged over
        all ranks (the global batch); see
        :class:`~stable_pretraining.losses.LeHamiLoss`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import lehami
            from stable_pretraining.methods.lehami import SeparableHamiltonianFlow

            module = spt.Module(
                forward=lehami,
                encoder=encoder,  # frames -> [N, 512]
                projector=torch.nn.Linear(512, 32),
                flow=SeparableHamiltonianFlow(32, hidden_dim=1024),
                lehami_loss=spt.losses.LeHamiLoss(lamb=0.25),
            )
            out = module({"video": torch.randn(4, 14, 3, 64, 64)}, stage="fit")
    """
    video = batch["video"]
    b, t = video.shape[:2]
    q = self.projector(self.encoder(video.flatten(0, 1))).unflatten(0, (b, t))
    out = {"embedding": q.detach()}
    if stage == "predict":
        return out

    action_encoder = getattr(self, "action_encoder", None)
    u = None
    if action_encoder is not None:
        if batch.get("action") is None:
            raise ValueError("this model takes actions: pass batch['action']")
        u = action_encoder(batch["action"].to(q.dtype))
    loss, pos_loss, mom_loss, sigreg_loss = _lehami_objective(self, q, u)
    out.update(loss=loss, pos_loss=pos_loss, mom_loss=mom_loss, sigreg_loss=sigreg_loss)
    for name in ("loss", "pos_loss", "mom_loss", "sigreg_loss"):
        self.log(
            f"{stage}/{name}",
            out[name],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=name == "loss",
        )
    return out


def _lehami_objective(self, q: torch.Tensor, u: Optional[torch.Tensor]):
    """LeHami rollout objective on positions ``q`` ``[B, T, d]``.

    Shared by :func:`lehami` and :class:`~stable_pretraining.methods.LeHami`.
    ``u`` is the action embedding ``[B, T - 1, a]`` or ``None``. Returns
    ``(loss, pos_loss, mom_loss, sigreg_loss)``.
    """
    from .methods.lehami import (
        CAUSAL_WINDOW,
        CENTERED_HALFWIDTH,
        causal_momentum,
        centered_momentum,
    )

    t = q.shape[1]
    anchor = CAUSAL_WINDOW - 1
    n_unroll = t - 1 - CENTERED_HALFWIDTH - anchor
    if n_unroll < 1:
        raise ValueError(f"clips need at least 7 frames, got {t}")
    if u is not None and u.shape[1] < anchor + n_unroll:
        raise ValueError(
            f"need actions for at least {anchor + n_unroll} transitions, got {u.shape[1]}"
        )

    dt = self.flow.dt
    p_ref = centered_momentum(q, dt)  # frames 2 .. T - 3
    q_t = q[:, anchor]
    p_t = causal_momentum(q[:, : anchor + 1], dt)
    q_pred, p_pred = [], []
    for k in range(n_unroll):
        q_t, p_t = self.flow(q_t, p_t, None if u is None else u[:, anchor + k])
        q_pred.append(q_t)
        p_pred.append(p_t)
    # Step k lands on frame anchor + 1 + k; p_ref[:, i] is frame i + 2.
    first = anchor + 1
    lag = first - CENTERED_HALFWIDTH
    return self.lehami_loss(
        torch.stack(q_pred, 1),
        torch.stack(p_pred, 1),
        q[:, first : first + n_unroll],
        p_ref[:, lag : lag + n_unroll],
        q[:, CENTERED_HALFWIDTH : t - CENTERED_HALFWIDTH],
        p_ref,
    )


def lewm(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute the LeWM prediction and regularization losses.

    Args:
        self: Stable Pretraining module containing the world model.
        batch: Dictionary containing image sequences and actions.
        stage: Training, validation, or test stage.

    Returns:
        Dictionary containing embeddings and training losses.

    Note:
        Both context and target embeddings receive gradients,
        matching the official LeWM implementation.
    """
    batch["action"] = torch.nan_to_num(batch["action"], nan=0.0)

    output = self.model.encode(batch)

    emb = output["emb"]
    act_emb = output["act_emb"]

    ctx_emb = emb[:, : self.history_size]
    ctx_act = act_emb[:, : self.history_size]

    tgt_emb = emb[:, self.num_preds :]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    output.update(self.loss_fn(pred_emb, tgt_emb, emb))
    output["embedding"] = emb

    # Log prediction, regularization, and total losses
    self.log_dict(
        {
            f"{stage}/pred_loss": output["pred_loss"].detach(),
            f"{stage}/sigreg_loss": output["sigreg_loss"].detach(),
            f"{stage}/loss": output["loss"].detach(),
        },
        on_step=True,
        sync_dist=True,
    )

    return output


def _iwm_encode(
    patches: torch.Tensor,
    indices: torch.Tensor,
    grid_h: int,
    grid_w: int,
    encoder: torch.nn.Module,
) -> torch.Tensor:
    """Encode the patches at ``indices`` through a ``MaskedEncoder``.

    Args:
        patches: All patch embeddings [B, N, D]
        indices: Indices of the patches to encode [B, K]
        grid_h: Patch grid height
        grid_w: Patch grid width
        encoder: Student or teacher ``MaskedEncoder``

    Returns:
        Encoded representations [B, K, D]
    """
    B, _, D = patches.shape
    # patch -> posemb -> mask -> block -> norm
    _, pos = encoder._get_pos_embed(grid_h, grid_w)
    x = patches + pos.expand(B, -1, -1)
    x = torch.gather(x, 1, indices.unsqueeze(-1).expand(-1, -1, D))
    x = encoder.vit.pos_drop(x)
    x = encoder.vit.blocks(x)
    return encoder.vit.norm(x)


def iwm(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for IWM (Image World Models).

    IWM extends I-JEPA so the predictor learns to apply photometric
    transformations in latent space: from the visible patches of a masked,
    corrupted source view, it predicts the EMA teacher's representation of a
    target view at the masked positions, conditioned on the action mapping the
    source to the target. The loss is the mean squared error to the
    layer-normed teacher representation.

    Args:
        self: Module instance with required attributes:

            - encoder: TeacherStudentWrapper around a MaskedEncoder
            - predictor: FlexibleTransformer whose mask tokens are conditioned
              on the action through ``query_cond_net``
            - masking: IJEPAMasking sampling the masked blocks
            - embed_dim: Encoder embedding dimension

        batch: Either ``{"source": view, "target": view, "action": [B, A]}``
            (from MultiViewTransform followed by IWMAction) for training, or a
            single dict with ``"image"`` (for validation/single-view)
        stage: Training stage ('fit', 'validate', 'test' or 'predict')

    Returns:
        Dictionary containing:

            - 'embedding': Mean-pooled student patch features [B, D], of the
              target view during training and of ``"image"`` otherwise
            - 'loss': MSE between predictions and targets (during training)
            - 'predictions', 'targets': Predicted and teacher representations
              at the masked positions [B, N_tgt, D] (during training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the IWM paper :cite:`garrido2024learning`.

    Example:
        ::

            from stable_pretraining.methods import IWM

            # IWM wires the required attributes and calls this function
            model = IWM("vit_small_patch16_224")
            batch = {
                "source": {"image": source},
                "target": {"image": target},
                "action": action,
            }
            out = model(batch, stage="fit")
            out["loss"].backward()
    """
    out = {}
    view = batch["source"] if self.training else batch
    if "label" in view:
        out["label"] = view["label"]

    if not self.training:
        out["embedding"] = _iwm_embed(self, view["image"])
        return out

    out.update(
        _iwm_step(self, view["image"], batch["target"]["image"], batch["action"])
    )
    self.log(f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True)
    return out


def _iwm_all_idx(images: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Indices of every patch, [B, grid_h * grid_w]."""
    idx = torch.arange(grid_h * grid_w, device=images.device)
    return idx.unsqueeze(0).expand(images.shape[0], -1)


def _iwm_embed(self, images: torch.Tensor) -> torch.Tensor:
    """Mean-pooled student features of all patches of ``images``, [B, D].

    Args:
        self: Module with an IWM ``encoder`` (see :func:`iwm`)
        images: Input images [B, C, H, W]

    Returns:
        Detached embedding [B, D]
    """
    student = self.encoder.student
    grid_h, grid_w = student._get_grid_size(images)
    with torch.no_grad():
        embedding = _iwm_encode(
            student.patch_embed(images),
            _iwm_all_idx(images, grid_h, grid_w),
            grid_h,
            grid_w,
            student,
        )
    return embedding.mean(dim=1)


def _iwm_step(
    self, source: torch.Tensor, target: torch.Tensor, action: torch.Tensor
) -> dict[str, torch.Tensor]:
    """One IWM training step on image tensors, without logging.

    Args:
        self: Module with the attributes listed in :func:`iwm`
        source: Source view images [B, C, H, W]
        target: Target view images [B, C, H, W]
        action: Action mapping the source to the target [B, A]

    Returns:
        Dictionary with ``"loss"``, ``"embedding"`` [B, D] (student features of
        the target view), ``"predictions"`` and ``"targets"`` [B, N_tgt, D]
    """
    student = self.encoder.student
    B = source.shape[0]
    grid_h, grid_w = student._get_grid_size(source)
    all_idx = _iwm_all_idx(source, grid_h, grid_w)
    patches = student.patch_embed(source)

    mask_out = self.masking(patches, grid_h, grid_w)
    context = _iwm_encode(patches, mask_out.context_idx, grid_h, grid_w, student)

    with torch.no_grad():
        # Teacher: full forward on the target, then select masked positions
        teacher = self.encoder.teacher
        teacher_full = _iwm_encode(
            teacher.patch_embed(target), all_idx, grid_h, grid_w, teacher
        )
        teacher_full = torch.nn.functional.layer_norm(
            teacher_full, [teacher_full.size(-1)]
        )  # extra norm on targets, as in I-JEPA
        D = teacher_full.size(-1)
        targets = torch.gather(
            teacher_full, 1, mask_out.target_idx.unsqueeze(-1).expand(-1, -1, D)
        )

        # Embedding: the target view, which has no destructive augmentations
        embedding = _iwm_encode(
            student.patch_embed(target), all_idx, grid_h, grid_w, student
        )

    N_tgt = mask_out.target_idx.shape[1]
    queries = torch.zeros(
        B, N_tgt, self.embed_dim, device=source.device, dtype=context.dtype
    )
    query_mask = torch.ones(B, N_tgt, device=source.device, dtype=torch.bool)
    predictions = self.predictor(
        context=context,
        queries=queries,
        context_idx=mask_out.context_idx,
        query_idx=mask_out.target_idx,
        query_mask=query_mask,
        query_cond=action,
    )

    # Squared L2 of the paper, averaged over masked patches as in I-JEPA
    return {
        "loss": torch.nn.functional.mse_loss(predictions, targets),
        "embedding": embedding.mean(dim=1),
        "predictions": predictions,
        "targets": targets,
    }


def capi(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Predict dropped patch clusters from visible patches of the same crop.

    Args:
        self: Module with CAPI backbone, frozen teacher, student_head, clustering,
            capi_loss, mask_ratio, prediction_subsampling, and representation.
        batch: Dict containing a single image tensor and optional evaluation labels.
        stage: ``train``/``fit`` for SSL training; other stages extract full features.

    Returns:
        Dict containing mean patch embedding and patch_features. Training adds
        total loss, prediction_loss, clustering_loss, and clustering diagnostics.

    Note:
        Labels are passed through for callbacks and never used by the SSL loss.
        Clustering sees detached full-image teacher patches, balanced independently
        at every position. CAPIEMA averages the student backbone, excluding heads.
    """
    from .backbone.capi import capi_mask

    images = batch["image"]
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("CAPI expects one BCHW image tensor")
    p = self.backbone.patch_size
    if images.shape[-2] % p or images.shape[-1] % p:
        raise ValueError("Image dimensions must be divisible by patch size")
    training = self.training and stage in ("train", "fit")
    self.teacher.eval()
    with torch.no_grad():
        teacher_patches, _ = self.teacher.forward_pretrain(images)
    output = dict(batch)
    if self.representation == "teacher":
        patches = teacher_patches
    else:
        patches, _ = self.backbone.forward_pretrain(images)
    output.update(embedding=patches.mean(1), patch_features=patches)
    if not training:
        return output
    visible, predicted = capi_mask(
        images.shape[0],
        (images.shape[-2] // p, images.shape[-1] // p),
        images.device,
        self.mask_ratio,
        self.prediction_subsampling,
    )
    _, predictions = self.backbone.forward_pretrain(
        images, visible, predicted, do_prediction=True
    )
    logits = self.clustering(
        torch.nn.functional.normalize(teacher_patches.detach(), dim=-1, eps=1e-7)
    )
    terms = self.capi_loss(self.student_head(predictions), logits, predicted)
    targets = terms.pop("assignments")
    output.update(terms)
    output.update(
        visible_indices=visible,
        predict_indices=predicted,
        target_entropy=-(targets * targets.clamp_min(1e-12).log()).sum(-1).mean(),
        cluster_occupancy=targets.new_tensor(
            targets.argmax(-1).unique().numel() / targets.shape[-1]
        ),
        feature_variance=teacher_patches.float().var(dim=0, unbiased=False).mean(),
    )
    if self._trainer is not None:
        for key in (
            "loss",
            "prediction_loss",
            "clustering_loss",
            "target_entropy",
            "cluster_occupancy",
            "feature_variance",
        ):
            self.log(
                f"{stage}/{key}",
                output[key],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=images.shape[0],
            )
    return output


def _pooled_embedding(outputs: Any, key: str) -> torch.Tensor:
    """Extract a [B, D] embedding from a tensor or a Hugging Face model output."""
    if isinstance(outputs, torch.Tensor):
        return outputs
    for name in (key, "pooler_output"):
        value = getattr(outputs, name, None)
        if value is not None:
            return value
    raise ValueError(
        f"Expected model output to be a tensor or expose '{key}' or 'pooler_output'."
    )


def siglip(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SigLIP image-text pretraining.

    SigLIP :cite:`zhai2023sigmoid` learns aligned image-text representations
    with an independent sigmoid loss over every image-text pair in the batch.
    Matching pairs are expected to be aligned along the batch diagonal.

    Args:
        self: Module instance with ``vision_model``, ``text_model``, and
            ``siglip_loss`` attributes. Each encoder must return a ``[B, D]``
            tensor or an output exposing ``image_embeds`` / ``text_embeds`` or
            ``pooler_output``.
        batch: Paired image-text batch dictionary. Must contain ``image`` and
            ``tokenized_prompt``. May contain ``attention_mask``.
        stage: Training stage ('fit', 'validate', 'test', or 'predict').

    Returns:
        Dictionary with ``embedding`` (pooled image features before
        normalization, for probes and k-NN callbacks), L2-normalized
        ``image_embeds`` and ``text_embeds``, and the SigLIP ``loss`` (in every
        stage except predict).

    Note:
        Under DDP, :class:`~stable_pretraining.losses.SigLIPLoss` gathers text
        features from all ranks, so every rank must run this forward on
        equally sized batches.
    """
    out = {}

    image_embeds = _pooled_embedding(self.vision_model(batch["image"]), "image_embeds")
    out["embedding"] = image_embeds
    out["image_embeds"] = torch.nn.functional.normalize(image_embeds, dim=-1)

    mask = batch.get("attention_mask")
    kwargs = {} if mask is None else {"attention_mask": mask}
    text_embeds = _pooled_embedding(
        self.text_model(batch["tokenized_prompt"], **kwargs), "text_embeds"
    )
    out["text_embeds"] = torch.nn.functional.normalize(text_embeds, dim=-1)

    if stage != "predict":
        out["loss"] = self.siglip_loss(out["image_embeds"], out["text_embeds"])
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=self.training,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    return out


def point_jepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Predict EMA teacher point-patch features from target-free context.

    Args:
        self: Module with Point-JEPA tokenizer, sequencer, encoder, and predictor.
        batch: Dictionary containing ``points`` with shape [B,N,3].
        stage: Lightning stage. ``fit`` and ``validate`` predict masked patches.

    Returns:
        Dictionary with the max- and mean-pooled student ``embedding``, using
        visible context patches during ``fit`` and all patches during evaluation.
        ``fit`` and ``validate`` also return the masked prediction loss.

    Note:
        Introduced in the Point-JEPA paper :cite:`saito2024pointjepa`.

        Target blocks share index locations across the batch and may overlap.
        Each block is predicted separately so its queries cannot attend to
        queries belonging to another target block.
    """
    import torch.nn.functional as F

    tokens, centers = self.tokenizer(batch["points"])
    embedding = None
    if stage != "fit":
        encoded = self.encoder.forward_student(tokens, self.encoder_position(centers))
        embedding = torch.cat([encoded.max(1).values, encoded.mean(1)], dim=-1)
        if stage != "validate":
            return {
                "embedding": embedding,
                "token_embedding": encoded,
                "loss": encoded.new_zeros(()),
            }

    tokens, centers = self.sequencer(tokens, centers)
    mask = self.masking(tokens.shape[1], tokens.device)
    context = self.encoder.forward_student(
        tokens[:, mask.context_idx], self.encoder_position(centers[:, mask.context_idx])
    )
    self.encoder.teacher.eval()
    with torch.no_grad():
        teacher = self.encoder.forward_teacher(
            tokens.detach(), self.encoder_position(centers), normalize=False
        )
        teacher = F.layer_norm(teacher, (teacher.shape[-1],))
        targets = teacher[:, mask.target_idx]
    batch_size, _, length, width = targets.shape
    context_positions = self.predictor_position(centers[:, mask.context_idx])
    predictions = torch.stack(
        [
            self.predictor(
                context=context,
                queries=context.new_zeros(batch_size, length, width),
                query_mask=torch.ones(
                    batch_size, length, dtype=torch.bool, device=tokens.device
                ),
                context_pos=context_positions,
                query_pos=self.predictor_position(centers[:, target_idx]),
            )
            for target_idx in mask.target_idx
        ],
        dim=1,
    )
    loss = F.smooth_l1_loss(predictions, targets, beta=2.0)
    predictor_std = predictions.detach().reshape(-1, width).std(dim=0).mean()
    target_std = targets.detach().reshape(-1, width).std(dim=0).mean()
    if self._trainer is not None:
        self.log(f"{stage}/loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        self.log(
            f"{stage}/predictor_std",
            predictor_std,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/target_std",
            target_std,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    if embedding is None:
        embedding = torch.cat([context.max(1).values, context.mean(1)], dim=-1)
    return {
        "loss": loss,
        "embedding": embedding,
        "predictions": predictions,
        "targets": targets,
        "predictor_std": predictor_std,
        "target_std": target_std,
        "num_context": torch.tensor(mask.context_idx.numel(), device=tokens.device),
    }


def _flip_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    features = self.image_encoder(images).encoded.mean(dim=1)
    return features, F.normalize(self.image_projector(features), dim=-1)


def _flip_text(
    self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None
) -> torch.Tensor:
    kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
    features = self.text_encoder(input_ids=input_ids, **kwargs)
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError(
            "FLIP text_encoder must return pooled features of shape [B, D]"
        )
    return F.normalize(self.text_projector(features), dim=-1)


def _flip_loss(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    # CLIPLoss's existing logit_scale argument is a temperature divisor; the
    # learned log-scale is clamped to [0, log 100] as in the reference code.
    temperature = (-self.logit_scale.clamp(0, math.log(100))).exp()
    return self.clip_loss(image, text, logit_scale=temperature)


def flip(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode image-text pairs with FLIP and a symmetric contrastive loss.

    Args:
        self: Module with ``image_encoder`` (MaskedEncoder), ``text_encoder``
            (returning pooled tensors), ``image_projector``, ``text_projector``,
            a learned scalar ``logit_scale``, and ``clip_loss`` (CLIPLoss).
        batch: Dictionary with ``image`` and/or ``input_ids``, and optional
            ``attention_mask``. Training requires both modalities, paired by row.
        stage: Lightning stage used for logging: ``fit``, ``validate``, ``test``,
            or ``predict``. Masking follows module mode, not this string.

    Returns:
        Dictionary with pooled pre-projection image ``embedding``, normalized
        projected ``image_embedding`` and/or ``text_embedding``, and ``loss``
        when both modalities are present. Single-modality evaluation omits loss.

    Note:
        Call ``eval()`` for unmasked inference. To train on full images, set the
        image encoder's masking ratio to zero and retain training mode. No
        encoding path changes gradient mode. Distributed loss assumes equal
        local batch sizes; evaluation should avoid gathering unpaired captions.
    """
    has_image, has_text = "image" in batch, "input_ids" in batch
    if not (has_image or has_text):
        raise ValueError("FLIP requires 'image' and/or 'input_ids'")
    if self.training and not (has_image and has_text):
        raise ValueError("FLIP training requires paired 'image' and 'input_ids'")
    if (
        has_image
        and has_text
        and batch["image"].shape[0] != batch["input_ids"].shape[0]
    ):
        raise ValueError("FLIP requires equal image and text batch sizes")

    out = {}
    if has_image:
        out["embedding"], out["image_embedding"] = _flip_image(self, batch["image"])
    if has_text:
        out["text_embedding"] = _flip_text(
            self, batch["input_ids"], batch.get("attention_mask")
        )
    if has_image and has_text:
        out["loss"] = _flip_loss(self, out["image_embedding"], out["text_embedding"])
        if (
            self._trainer is not None
            and self.trainer.state.stage is not None
            and stage != "predict"
        ):
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=self.training,
                on_epoch=True,
                batch_size=batch["image"].shape[0],
                sync_dist=True,
            )
    return out


def subjepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode trajectories and predict next latents with Sub-JEPA regularization.

    Args:
        self: Module with backbone, predictor, and subjepa_loss attributes.
        batch: Dict with image [B, T, ...] and action [B, T-1, A] (or T actions).
            Without actions, image is interpreted as independent observations.
        stage: Module stage (fit, validate, test) or train/val aliases.

    Returns:
        Dict with embedding [B, T, D], prediction, target, and loss components.
        Without actions, returns only embedding [B, D].

    Note:
        Targets remain differentiable, as in the authors' released code.
        The predictor must be causal and return one next-state latent per input.
        Evaluation without actions supports ordinary embedding callbacks.
    """
    images = batch["image"]
    if "action" not in batch:
        if stage in ("train", "fit"):
            raise ValueError("Sub-JEPA training requires an action trajectory")
        return {"embedding": self.backbone(images)}
    actions = batch["action"]
    if images.ndim < 3 or images.shape[1] < 2:
        raise ValueError("image must have shape [batch, time >= 2, ...]")
    batch_size, length = images.shape[:2]
    if (
        actions.ndim != 3
        or actions.shape[0] != batch_size
        or actions.shape[1] not in (length - 1, length)
        or actions.shape[-1] < 1
    ):
        raise ValueError("action must have shape [batch, time-1 (or time), action_dim]")
    if hasattr(self, "action_dim") and actions.shape[-1] != self.action_dim:
        raise ValueError("action last dimension must match action_dim")
    embedding = self.backbone(images.flatten(0, 1))
    if embedding.ndim != 2 or embedding.shape != (
        batch_size * length,
        self.subjepa_loss.embed_dim,
    ):
        raise ValueError("backbone must return [batch * time, embed_dim]")
    embedding = embedding.reshape(batch_size, length, -1)
    target = embedding[:, 1:]
    prediction = self.predictor(embedding[:, :-1], actions[:, : length - 1])
    output = self.subjepa_loss(prediction, target, embedding)
    self.log_dict(
        {f"{stage}/{key}": value.detach() for key, value in output.items()},
        on_step=stage in ("train", "fit"),
        on_epoch=True,
        sync_dist=True,
        batch_size=batch_size,
    )
    return {
        **output,
        "embedding": embedding,
        "prediction": prediction,
        "target": target,
    }


def _cmc_bidirectional_loss(
    loss_fn,
    l_proj: torch.Tensor,
    ab_proj: torch.Tensor,
    bank_l: Optional[torch.Tensor] = None,
    bank_ab: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bidirectional InfoNCE between L/ab projections, with optional memory bank.

    Mirrors :class:`~stable_pretraining.losses.CLIPLoss`'s own
    gather-then-cross-entropy computation (so under DDP the in-batch
    candidates still span every rank), but additionally appends
    ``bank_l``/``bank_ab`` — extra negative candidates that are **not**
    gathered across ranks, i.e. a per-rank memory bank — after the gathered
    in-batch block. Appending them after (rather than before) the gathered
    block keeps the positive's target index equal to ``rank * batch + i``,
    exactly as in :class:`CLIPLoss`.

    :param loss_fn: An :class:`InfoNCELoss`-like module exposing ``_compute``
        and ``temperature`` (e.g. :class:`~stable_pretraining.losses.CLIPLoss`).
    :param l_proj: Local L-view projections ``[B, P]``.
    :param ab_proj: Local ab-view projections ``[B, P]``.
    :param bank_l: Extra L negatives from the memory bank ``[K, P]``, or
        ``None``/empty to disable the bank.
    :param bank_ab: Extra ab negatives from the memory bank ``[K, P]``, or
        ``None``/empty to disable the bank.
    """
    batch = l_proj.size(0)
    offset = get_rank() * batch
    targets = offset + torch.arange(batch, device=l_proj.device)

    candidates_ab = torch.cat(all_gather(ab_proj), dim=0)
    candidates_l = torch.cat(all_gather(l_proj), dim=0)

    if bank_ab is not None and bank_ab.numel() > 0:
        candidates_ab = torch.cat(
            [candidates_ab, bank_ab.to(candidates_ab.dtype)], dim=0
        )
    if bank_l is not None and bank_l.numel() > 0:
        candidates_l = torch.cat([candidates_l, bank_l.to(candidates_l.dtype)], dim=0)

    loss_l = loss_fn._compute(anchors=l_proj, candidates=candidates_ab, targets=targets)
    loss_ab = loss_fn._compute(
        anchors=ab_proj, candidates=candidates_l, targets=targets
    )
    return 0.5 * (loss_l + loss_ab)


def _costar_encode(
    encoder: torch.nn.Module,
    pooling: torch.nn.Module,
    history: torch.Tensor,
    static: torch.Tensor,
    mask: torch.Tensor | None,
    endpoints: bool = False,
) -> dict[str, torch.Tensor]:
    """Select endpoints or batch/time-ordered valid prefix representations."""
    from .methods.costar import select_last_valid_representations

    tokens, _ = encoder(history, static, mask)
    representations = pooling(tokens, mask)
    if endpoints:
        return select_last_valid_representations(representations, mask)
    # Boolean indexing visits batch then time, identically for every view/stream.
    return {
        name: value.flatten(0, 1) if mask is None else value[mask]
        for name, value in representations.items()
    }


def _costar_ssl(
    self,
    first_view: torch.Tensor,
    second_view: torch.Tensor,
    static: torch.Tensor,
    mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """COSTAR objective on two augmented histories sharing static inputs and mask.

    Shared by :func:`costar` and :meth:`~stable_pretraining.methods.COSTAR.forward`.
    Does not log and never updates the EMA teacher.
    """
    online_first = _costar_encode(self.encoder, self.pooling, first_view, static, mask)
    online_second = _costar_encode(
        self.encoder, self.pooling, second_view, static, mask
    )
    predictions_first = {
        name: self.predictor(value) for name, value in online_first.items()
    }
    predictions_second = {
        name: self.predictor(value) for name, value in online_second.items()
    }
    with torch.no_grad():
        target_pooling = getattr(self, "momentum_pooling", self.pooling)
        targets_first = _costar_encode(
            self.momentum_encoder, target_pooling, first_view, static, mask
        )
        targets_second = _costar_encode(
            self.momentum_encoder, target_pooling, second_view, static, mask
        )
    losses = self.costar_loss(
        predictions_first, predictions_second, targets_first, targets_second
    )
    lengths = (
        torch.full(
            (first_view.shape[0],),
            first_view.shape[1],
            dtype=torch.long,
            device=first_view.device,
        )
        if mask is None
        else mask.sum(dim=1, dtype=torch.long)
    )
    # Cumulative valid counts locate endpoints without re-encoding.
    embedding = online_first["history"][lengths.cumsum(dim=0) - 1]
    return {
        **losses,
        "embedding": embedding,
        "prediction": torch.cat(
            [predictions_first["history"], predictions_second["history"]]
        ),
        "target": torch.cat([targets_first["history"], targets_second["history"]]),
    }


def costar(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for COSTAR (Meng et al., 2023) on longitudinal histories.

    COSTAR contrasts two augmented views of every valid history prefix with a
    MoCo v3-style online encoder, shared prediction head and EMA target encoder:
    ``L = L_H + mean(L_X, L_A, L_Y)``, each term summing both cross-view
    InfoNCE directions (Eqs. 2-6).

    Args:
        self: Module with ``encoder``, ``momentum_encoder``, ``pooling``,
            ``predictor``, ``augmentation`` and ``costar_loss`` (e.g.
            :class:`~stable_pretraining.methods.COSTAR`).
        batch: ``dynamic_history`` [B, T, X+A+Y] (treatments already shifted),
            ``static_features`` [B, V] and optional boolean right-padded
            ``valid_mask`` [B, T]. An optional ``views`` pair of augmented
            histories bypasses the internal augmentation.
        stage: ``"fit"``/``"train"`` computes the SSL loss; ``"validate"``,
            ``"val"``, ``"test"`` and ``"predict"`` return clean online
            endpoint embeddings with a zero loss.

    Returns:
        Dictionary with ``embedding`` [B, D] (online history endpoint) and
        ``loss``. Training adds ``loss_history``, the component losses,
        ``prediction`` [2N, D] and detached ``target`` [2N, D], where N is the
        number of valid prefixes. Evaluation adds ``embedding_<stream>``.

    Note:
        Negatives are all other valid prefixes of the local batch (including
        other times of the same sequence), as in the official implementation;
        under DDP they stay rank-local. The EMA teacher is updated by
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback`, never here.
    """
    if not isinstance(batch, dict):
        raise TypeError("COSTAR batches must be dictionaries.")
    if stage not in ("fit", "train", "validate", "val", "test", "predict"):
        raise ValueError("Unsupported COSTAR stage.")
    history = batch["dynamic_history"]
    static = batch["static_features"]
    mask = batch.get("valid_mask")
    if stage not in ("fit", "train"):
        representations = _costar_encode(
            self.encoder, self.pooling, history, static, mask, endpoints=True
        )
        return {
            "embedding": representations["history"],
            "loss": representations["history"].new_zeros(()),
            **{f"embedding_{name}": value for name, value in representations.items()},
        }

    if "views" in batch:
        views = batch["views"]
        if not isinstance(views, (tuple, list)) or len(views) != 2:
            raise ValueError("views must be a pair of augmented history tensors.")
        if any(
            not isinstance(view, torch.Tensor) or view.shape != history.shape
            for view in views
        ):
            raise ValueError("Each augmented view must match dynamic_history's shape.")
        first_view, second_view = views
    else:
        first_view = self.augmentation(history, mask)
        second_view = self.augmentation(history, mask)

    out = _costar_ssl(self, first_view, second_view, static, mask)
    if getattr(self, "_trainer", None) is not None:
        batch_size = out["prediction"].shape[0] // 2
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log_dict(
            {
                f"{stage}/{name}": value
                for name, value in out.items()
                if name.startswith("loss_")
            },
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
    return out


def levljepa(
    self, batch: dict[str, Any], stage: str | None = None
) -> dict[str, torch.Tensor]:
    """Encode paired images/captions and apply the LeVLJEPA objective.

    Args:
        self: Module with vision/text encoders, ``vision_pre_proj``,
            ``text_pre_proj``, ``projector_vision``, ``projector_text``, and
            ``levljepa_loss`` (a ``LeVLJEPALoss`` instance).
        batch: Dict containing ``image`` [B, C, H, W], ``input_ids`` [B, L],
            and binary ``attention_mask`` [B, L]. Image-only feature extraction
            is supported outside training.
        stage: ``fit``/``train``, ``validate``/``val``, ``test`` or ``predict``,
            by keyword or positionally. Omitting it raises ``ValueError``.

    Returns:
        A dict preserving input metadata and adding ``embedding`` (raw vision
        features), ``image_embedding``, ``text_embedding``, and directional
        predictions. Paired batches include loss components except in predict.

    Note:
        Text pooling uses the last unmasked position, supporting either padding
        side. The caller is responsible for including an EOS readout token.
        Validation/test compute losses with evaluation-mode heads; predict
        skips the loss and its distributed collectives.
    """
    if stage not in {"fit", "train", "validate", "val", "test", "predict"}:
        raise ValueError(f"Unsupported LeVLJEPA stage: {stage!r}")
    paired = "input_ids" in batch and "attention_mask" in batch
    if ("input_ids" in batch) != ("attention_mask" in batch):
        raise ValueError("input_ids and attention_mask must be supplied together")
    if stage in {"fit", "train"} and not paired:
        raise ValueError("LeVLJEPA training requires paired images and tokenized text")
    result = dict(batch)
    image_raw = self.vision_encoder(batch["image"])
    result["embedding"] = image_raw
    result["image_embedding"] = self.vision_pre_proj(image_raw)
    if not paired:
        return result
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[0] != image_raw.shape[0]:
        raise ValueError(
            "token IDs and mask must have matching [image_batch_size, L] shapes"
        )
    if (
        ids.shape[1] == 0
        or not ((mask == 0) | (mask == 1)).all()
        or not mask.bool().any(dim=1).all()
    ):
        raise ValueError(
            "attention_mask must be binary with at least one unmasked token per row"
        )
    text_output = self.text_encoder(input_ids=ids, attention_mask=mask)
    if isinstance(text_output, torch.Tensor):
        hidden = text_output
    elif isinstance(text_output, dict):
        hidden = text_output["last_hidden_state"]
    else:
        hidden = text_output.last_hidden_state
    if hidden.ndim != 3 or hidden.shape[:2] != ids.shape:
        raise ValueError(
            "text_encoder must return last_hidden_state with shape [B, L, D]"
        )
    positions = torch.arange(mask.shape[1], device=hidden.device).expand_as(mask)
    last = positions.masked_fill(~mask.to(hidden.device).bool(), -1).max(dim=1).values
    text_raw = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    result["text_embedding"] = self.text_pre_proj(text_raw)
    result["image_prediction"] = self.projector_vision(result["image_embedding"])
    result["text_prediction"] = self.projector_text(result["text_embedding"])
    if stage != "predict":
        components = self.levljepa_loss(
            result["image_embedding"],
            result["text_embedding"],
            result["image_prediction"],
            result["text_prediction"],
        )
        result.update(components)
        if getattr(self, "_trainer", None) is not None:
            self.log_dict(
                {f"{stage}/{key}": value.detach() for key, value in components.items()},
                on_step=stage in {"fit", "train"},
                on_epoch=True,
                sync_dist=True,
                batch_size=image_raw.shape[0],
            )
    return result


def _ts2vec_crops(
    x: torch.Tensor, temporal_unit: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sample reference-style contexts sharing an aligned temporal overlap."""
    if x.ndim != 3 or x.shape[0] == 0:
        raise ValueError("series must have shape [B, T, C] with a nonempty batch")
    length = x.shape[1]
    minimum = 2 ** (temporal_unit + 1)
    if length < minimum:
        raise ValueError(
            f"Training requires at least {minimum} timestamps for temporal_unit={temporal_unit}"
        )
    overlap = int(torch.randint(minimum, length + 1, ()).item())
    left = int(torch.randint(length - overlap + 1, ()).item())
    right = left + overlap
    context_left = int(torch.randint(left + 1, ()).item())
    context_right = int(torch.randint(right, length + 1, ()).item())
    offset = torch.randint(
        -context_left, length - context_right + 1, (x.shape[0],), device=x.device
    )
    rows = torch.arange(x.shape[0], device=x.device)[:, None]
    first = offset[:, None] + torch.arange(context_left, right, device=x.device)
    second = offset[:, None] + torch.arange(left, context_right, device=x.device)
    return x[rows, first], x[rows, second], overlap


def ts2vec(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode time series and contrast aligned timestamps across random contexts.

    Args:
        self: Module with ``backbone`` and ``ts2vec_loss``. Evaluation uses
            ``averaged_backbone`` when present; attach ``TS2VecAveraging`` to
            update it when using the composable Module interface.
        batch: ``series`` tensor [B, T, C] and optional ``label`` tensor [B].
        stage: Lightning stage name. Training is controlled by module mode.

    Returns:
        ``timestamp_embedding`` [B, overlap, D] during training or [B, T, D]
        during evaluation; ``embedding`` [B, D] is its temporal maximum.
        Training additionally returns scalar ``loss``. Labels are preserved.

    Note:
        The two views share timestamps but have different surrounding context
        and independently sampled timestamp masks. No projector is used.
        Instance negatives are local to each rank; no embeddings are gathered
        across ranks. DDP synchronizes gradients only, so a larger world size
        does not increase the negative pool for a fixed per-rank batch size.
    """
    x = batch["series"]
    out = {}
    if self.training:
        first, second, overlap = _ts2vec_crops(x, self.ts2vec_loss.temporal_unit)
        z1 = self.backbone(first)[:, -overlap:]
        z2 = self.backbone(second)[:, :overlap]
        out["loss"] = self.ts2vec_loss(z1, z2)
        timestamps = z1
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=x.shape[0],
        )
    else:
        encoder = getattr(self, "averaged_backbone", self.backbone)
        timestamps = encoder(x)
    out["timestamp_embedding"] = timestamps
    out["embedding"] = timestamps.amax(dim=1)
    if "label" in batch:
        out["label"] = batch["label"]
    return out
