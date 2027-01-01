"""DenseCL forward function."""

from typing import Any

import torch

from stable_pretraining.callbacks.queue import find_or_create_queue_callback
from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["densecl"]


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
    q_maps = _embed_views(self.backbone, images)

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
