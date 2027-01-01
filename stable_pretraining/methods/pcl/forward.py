"""PCL forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.utils import all_gather, get_world_size

from .loss import select_prototypes

__all__ = ["pcl"]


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
