"""All4One forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["all4one"]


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
        embeddings = _embed_views(
            self.backbone.forward_student, [view["image"] for view in views]
        )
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
    embeddings = _embed_views(self.backbone.forward_student, images)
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
