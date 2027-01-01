"""Forward functions for self-supervised learning methods.

A forward function defines the training logic of a method. Pass one to
:class:`stable_pretraining.Module`, in Python or in a YAML config.

Every method's forward function lives in its own folder,
``stable_pretraining/methods/<name>/forward.py``, next to the method's class,
loss and docs. All of them stay reachable here, e.g.
``stable_pretraining.forward.simclr``, through the lazy module
``__getattr__`` below. ``supervised`` is defined in this module. The complete,
generated catalog of methods and their forward functions is in ``METHODS.md``.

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

from typing import Any

import torch

# Re-exported for backward compatibility: these names were importable from
# this module before the methods moved into their own folders.
from .callbacks.queue import find_or_create_queue_callback, OnlineQueue  # noqa: F401
from .utils import all_gather, get_rank, get_world_size  # noqa: F401
from .methods._common import _get_views_by_prefix, _get_views_list  # noqa: F401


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


# ---------------------------------------------------------------------------
# Forward functions of methods that live in their own folder
# (``stable_pretraining/methods/<name>/forward.py``) resolve lazily here, so
# ``stable_pretraining.forward.<fn>`` keeps working for every method.
# ---------------------------------------------------------------------------


def __getattr__(name: str):
    from .methods import _registry

    package = _registry.names_from("forward").get(name)
    if package is None:
        # Helpers that moved into a method folder (``_compat.MOVED_NAMES``).
        from ._compat import moved_names_getattr

        return moved_names_getattr(__name__)(name)
    value = getattr(_registry.import_package(package), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    from .methods import _registry

    return sorted(set(globals()) | set(_registry.names_from("forward")))
