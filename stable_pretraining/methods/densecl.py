"""DenseCL: Dense Contrastive Learning.

MoCo v2-style global contrastive learning combined with a dense, per-location
contrastive loss: every location of the online dense projection is pulled
towards the momentum dense projection at its best-matching location in the
other view (matched by cosine similarity of the backbone features) and pushed
away from a queue of pooled dense keys.

References:
    Wang, Zhang, Shen, Kong, Li. "Dense Contrastive Learning for
    Self-Supervised Visual Pre-Training." CVPR 2021.
    https://arxiv.org/abs/2011.09157
"""

import copy
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.callbacks.queues import OrderedQueue
from stable_pretraining.forward import densecl as densecl_forward
from stable_pretraining.losses import DenseCLLoss


@dataclass
class DenseCLOutput(ModelOutput):
    """Output of the :class:`DenseCL` SSL method.

    :ivar loss: DenseCL loss (0 when only ``view1`` is given)
    :ivar embedding: Pooled online backbone features [B, D] for one view,
        [2B, D] for two views
    :ivar projection: Online global projections [2B, P] (None for one view)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class _SpatialEncoder(nn.Module):
    """Return a timm model's last feature map as ``[B, C, H, W]``.

    CNNs already return ``[B, C, H, W]`` from ``forward_features``. For ViTs,
    the prefix (class/register) tokens are dropped and the patch tokens are
    folded back onto the patch grid.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model.forward_features(x)
        if features.ndim == 4:
            return features
        patches = features[:, getattr(self.model, "num_prefix_tokens", 0) :]
        grid_h = x.shape[-2] // self.model.patch_embed.patch_size[0]
        grid_w = patches.shape[1] // grid_h
        return patches.transpose(1, 2).reshape(
            patches.shape[0], patches.shape[2], grid_h, grid_w
        )


def _pool(feature_map: torch.Tensor) -> torch.Tensor:
    return feature_map.mean(dim=(-2, -1))


class DenseCL(Module):
    """DenseCL with momentum encoders and global/dense key queues.

    The key encoder is a momentum (EMA) copy of the backbone and both
    projection heads; it is updated in every training forward and keeps its
    own BatchNorm statistics. Unlike the official implementation, the loss is
    symmetrized over the two views, both views' keys are enqueued, and while
    the queues are empty (first step) the other images of the local batch are
    used as negatives instead of a randomly initialized queue. Under DDP,
    keys are all-gathered before they are enqueued, so the queues are
    identical on every rank.

    The paper's ImageNet recipe uses ``encoder_name="resnet50"`` with
    ``projector_dims=(2048, 128)``; for CIFAR-10 use ``"resnet18"`` with
    ``low_resolution=True`` and ``projector_dims=(512, 128)``.

    :param encoder_name: timm model name or pre-built ``nn.Module``
        (default ``"resnet50"``, as in the paper). A timm
        model's last feature map is used (patch-token grid for ViTs); a
        pre-built module must return spatial feature maps ``[B, C, H, W]``.
    :param projector_dims: ``(hidden, output)`` of the global MLP head and of
        the dense 1x1-conv head (default ``(2048, 128)``, as in the paper).
    :param temperature: InfoNCE temperature (default 0.2).
    :param dense_loss_weight: Weight ``lambda`` of the dense loss; the loss
        is ``(1 - lambda) * global + lambda * dense`` (default 0.5).
    :param momentum: EMA coefficient of the key encoder (default 0.999).
    :param queue_length: Size of each key queue (default 65536).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example:
        ::

            model = DenseCL("resnet18", projector_dims=(512, 128), low_resolution=True)
            # Default: AdamW(lr=1e-3, weight_decay=1e-4); override if needed.
            model.optim = {"optimizer": {"type": "SGD", "lr": 0.03, "momentum": 0.9}}
            spt.Manager(trainer=trainer, module=model, data=data)()
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet50",
        projector_dims: Sequence[int] = (2048, 128),
        temperature: float = 0.2,
        dense_loss_weight: float = 0.5,
        momentum: float = 0.999,
        queue_length: int = 65536,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if queue_length < 0:
            raise ValueError(f"queue_length must be non-negative, got {queue_length}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")

        if isinstance(encoder_name, str):
            self.backbone = _SpatialEncoder(
                from_timm(
                    encoder_name,
                    num_classes=0,
                    low_resolution=low_resolution,
                    pretrained=pretrained,
                )
            )
        else:
            self.backbone = encoder_name

        # Detect the feature-map channels in eval mode, so the dummy pass does
        # not touch BatchNorm statistics (or need a minimum batch size).
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[1]
        self.backbone.train(was_training)
        self.embed_dim = embed_dim

        proj_hidden, proj_out = projector_dims
        self.global_projector = nn.Sequential(
            nn.Linear(embed_dim, proj_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(proj_hidden, proj_out),
        )
        self.local_projector = nn.Sequential(
            nn.Conv2d(embed_dim, proj_hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(proj_hidden, proj_out, kernel_size=1),
        )

        # Key encoder: momentum copies of the complete online encoder.
        self.momentum_backbone = copy.deepcopy(self.backbone)
        self.momentum_global_projector = copy.deepcopy(self.global_projector)
        self.momentum_local_projector = copy.deepcopy(self.local_projector)
        for target in self._target_modules():
            target.requires_grad_(False)

        self.densecl_loss = DenseCLLoss(
            temperature=temperature, dense_loss_weight=dense_loss_weight
        )
        self.momentum = momentum
        self.queue_length = queue_length

        # Default optimizer (the PR's recipe); override with ``model.optim``.
        # No scheduler is set, so Module's default cosine schedule applies.
        self.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}}

        # Registered here (not by callbacks) so the queues are part of the
        # state dict and restored on resume. The ``densecl`` forward function
        # finds them under these names.
        self.callbacks_modules["densecl_global_queue"] = OrderedQueue(
            queue_length, shape=(proj_out,), dtype=torch.float32
        )
        self.callbacks_modules["densecl_dense_queue"] = OrderedQueue(
            queue_length, shape=(proj_out,), dtype=torch.float32
        )

    def _online_modules(self):
        return (self.backbone, self.global_projector, self.local_projector)

    def _target_modules(self):
        return (
            self.momentum_backbone,
            self.momentum_global_projector,
            self.momentum_local_projector,
        )

    @torch.no_grad()
    def _momentum_update(self) -> None:
        for online, target in zip(self._online_modules(), self._target_modules()):
            for p_online, p_target in zip(online.parameters(), target.parameters()):
                p_target.mul_(self.momentum).add_(p_online, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _momentum_maps(self, image: torch.Tensor) -> torch.Tensor:
        # Shuffle before the key encoder and unshuffle after: this only
        # matters for split/shuffle BatchNorm backbones (as in the benchmark).
        permutation = torch.randperm(image.shape[0], device=image.device)
        maps = self.momentum_backbone(image[permutation])
        return maps[torch.argsort(permutation)]

    @staticmethod
    def _queue_or_none(queue: OrderedQueue, device) -> Optional[torch.Tensor]:
        stored = queue.get()
        return stored.to(device) if len(stored) > 0 else None

    @staticmethod
    def _gather(tensor: torch.Tensor) -> torch.Tensor:
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return tensor
        gathered = [
            torch.empty_like(tensor) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[DenseCLOutput, dict]:
        """Run DenseCL on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.densecl` on the batch
        dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns a :class:`DenseCLOutput`; with ``view2=None`` it only embeds
        ``view1``. The key encoder and the queues are only updated in
        training mode.

        :param view1: First view [B, C, H, W], or a batch dict.
        :param view2: Second view [B, C, H, W]; ``None`` to only embed view1.
        :param stage: Stage name, required with a batch dict (may also be
            passed positionally as ``view2``).
        :return: :class:`DenseCLOutput`, or the forward function's dict.
        """
        if isinstance(view1, dict):
            # OnlineProbe calls forward(batch, stage) positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return densecl_forward(self, view1, stage)

        if view2 is None:
            embedding = _pool(self.backbone(view1))
            return DenseCLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        # Online (query) encoder on both views.
        q_maps = [self.backbone(view1), self.backbone(view2)]
        q = [self.global_projector(_pool(m)) for m in q_maps]
        r = [self.local_projector(m) for m in q_maps]

        # Momentum (key) encoder; queries of view1 pair with keys of view2.
        with torch.no_grad():
            if self.training:
                self._momentum_update()
            maps_2 = self._momentum_maps(view2)
            maps_1 = self._momentum_maps(view1)
            k_maps = [maps_2, maps_1]
            k = [self.momentum_global_projector(_pool(m)) for m in k_maps]
            t = [self.momentum_local_projector(m) for m in k_maps]

        # Negatives: keys of previous steps (read before this step's keys).
        global_queue = self.callbacks_modules["densecl_global_queue"]
        dense_queue = self.callbacks_modules["densecl_dense_queue"]
        queue_global = self._queue_or_none(global_queue, k[0].device)
        queue_dense = self._queue_or_none(dense_queue, t[0].device)

        loss = 0.5 * sum(
            self.densecl_loss(
                q[i],
                k[i],
                r[i],
                t[i],
                q_maps[i],
                k_maps[i],
                queue_global=queue_global,
                queue_dense=queue_dense,
            )
            for i in range(2)
        )

        if self.training:
            with torch.no_grad():
                global_queue.append(self._gather(torch.cat(k, dim=0)))
                dense_queue.append(
                    self._gather(torch.cat([_pool(m) for m in t], dim=0))
                )

        return DenseCLOutput(
            loss=loss,
            embedding=torch.cat([_pool(m) for m in q_maps], dim=0).detach(),
            projection=torch.cat(q, dim=0),
        )
