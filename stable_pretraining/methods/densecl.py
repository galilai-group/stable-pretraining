"""Dense Contrastive Learning (DenseCL) method."""

import copy

import torch
import torch.nn as nn

from stable_pretraining.module import Module
from stable_pretraining.forward import densecl
from stable_pretraining.losses.densecl_loss import DenseCLLoss
from stable_pretraining.callbacks.queues import OrderedQueue


class DenseCL(Module):
    """DenseCL with momentum encoders and global/dense feature queues.

    The backbone must return spatial feature maps shaped [B, C, H, W].
    The momentum encoder includes the backbone and both projection heads.

    Args:
        backbone: Online convolutional backbone.
        feature_dim: Number of backbone output channels.
        projection_dim: Dimension of projected global and local features.
        temperature: Contrastive loss temperature.
        dense_loss_weight: Weight assigned to the dense contrastive loss.
        learning_rate: Optimizer learning rate.
        momentum: EMA momentum coefficient for target networks.
        weight_decay: Optimizer weight decay.
        queue_size: Number of historical projected keys retained per queue.

    The momentum backbone maintains its own BatchNorm running statistics.
    Its parameters are updated using EMA, but its BatchNorm buffers are not
    copied from the online backbone.

    Under DDP, keys from all ranks are gathered before being added to the
    queues. During queue warm-up, negatives come from each rank's local
    batch; afterward, historical negatives are identical across ranks.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        projection_dim: int = 128,
        temperature: float = 0.2,
        dense_loss_weight: float = 0.5,
        learning_rate: float = 1e-3,
        momentum: float = 0.999,
        weight_decay: float = 1e-4,
        queue_size: int = 4096,
    ) -> None:
        super().__init__()

        if queue_size < 0:
            raise ValueError(f"queue_size must be non-negative, got {queue_size}")

        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")

        self.backbone = backbone

        self.global_projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim),
        )

        self.local_projector = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, projection_dim, kernel_size=1),
        )

        # Target encoder: momentum copies of the complete online encoder.
        self.momentum_backbone = copy.deepcopy(self.backbone)

        self.momentum_global_projector = copy.deepcopy(self.global_projector)

        self.momentum_local_projector = copy.deepcopy(self.local_projector)

        # Target networks never receive gradients.
        for target in (
            self.momentum_backbone,
            self.momentum_global_projector,
            self.momentum_local_projector,
        ):
            target.requires_grad_(False)

        self.densecl_loss = DenseCLLoss(
            temperature=temperature,
            dense_loss_weight=dense_loss_weight,
        )

        self.momentum = momentum
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.queue_size = queue_size

        # Register queues before Trainer.fit() so their buffers are part
        # of the model state and can be restored when resuming.
        self.callbacks_modules["densecl_global_queue"] = OrderedQueue(
            queue_size,
            shape=(projection_dim,),
            dtype=torch.float32,
        )

        self.callbacks_modules["densecl_dense_queue"] = OrderedQueue(
            queue_size,
            shape=(projection_dim,),
            dtype=torch.float32,
        )

        self.optim = {
            "optimizer": {
                "type": "AdamW",
                "lr": self.learning_rate,
                "weight_decay": self.weight_decay,
            }
        }

        # Set the target networks' initial modes consistently.
        self.train(self.training)

    def train(self, mode: bool = True):
        """Set online and momentum network modes.

        During training, the momentum backbone must remain in train mode
        so its BatchNorm layers update their own running statistics.

        During validation/evaluation, both online and momentum networks
        use evaluation mode.
        """
        super().train(mode)

        # Unlike the previous implementation, do not force the momentum
        # backbone into eval mode during training.
        self.momentum_backbone.train(mode)
        self.momentum_global_projector.train(mode)
        self.momentum_local_projector.train(mode)

        # Keep target parameters frozen regardless of mode.
        for target in (
            self.momentum_backbone,
            self.momentum_global_projector,
            self.momentum_local_projector,
        ):
            target.requires_grad_(False)

        return self

    def forward(self, batch: dict, stage: str = "fit") -> dict:
        """Compute DenseCL embeddings and, during training, its loss."""
        return densecl(self, batch, stage)
