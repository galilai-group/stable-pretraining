"""ReSSL: Relational Self-Supervised Learning.

Student-teacher self-supervised learning with relational distributions over
a memory queue of teacher projections.

Reference:
    Zheng et al., "ReSSL: Relational Self-Supervised Learning with
    Weak Augmentation," NeurIPS 2021.
"""

from typing import Any, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining import Module
from stable_pretraining.backbone.ressl import ReSSLTeacherStudentWrapper
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import ressl
from stable_pretraining.losses import ReSSLLoss


class ReSSL(Module):
    """Relational Self-Supervised Learning with an EMA teacher and memory queue.

    The student learns to match the teacher's similarity distribution over
    stored teacher projections. The teacher processes weak augmentations,
    while the student processes strong augmentations.

    Teacher parameters are updated separately through EMA, for example
    by TeacherStudentCallback.

    Args:
        encoder_name: Timm backbone name or instantiated PyTorch backbone.
        encoder_dim: Backbone feature dimension. Inferred from num_features
            when available.
        temperature_teacher: Teacher similarity-distribution temperature.
        temperature_student: Student similarity-distribution temperature.
        queue_size: Number of teacher projections retained in the queue.
        ema_decay_start: Initial teacher EMA momentum.
        ema_decay_end: Final teacher EMA momentum.
        pretrained: Whether to use pretrained weights for a named backbone.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet18",
        encoder_dim: int | None = None,
        temperature_teacher: float = 0.05,
        temperature_student: float = 0.1,
        queue_size: int = 256,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        pretrained: bool = False,
    ):
        super().__init__()

        if queue_size <= 0:
            raise ValueError("queue_size must be positive")

        if isinstance(encoder_name, str):
            import timm

            base = timm.create_model(
                encoder_name,
                num_classes=0,
                pretrained=pretrained,
            )
        else:
            base = encoder_name

        if encoder_dim is None:
            encoder_dim = getattr(base, "num_features", None)

        if not isinstance(encoder_dim, int) or encoder_dim <= 0:
            raise ValueError(
                "encoder_dim must be a positive integer. Provide it "
                "explicitly if the backbone has no num_features attribute."
            )

        self.temperature_teacher = temperature_teacher
        self.temperature_student = temperature_student

        self.backbone = ReSSLTeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.projection_head = ReSSLTeacherStudentWrapper(
            nn.Sequential(
                nn.Linear(encoder_dim, 4096),
                nn.ReLU(),
                nn.Linear(4096, 512),
            ),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        # Initialize the queue with normalized random teacher keys.
        self.queue = UnsortedQueue(max_length=queue_size, shape=512)
        with torch.no_grad():
            initial_keys = F.normalize(
                torch.randn(queue_size, 512),
                dim=-1,
            )
            self.queue.append(initial_keys)

        self.ressl_loss = ReSSLLoss(
            temperature_student=temperature_student,
            temperature_teacher=temperature_teacher,
        )

    @property
    def projector(self) -> ReSSLTeacherStudentWrapper:
        """Expose the projection head to the shared forward function."""
        return self.projection_head

    def forward(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
        """Return student embeddings and the ReSSL loss during training.

        Args:
            batch: A single image batch or two views ordered weak then strong.
            stage: Stage name supplied by the training loop.

        Returns:
            A dictionary with embeddings and, during two-view training, loss.
        """
        return ressl(self, batch, stage)
