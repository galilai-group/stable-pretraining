"""Point-JEPA self-supervised pretraining on XYZ point clouds."""

from dataclasses import dataclass
from functools import partial
import math
from typing import Optional, Union

import torch
from torch import nn
from timm.layers import DropPath
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import FlexibleTransformer, TeacherStudentWrapper
from stable_pretraining.backbone.point_cloud import (
    PointJEPAMasking,
    PointSequencer,
    PointTokenizer,
    PointTokenTransformer,
)
from stable_pretraining.forward import point_jepa as point_jepa_forward


@dataclass
class PointJEPAOutput(ModelOutput):
    """Output from the Point-JEPA forward pass.

    :ivar loss: Smooth-L1 latent prediction loss (0 in eval mode)
    :ivar embedding: Max- and mean-pooled student features [B, 2D]; visible
        context patches in training mode, all patches in eval mode
    :ivar predictions: Predicted target-block features [B, M, T, D] (None in eval)
    :ivar targets: Layer-normalized EMA-teacher features [B, M, T, D] (None in eval)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    predictions: Optional[torch.Tensor] = None
    targets: Optional[torch.Tensor] = None


class _PointJEPAEMA(TeacherStudentWrapper):
    """Reference linear EMA schedule driven by the SPT teacher callback."""

    def __init__(self, student: nn.Module, start: float, end: float) -> None:
        super().__init__(
            student,
            warm_init=False,
            base_ema_coefficient=start,
            final_ema_coefficient=end,
        )
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("ema_total_updates", torch.ones((), dtype=torch.long))

    @torch.no_grad()
    def update_ema_coefficient(self, epoch: int, total_epochs: int) -> None:
        """Use optimizer-update progress instead of the generic epoch cosine."""
        progress = min(self.ema_updates.item() / self.ema_total_updates.item(), 1.0)
        coefficient = self.base_ema_coefficient + progress * (
            self.final_ema_coefficient - self.base_ema_coefficient
        )
        self.ema_coefficient.copy_(coefficient if self.ema_updates.item() else 0.0)

    @torch.no_grad()
    def update_teacher(self) -> None:
        """Reproduce the reference's first update and initialization copies."""
        if not self.training:
            return
        if self.ema_updates.item() < 2:
            self.teacher.load_state_dict(self.student.state_dict())
        super().update_teacher()
        self.ema_updates.add_(1)


def _reference_lr_multiplier(
    step: int,
    *,
    updates_per_epoch: int,
    max_epochs: int,
    warmup_epochs: int,
    base_lr: float,
) -> float:
    """Express the reference's epoch warmup/cosine in SPT update units."""
    epoch = step // updates_per_epoch
    if epoch < warmup_epochs:
        return 1e-5 / base_lr + (1 - 1e-5 / base_lr) * epoch / max(warmup_epochs - 1, 1)
    progress = (epoch - warmup_epochs) / (max_epochs - warmup_epochs)
    return (
        1e-6 / base_lr + (1 - 1e-6 / base_lr) * (1 + math.cos(math.pi * progress)) / 2
    )


class PointJEPA(Module):
    """Point-JEPA: joint-embedding predictive learning for XYZ point clouds.

    Processes batches containing ``points`` tensors of shape [B,N,3]. A shared
    PointNet tokenizer embeds local patches, and a transformer predicts masked
    patch features from an EMA teacher using visible context and XYZ positions.

    Args:
        num_groups: FPS patch centers.
        group_size: Neighbors in each patch.
        embed_dim: Encoder token width.
        encoder_depth: Encoder transformer depth.
        encoder_heads: Encoder attention heads.
        predictor_dim: Predictor hidden width.
        predictor_depth: Predictor transformer depth.
        predictor_heads: Predictor attention heads.
        ema_decay_start: Initial EMA coefficient from the released config.
        ema_decay_end: Final EMA coefficient from the released config.

    Note:
        Use ``TeacherStudentCallback`` in the Trainer to update the EMA teacher.
        The released configuration uses EMA 0.9995 to 0.99999; the paper
        supplement instead describes approximately 0.995 to 1.0.

        The default ``self.optim`` is the released recipe: AdamW (lr 1e-3,
        weight decay 0.05) with a 30-epoch linear warmup from 1e-5 and a cosine
        decay to 1e-6, built in :meth:`configure_optimizers`. Set
        ``model.optim["frequency"] = k`` to accumulate ``k`` microbatches per
        optimizer update, or replace ``model.optim`` (a config with its own
        ``"scheduler"`` is used as given).

    Example:
        ::

            model = PointJEPA()
            model.optim["frequency"] = 8  # 64 x 8 = 512 clouds per update
            trainer = pl.Trainer(callbacks=[spt.TeacherStudentCallback()])
            spt.Manager(trainer=trainer, module=model, data=data)()
            out = model(points)  # [B, N, 3]; PointJEPAOutput
    """

    def __init__(
        self,
        num_groups: int = 64,
        group_size: int = 32,
        embed_dim: int = 384,
        encoder_depth: int = 12,
        encoder_heads: int = 6,
        predictor_dim: int = 192,
        predictor_depth: int = 6,
        predictor_heads: int = 6,
        ema_decay_start: float = 0.9995,
        ema_decay_end: float = 0.99999,
    ) -> None:
        encoder = PointTokenTransformer(embed_dim, encoder_depth, encoder_heads)
        super().__init__(
            tokenizer=PointTokenizer(num_groups, group_size, embed_dim),
            sequencer=PointSequencer(),
            masking=PointJEPAMasking(),
            # use custom EMA scheduling to match official implementation
            encoder=_PointJEPAEMA(encoder, ema_decay_start, ema_decay_end),
            encoder_position=nn.Sequential(
                nn.Linear(3, 128), nn.GELU(), nn.Linear(128, embed_dim)
            ),
            predictor_position=nn.Sequential(
                nn.Linear(3, 128), nn.GELU(), nn.Linear(128, predictor_dim)
            ),
            predictor=FlexibleTransformer(
                input_dim=embed_dim,
                hidden_dim=predictor_dim,
                output_dim=embed_dim,
                num_patches=num_groups,
                depth=predictor_depth,
                num_heads=predictor_heads,
                mlp_ratio=4,
                self_attn=True,
                cross_attn=False,
                use_adaln=False,
                pos_embed_type="none",
                drop_path_rate=0.25,
                attn_drop=0.05,
                proj_drop=0.1,
                zero_init_output=False,
                num_prefix_tokens=0,
                add_mask_token=True,
            ),
            hparams={
                "num_groups": num_groups,
                "group_size": group_size,
                "embed_dim": embed_dim,
                "encoder_depth": encoder_depth,
                "encoder_heads": encoder_heads,
                "predictor_dim": predictor_dim,
                "predictor_depth": predictor_depth,
                "predictor_heads": predictor_heads,
                "ema_decay_start": ema_decay_start,
                "ema_decay_end": ema_decay_end,
            },
        )
        # Released recipe; configure_optimizers adds the reference schedule.
        self.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.05}}
        # The reference predictor uses constant drop path and a zero mask token.
        nn.init.zeros_(self.predictor.mask_token)
        for block in self.predictor.blocks:
            block.drop_path1 = DropPath(0.25)
            block.drop_path2 = DropPath(0.25)

    def forward(
        self,
        points: Union[torch.Tensor, dict],
        stage: Optional[str] = None,
    ) -> Union[PointJEPAOutput, dict]:
        """Run Point-JEPA on XYZ clouds, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``),
        the way :class:`~stable_pretraining.Module` steps and callbacks call
        it, it runs :func:`~stable_pretraining.forward.point_jepa` on the
        batch dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on a ``[B, N, 3]`` tensor,
        it returns a ``PointJEPAOutput``: the masked latent-prediction loss in
        training mode, or only the all-patch embedding (loss zero) in eval mode.
        """
        if isinstance(points, dict):
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return point_jepa_forward(self, points, stage)

        out = point_jepa_forward(
            self, {"points": points}, "fit" if self.training else "test"
        )
        return PointJEPAOutput(
            loss=out["loss"],
            embedding=out["embedding"],
            predictions=out.get("predictions"),
            targets=out.get("targets"),
        )

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list[dict]]:
        """Use reference linear EMA and epoch warmup/cosine through SPT.

        Returns:
            SPT optimizer and scheduler configurations.
        """
        optim = self.optim if isinstance(self.optim, dict) else {}
        frequency = int(optim.get("frequency", 1))
        steps = self.trainer.max_steps
        if steps < 1:
            steps = math.ceil(self.trainer.estimated_stepping_batches / frequency)
        self.encoder.ema_total_updates.fill_(steps)
        optimizer = optim.get("optimizer")
        if (
            "scheduler" in optim
            or not isinstance(optimizer, dict)
            or "lr" not in optimizer
        ):
            return super().configure_optimizers()
        epochs = self.trainer.max_epochs
        updates_per_epoch = 1 if self.trainer.max_steps > 0 else max(1, steps // epochs)
        if self.trainer.max_steps > 0:
            epochs = steps
        warmup_budget = round(epochs * 30 / 500) if self.trainer.max_steps > 0 else 30
        warmup_epochs = 0 if epochs == 1 else max(1, min(epochs - 1, warmup_budget))
        self.optim = {
            **optim,
            "scheduler": partial(
                torch.optim.lr_scheduler.LambdaLR,
                lr_lambda=partial(
                    _reference_lr_multiplier,
                    updates_per_epoch=updates_per_epoch,
                    max_epochs=epochs,
                    warmup_epochs=warmup_epochs,
                    base_lr=optimizer["lr"],
                ),
            ),
        }
        try:
            return super().configure_optimizers()
        finally:
            self.optim = optim
