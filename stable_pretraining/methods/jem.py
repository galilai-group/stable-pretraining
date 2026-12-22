"""JEM: patch-level self-distillation across views that share one patch grid.

A student ViT without class token sees masked crops of an image; an EMA
teacher sees another crop of the same image, cut on the same patch grid. On
the patches the two crops share, the student's categorical distribution of
each patch is pulled to the teacher's, at several depths of the encoder. Two
regularizers on the student prevent collapse, with no centering, Sinkhorn-Knopp
or KoLeo: an entropy term over the batch, and a term that keeps the
patch-to-patch similarities of earlier teacher layers.

References:
    Seitzer et al. "Scalable Patch-Level Self-Supervised Learning." 2026.
    https://arxiv.org/abs/2610.10013

Example::

    import stable_pretraining as spt
    from stable_pretraining.data import transforms

    views = transforms.AlignedMultiCrop(
        {"teacher": 224, "global": 224, **{f"local_{i}": 96 for i in range(4)}},
        transform=transforms.ToImage(**spt.data.static.ImageNet),
    )
    model = spt.JEM("vit_small_patch16_dinov3")
    # trainer and data (a dataset with ``transform=views``) as for any method
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from torch import nn
from transformers.utils import ModelOutput

from ..backbone import MLP, L2Norm, TeacherStudentWrapper, from_timm
from ..callbacks import TeacherStudentCallback
from ..forward import jem as jem_forward
from ..losses import JEMLoss
from ..module import Module


@dataclass
class JEMOutput(ModelOutput):
    """Output of the :class:`JEM` tensor API.

    :ivar loss: JEM objective (0 in eval mode)
    :ivar embedding: Mean of the teacher's final patches of ``view1``, ``[B, D]``
    :ivar projection: Always ``None``: JEM has no single projection, its
        category distributions are per patch and per layer
    :ivar alignment_loss: Alignment term (None in eval mode)
    :ivar global_loss: Global regularizer (None in eval mode)
    :ivar structure_loss: Structural regularizer (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    alignment_loss: Optional[torch.Tensor] = None
    global_loss: Optional[torch.Tensor] = None
    structure_loss: Optional[torch.Tensor] = None


class JEM(Module):
    """JEM: patch-wise alignment with global and structural regularization.

    Trains on the views of :class:`~stable_pretraining.data.transforms.AlignedMultiCrop`
    through :func:`~stable_pretraining.forward.jem`. The embedding given to
    callbacks is the mean of the teacher's final patches.

    :param encoder_name: timm model name, built without class token, or an
        initialized timm ``VisionTransformer`` or ``Eva`` made with
        ``dynamic_img_size=True`` and ``class_token=False``. The default is
        the paper's encoder: DINOv3's ViT with four registers and axial RoPE.
    :param projector_dims: Widths of the head MLPs: the hidden layers, then the
        bottleneck before the category logits (default ``(2048, 2048, 256)``,
        the paper's ViT-L heads). The structural heads share the hidden widths
        and end at ``structure_dim``.
    :param num_categories: Size K of the categorical distributions.
    :param target_layers: Blocks whose patches are aligned, the last block
        last. Default: a third, two thirds and the whole depth.
    :param structure_layers: Teacher layers whose patch similarities the final
        student patches keep; 0 is the patch embedding. Default: 0 and the
        target layers but the last.
    :param structure_dim: Output width of the structural heads.
    :param temperature: Softmax temperature of student and teacher.
    :param masked_weight: Alignment weight on patches masked for the student.
    :param visible_weight: Alignment weight on patches the student sees.
    :param mask_probability: Share of the student views that is masked.
    :param global_mask_ratio: Share of patches masked, in blocks, in a student
        view of the teacher's size.
    :param local_mask_ratio: Share of patches masked, at random, in a smaller view.
    :param global_weight: Weight of the global regularizer after warm-up from 1.
    :param structure_weight: Weight of the structural regularizer after warm-up
        from 0, and at the end of training.
    :param warmup_fraction: Share of the training steps the warm-ups take.
    :param ema_decay_start: Teacher EMA coefficient at the start of training.
    :param ema_decay_end: Teacher EMA coefficient at the end (cosine schedule).
    :param drop_path_rate: Stochastic depth of the student encoder built from
        a name. The teacher never drops paths.
    :param low_resolution: Passed to :func:`~stable_pretraining.backbone.from_timm`.
    :param pretrained: Load timm's pretrained weights into an encoder built from
        a name; the class token of the checkpoint is left out.

    Note:
        Defaults follow the paper's ViT-L recipe where they do not depend on
        the model size; ``model.optim`` defaults to AdamW with linear warm-up
        and cosine decay. Under DDP the batch statistics of the global
        regularizer are gathered across GPUs; the other terms are per GPU (see
        ``JEMLoss``).

    Example::

        model = JEM("vit_small_patch16_224")
        out = model(view1, view2)  # JEMOutput; view2 shares view1's patch grid
        out.loss.backward()

        model.eval()
        features = model(view1).embedding  # [B, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_dinov3",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        num_categories: int = 4096,
        target_layers: Optional[Sequence[int]] = None,
        structure_layers: Optional[Sequence[int]] = None,
        structure_dim: int = 1024,
        temperature: float = 0.1,
        masked_weight: float = 0.8,
        visible_weight: float = 0.2,
        mask_probability: float = 0.8,
        global_mask_ratio: float = 0.65,
        local_mask_ratio: float = 0.5,
        global_weight: float = 0.1,
        structure_weight: tuple[float, float] = (0.05, 1.0),
        warmup_fraction: float = 0.025,
        ema_decay_start: float = 0.992,
        ema_decay_end: float = 1.0,
        drop_path_rate: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        hparams = {
            name: value
            for name, value in locals().items()
            if isinstance(value, (str, int, float, tuple, list))
        }
        super().__init__(hparams=hparams)

        if isinstance(encoder_name, str):
            encoder = from_timm(
                encoder_name,
                low_resolution=low_resolution,
                pretrained=pretrained,
                pretrained_strict=False,
                num_classes=0,
                class_token=False,
                global_pool="",
                dynamic_img_size=True,
                drop_path_rate=drop_path_rate,
            )
        else:
            encoder = encoder_name
        depth = len(encoder.blocks)
        if target_layers is None:
            target_layers = (depth // 3, 2 * depth // 3, depth)
        if structure_layers is None:
            structure_layers = (0, *target_layers[:-1])
        if target_layers[-1] != depth:
            raise ValueError(
                f"target_layers must end with the last block ({depth}), got {target_layers}"
            )
        if len(projector_dims) < 1:
            raise ValueError("projector_dims needs at least the bottleneck width")
        *hidden, bottleneck = projector_dims
        early = len(target_layers) - 1
        self.embed_dim: int = encoder.embed_dim

        def wrap(student: nn.Module) -> TeacherStudentWrapper:
            return TeacherStudentWrapper(
                student,
                base_ema_coefficient=ema_decay_start,
                final_ema_coefficient=ema_decay_end,
            )

        self.backbone = wrap(encoder)
        # The teacher gives the targets: no stochastic depth, as in DINOv3.
        for module in self.backbone.teacher.modules():
            if hasattr(module, "drop_prob"):
                module.drop_prob = 0.0
        self.projector = wrap(
            nn.ModuleList(
                nn.Sequential(
                    MLP(
                        self.embed_dim, [*hidden, bottleneck], activation_layer=nn.GELU
                    ),
                    L2Norm(),
                    nn.Linear(bottleneck, num_categories, bias=False),
                )
                for _ in target_layers
            )
        )
        self.structure_projector = nn.ModuleList(
            MLP(self.embed_dim, [*hidden, structure_dim], activation_layer=nn.GELU)
            for _ in structure_layers
        )
        self.jem_loss = JEMLoss(temperature, masked_weight, visible_weight)
        self.global_mask_ratio = global_mask_ratio
        self.local_mask_ratio = local_mask_ratio
        self.mask_probability = mask_probability
        self.target_layers = tuple(target_layers)
        self.layer_weights = (*(0.5 / early for _ in range(early)), 1.0)
        self.structure_layers = tuple(structure_layers)
        self.global_weight = global_weight
        self.structure_weight = tuple(structure_weight)
        self.warmup_fraction = warmup_fraction
        self.mask_token = nn.Parameter(torch.zeros(self.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.optim = {
            "optimizer": {
                "type": "AdamW",
                "lr": 5e-4,
                "weight_decay": 0.04,
                "betas": (0.9, 0.999),
            },
            "scheduler": {"type": "LinearWarmupCosineAnnealing"},
        }

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[JEMOutput, dict]:
        """Run JEM on a batch dict with a stage, or on image tensors.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.jem` on the batch dict
        (the views of ``AlignedMultiCrop``) and returns its output dict, so the
        class trains with :class:`~stable_pretraining.Manager`.

        Called on image tensors, ``view1`` is the teacher view and ``view2`` the
        student view, whose top left patch lies on ``view1``'s top left patch
        (the paper's masked-prediction special case when both have one size).
        With ``view2=None`` it only embeds ``view1`` with the teacher.
        """
        if isinstance(view1, dict):
            # OnlineProbe and other callbacks pass the stage positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return jem_forward(self, view1, stage)

        if view2 is None:
            embedding = jem_forward(self, {"image": view1}, stage or "predict")[
                "embedding"
            ]
            return JEMOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        def on_grid(images: torch.Tensor) -> dict:
            offset = torch.zeros(len(images), 2, dtype=torch.long, device=images.device)
            return {"image": images, "offset": offset}

        out = jem_forward(
            self, {"teacher": on_grid(view1), "student": on_grid(view2)}, stage or "fit"
        )
        return JEMOutput(
            loss=out["loss"],
            embedding=out["embedding"],
            alignment_loss=out["alignment_loss"],
            global_loss=out["global_loss"],
            structure_loss=out["structure_loss"],
        )

    def configure_callbacks(self) -> list:
        """The callback that updates the EMA teacher after each optimizer step."""
        return [TeacherStudentCallback()]
