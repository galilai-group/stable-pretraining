"""SimDINOv2 ViT-S/16 on ImageNet-10 (Imagenette). 200 epochs, no W&B.

Follows the ``RESULTS.md`` sweep (200 epochs, multi-crop 2x224 + 6x96, AdamW)
with a default batch of 64. The official SimDINOv2 configs use 32-128 samples
per GPU (64 for ViT-B/16) and compute the coding rate per GPU
(``reduce_cov=False``), so 64 is within the official range.

The learning rate follows the linear scaling rule from the sweep's 5e-4 at
batch 128: ``lr = 5e-4 * global_batch / 128``, i.e. 2.5e-4 at batch 64.
``BATCH_SIZE`` is per GPU, so the global batch is ``BATCH_SIZE x n_gpus``.

Memory: gradient checkpointing on the student (``GRAD_CKPT=1``, the default)
recomputes activations in the backward pass instead of storing them. Results are
unchanged; steps are ~20% slower. Measured peaks (16-mixed, model + optimizer,
excluding the online probes): batch 64 uses 7.2 GiB without checkpointing, which
runs out of memory on an 8 GB GPU once the probes are added, and 1.8 GiB with it.
Batch 128 uses 3.1 GiB with it, which is enough to match the sweep's batch size
on an 8 GB GPU.

Environment overrides: ``BATCH_SIZE`` (64), ``MAX_EPOCHS`` (200),
``NUM_WORKERS`` (8), ``GRAD_CKPT`` (1).
"""

import os
from pathlib import Path
import sys

import torch
import torchvision.datasets as dset

sys.path.append(str(Path(__file__).parent))
from multicrop import (
    _global_t,
    _local_t,
    attach_forward_and_optim,
    standard_callbacks,
    standard_trainer,
    val_transform,
)
from utils import get_data_dir

import stable_pretraining as spt
from stable_pretraining.data import transforms
from stable_pretraining.methods.simdinov2 import SimDINOv2

# The sweep's DINO-family learning rate, defined at this global batch size.
BASE_LR = 5e-4
BASE_BATCH = 128


def make_simdinov2_data(
    batch_size: int = 64, num_workers: int = 8, n_global: int = 2, n_local: int = 6
):
    data_dir = str(get_data_dir("imagenet10"))
    train_t = transforms.MultiViewTransform(
        {
            **{f"global_{i}": _global_t() for i in range(n_global)},
            **{f"local_{i}": _local_t() for i in range(n_local)},
        }
    )
    train_ds = spt.data.FromTorchDataset(
        dset.Imagenette(data_dir, split="train", size="320px", download=True),
        names=["image", "label"],
        transform=train_t,
        add_sample_idx=False,
    )
    val_ds = spt.data.FromTorchDataset(
        dset.Imagenette(data_dir, split="val", size="320px", download=True),
        names=["image", "label"],
        transform=val_transform(),
        add_sample_idx=False,
    )

    return spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            dataset=train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=True,
            persistent_workers=num_workers > 0,
            shuffle=True,
        ),
        val=torch.utils.data.DataLoader(
            dataset=val_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        ),
    )


def main():
    batch_size = int(os.environ.get("BATCH_SIZE", 64))
    max_epochs = int(os.environ.get("MAX_EPOCHS", 200))
    num_workers = int(os.environ.get("NUM_WORKERS", 8))
    grad_ckpt = os.environ.get("GRAD_CKPT", "1") == "1"
    n_gpus = max(torch.cuda.device_count(), 1)
    global_batch = batch_size * n_gpus
    lr = BASE_LR * global_batch / BASE_BATCH
    print(
        f"SimDINOv2: {max_epochs} epochs, per-GPU batch {batch_size} x {n_gpus} GPU(s)"
        f" = global batch {global_batch}, lr {lr:.2e}, grad checkpointing {grad_ckpt}"
    )

    data = make_simdinov2_data(
        batch_size=batch_size, num_workers=num_workers, n_global=2, n_local=6
    )

    module = SimDINOv2(
        encoder_name="vit_small_patch16_224",
        projector_hidden_dim=2048,
        projector_bottleneck_dim=256,
        cls_loss_weight=1.0,
        patch_loss_weight=1.0,
        mask_ratio_min_max=(0.1, 0.5),
        mask_sample_probability=0.5,
        ema_decay_start=0.996,
        ema_decay_end=1.0,
    )
    if grad_ckpt:
        # Only the student needs it: the teacher runs under no_grad.
        module.backbone.student.set_grad_checkpointing(True)
    attach_forward_and_optim(
        module,
        SimDINOv2,
        optim={
            "optimizer": {
                "type": "AdamW",
                "lr": lr,
                "weight_decay": 0.05,
                "betas": (0.9, 0.95),
            },
            "scheduler": {"type": "LinearWarmupCosineAnnealing"},
            "interval": "epoch",
        },
        use_local=True,
    )

    callbacks = [
        spt.callbacks.TeacherStudentCallback(
            update_frequency=1, update_after_backward=True
        ),
        *standard_callbacks(module, embed_dim=module.embed_dim),
    ]
    trainer = standard_trainer(
        callbacks, max_epochs=max_epochs, log_name="simdinov2-vits-inet10"
    )
    spt.Manager(trainer=trainer, module=module, data=data)()


if __name__ == "__main__":
    main()
