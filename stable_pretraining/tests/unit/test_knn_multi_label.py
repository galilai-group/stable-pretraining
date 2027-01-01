"""``OnlineKNN(multi_label=True)`` under a real Trainer."""

import lightning.pytorch as pl
import pytest
import torch
import torchmetrics
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt

pytestmark = pytest.mark.unit

NUM_LABELS = 3


class _MultiHotData(Dataset):
    """Label ``c`` is on when feature ``c`` is positive."""

    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(64, NUM_LABELS, generator=generator).sign() * 3
        self.x += 0.1 * torch.randn(64, NUM_LABELS, generator=generator)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"image": self.x[i], "label": (self.x[i] > 0).float()}


def _fit(tmp_path, make_callbacks):
    def forward(self, batch, stage):
        out = {"embedding": self.backbone(batch["image"]), "label": batch["label"]}
        if stage == "fit":
            out["loss"] = out["embedding"].square().mean() * 0
        return out

    backbone = torch.nn.Linear(NUM_LABELS, NUM_LABELS, bias=False)
    torch.nn.init.eye_(backbone.weight)
    module = spt.Module(
        backbone=backbone,
        forward=forward,
        optim={
            "optimizer": {"type": "SGD", "lr": 0.0},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
            "interval": "step",
        },
    )
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        callbacks=make_callbacks(module),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
    )
    loader = DataLoader(_MultiHotData(), batch_size=16)
    trainer.fit(module, loader, loader)
    return trainer.callback_metrics


def test_multi_label_knn_with_float_targets(tmp_path):
    def callbacks(module):
        return [
            spt.callbacks.OnlineKNN(
                name="knn",
                input="embedding",
                target="label",
                queue_length=64,
                metrics={
                    "auroc": torchmetrics.classification.MultilabelAUROC(NUM_LABELS)
                },
                num_classes=NUM_LABELS,
                k=5,
                multi_label=True,
            )
        ]

    # The labels are the signs of the features, so the neighbors share them.
    assert _fit(tmp_path, callbacks)["eval/knn_auroc"] == pytest.approx(1.0)


def _knn(**kwargs):
    return spt.callbacks.OnlineKNN(
        name="knn",
        input="embedding",
        target="label",
        queue_length=8,
        metrics={},
        **kwargs,
    )


def test_multi_label_knn_validation():
    knn = _knn(multi_label=True, num_classes=3)
    features = torch.zeros(4, 2)
    for bad in (torch.zeros(4), torch.zeros(4, 2)):
        with pytest.raises(ValueError, match=r"multi-hot targets of shape \[B, 3\]"):
            knn._compute_knn_predictions(features, features, bad)
