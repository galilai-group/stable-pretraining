"""``OnlineProbe(log_on=...)`` controls which names the probe logs."""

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


@pytest.mark.parametrize(
    "log_on, train_names, eval_names",
    [
        (
            "both",
            {
                "train/probe_loss_step",
                "train/probe_loss_epoch",
                "train/probe_MultilabelAccuracy_epoch",
            },
            {"eval/probe_MultilabelAccuracy_epoch"},
        ),
        (
            "epoch",
            {"train/probe_loss", "train/probe_MultilabelAccuracy"},
            {"eval/probe_MultilabelAccuracy"},
        ),
        ("step", {"train/probe_loss", "train/probe_MultilabelAccuracy"}, set()),
    ],
)
def test_probe_log_on(tmp_path, log_on, train_names, eval_names):
    def callbacks(module):
        return [
            spt.callbacks.OnlineProbe(
                module,
                name="probe",
                input="embedding",
                target="label",
                probe=torch.nn.Linear(NUM_LABELS, NUM_LABELS),
                loss=torch.nn.BCEWithLogitsLoss(),
                metrics={
                    split: torchmetrics.classification.MultilabelAccuracy(NUM_LABELS)
                    for split in ("train", "val")
                },
                log_on=log_on,
            )
        ]

    logged = set(_fit(tmp_path, callbacks))
    assert train_names | eval_names <= logged
    has_suffix = {n for n in logged if "probe" in n and n.endswith(("_step", "_epoch"))}
    assert bool(has_suffix) == (log_on == "both")


def test_probe_rejects_unknown_log_on():
    with pytest.raises(ValueError, match="log_on must be"):
        spt.callbacks.OnlineProbe(
            None,
            name="probe",
            input="embedding",
            target="label",
            probe=torch.nn.Identity(),
            log_on="batch",
        )
