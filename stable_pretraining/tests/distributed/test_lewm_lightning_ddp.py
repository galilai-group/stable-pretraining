"""End-to-end Lightning DDP integration test for LeWM."""

import lightning as pl
import pytest
import torch
from torch.utils.data import DataLoader

from stable_pretraining.tests.methods.lewm.test_lewm_training import (
    SyntheticSequences,
    make_method,
)

# Spawns a 2-process Lightning DDP fit inside the pytest process, which leaves
# process-global state behind (it makes the later
# test_sigreg.py::test_fused_request_preserves_cpu_and_projection_sequence fail
# in the same session), so it is kept out of the default/unit runs.
pytestmark = pytest.mark.distributed


def test_lewm_lightning_ddp(tmp_path):
    pl.seed_everything(42)

    model = make_method()
    loader = DataLoader(
        SyntheticSequences(),
        batch_size=2,
        num_workers=0,
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp_find_unused_parameters_true",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )

    trainer.fit(model, train_dataloaders=loader)

    assert trainer.global_step == 2

    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()
