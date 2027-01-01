"""Train the paired COSTAR models for the five-seed MIMIC-III benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt

from . import data
from .common import (
    loader,
    numerical_environment,
    read_json,
    require,
    save_checkpoint,
    seed_everything,
    tensor_state,
    write_json,
)
from .components import OutcomeModel
from .evaluation import (
    ARMS,
    CONFIG,
    COUNTERFACTUAL_CHUNK_SIZE,
    HISTORY_BATCH_SIZE,
    LEARNING_RATE,
    SSL_BATCH_SIZE,
    SSL_MAX_EPOCHS,
    SSL_METHOD,
    SSLValidationLoss,
    STAGES,
    SUPERVISED_BATCH_SIZE,
    SUPERVISED_CHECKPOINT_POLICY,
    SUPERVISED_MAX_EPOCHS,
    TRAINING_BACKEND,
    WEIGHT_DECAY,
    base_model,
    outcome_model,
    supervised_module,
)

Batch = dict[str, torch.Tensor]
SSL_VALIDATION_BATCH_SIZE = 128
SUPERVISED_VALIDATION_BATCH_SIZE = 128
VALIDATION_LOSS = "val/loss"


def _checkpoint_paths(output: Path, name: str) -> list[Path]:
    # Manager opens a new run directory for each attempt.
    return sorted(output.glob(f"runs/*/*/*/checkpoints/{name}.ckpt"))


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _run_stage(
    model: spt.Module,
    train_loader: DataLoader,
    output: Path,
    *,
    epochs: int,
    seed: int,
    device: str,
    val_loader: DataLoader | None = None,
    select_best: bool = False,
    patience: int | None = None,
    validation_callback: pl.Callback | None = None,
) -> dict[str, Any]:
    last_path = max(
        _checkpoint_paths(output, "last"),
        key=lambda path: path.stat().st_mtime_ns,
        default=None,
    )
    last = _load_checkpoint(last_path) if last_path else None
    completed = last["epoch"] + 1 if last else 0
    best_checkpoint = (
        ModelCheckpoint(
            monitor=VALIDATION_LOSS,
            mode="min",
            filename="best",
            save_top_k=1,
            save_on_train_epoch_end=True,
            enable_version_counter=False,
        )
        if select_best
        else None
    )
    early_stop = (
        EarlyStopping(
            monitor=VALIDATION_LOSS,
            mode="min",
            patience=patience,
            check_on_train_epoch_end=True,
        )
        if patience is not None
        else None
    )
    stopping_state = (
        last["callbacks"].get(early_stop.state_key, {}) if last and early_stop else {}
    )
    patience_reached = (
        early_stop is not None
        and stopping_state.get("wait_count", 0) >= early_stop.patience
    )
    if completed < epochs and not patience_reached:
        target = torch.device(device)
        checkpoint = ModelCheckpoint(
            filename="last",
            save_top_k=1,
            save_on_train_epoch_end=True,
            enable_version_counter=False,
        )
        spt.set(
            cache_dir=str(output.resolve()),
            requeue_checkpoint=False,
            default_callbacks={"env_dump": False},
            default_loggers={"registry": False},
        )
        trainer = pl.Trainer(
            accelerator="gpu" if target.type == "cuda" else target.type,
            devices=[target.index]
            if target.type == "cuda" and target.index is not None
            else 1,
            max_epochs=epochs,
            callbacks=[
                callback
                for callback in (
                    validation_callback,
                    early_stop,
                    best_checkpoint,
                    checkpoint,
                )
                if callback is not None
            ],
            logger=CSVLogger(output, name="metrics"),
            default_root_dir=output,
            precision="32-true",
            num_sanity_val_steps=0,
            limit_val_batches=1.0 if val_loader is not None else 0,
        )
        spt.Manager(
            trainer=trainer,
            module=model,
            data=spt.data.DataModule(train=train_loader, val=val_loader),
            seed=seed,
            ckpt_path=str(last_path.resolve()) if last_path else None,
            weights_only=False,
        )()
        last = _load_checkpoint(Path(checkpoint.dirpath) / "last.ckpt")
        completed = last["epoch"] + 1

    selected = last
    report = {
        "completed_epochs": completed,
        "selected_epoch": completed,
        "selection": "LAST",
    }
    if best_checkpoint is not None:
        # Manager gives each resume attempt its own checkpoint directory.
        key = best_checkpoint.state_key
        best_files = _checkpoint_paths(output, "best")
        require(bool(best_files), f"No validation checkpoint found in {output}.")
        selected = min(
            map(_load_checkpoint, best_files),
            key=lambda state: float(state["callbacks"][key]["best_model_score"]),
        )
        report.update(
            selected_epoch=selected["epoch"] + 1,
            selection=SUPERVISED_CHECKPOINT_POLICY,
            validation_loss=float(selected["callbacks"][key]["best_model_score"]),
        )
    model.load_state_dict(selected["state_dict"], strict=True)
    return report


def pretrain(
    model: spt.COSTAR,
    bundle: data.DataBundle,
    output: Path,
    seed: int,
    device: str,
    *,
    epochs: int = SSL_MAX_EPOCHS,
    patience: int | None = None,
) -> dict[str, Any]:
    """Train source SSL and keep its last online encoder for supervision."""
    report = _run_stage(
        model,
        loader(
            bundle.ssl("source_train"), SSL_BATCH_SIZE, seed=1001 + seed, shuffle=True
        ),
        output,
        epochs=epochs,
        seed=1000 + seed,
        device=device,
        val_loader=(
            loader(
                bundle.ssl("source_val"),
                SSL_VALIDATION_BATCH_SIZE,
                seed=6000 + seed,
            )
            if patience is not None
            else None
        ),
        patience=patience,
        validation_callback=SSLValidationLoss() if patience is not None else None,
    )
    return report


def supervise(
    model: OutcomeModel,
    dataset: Dataset[Batch],
    validation: Dataset[Batch],
    output: Path,
    seed: int,
    stage: str,
    device: str,
    *,
    epochs: int = SUPERVISED_MAX_EPOCHS,
    patience: int | None = None,
) -> dict[str, Any]:
    """Train one supervised stage and export its validation-best outcome model."""
    stage_seed = (3000 if stage == "source" else 4000) + seed
    module = supervised_module(model, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    report = _run_stage(
        module,
        loader(dataset, SUPERVISED_BATCH_SIZE, seed=stage_seed + 1, shuffle=True),
        output,
        epochs=epochs,
        seed=stage_seed,
        device=device,
        val_loader=loader(
            validation, SUPERVISED_VALIDATION_BATCH_SIZE, seed=stage_seed + 2
        ),
        select_best=True,
        patience=patience,
    )
    save_checkpoint(output / "best.pt", {"state_dict": tensor_state(model)})
    return report


def train(
    run: Path,
    device: str,
    *,
    ssl_epochs: int = SSL_MAX_EPOCHS,
    supervised_epochs: int = SUPERVISED_MAX_EPOCHS,
    patience: int | None = None,
) -> None:
    """Train all five paired seeds.

    Args:
        run: Output directory. Reuse it to resume an interrupted run.
        device: Single PyTorch device used for model training.
        ssl_epochs: Number of source SSL pretraining epochs.
        supervised_epochs: Number of epochs for each supervised stage.
        patience: Validation epochs without improvement before stopping a stage.
    """
    if ssl_epochs < 1:
        raise ValueError("SSL epochs must be positive.")
    if supervised_epochs < 1:
        raise ValueError("Supervised epochs must be positive.")
    if patience is not None and patience < 1:
        raise ValueError("Patience must be positive.")
    seeds = data.PUBLISHED_SEEDS
    protocol = {
        "ssl_method": SSL_METHOD,
        "training_backend": TRAINING_BACKEND,
        "ssl_config": {**CONFIG, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        "seeds": list(seeds),
        "ssl_max_epochs": ssl_epochs,
        "max_epochs": supervised_epochs,
        "ssl_batch_size": SSL_BATCH_SIZE,
        "supervised_batch_size": SUPERVISED_BATCH_SIZE,
        "supervised_checkpoint": SUPERVISED_CHECKPOINT_POLICY,
        "supervised_validation_batch_size": SUPERVISED_VALIDATION_BATCH_SIZE,
        "history_batch_size": HISTORY_BATCH_SIZE,
        "counterfactual_chunk_size": COUNTERFACTUAL_CHUNK_SIZE,
        "device": device,
    }
    if patience is not None:
        protocol.update(
            patience=patience,
            ssl_validation="source_val_loss",
            ssl_validation_batch_size=SSL_VALIDATION_BATCH_SIZE,
        )
    protocol_path = run / "protocol.json"
    require(not (run / "development.json").exists(), "Training is already complete.")
    if protocol_path.exists():
        require(read_json(protocol_path) == protocol, "Resume protocol differs.")
    else:
        write_json(protocol_path, protocol)

    reports = []
    for seed in seeds:
        bundle = data.load_data(seed)
        output = run / f"seed{seed}"
        seed_everything(seed)
        base = base_model()
        initial_encoder = tensor_state(base.encoder)
        seed_everything(2000 + seed)
        initial_head = tensor_state(outcome_model(initial_encoder).head)
        ssl = pretrain(
            base,
            bundle,
            output / "ssl",
            seed,
            device,
            epochs=ssl_epochs,
            patience=patience,
        )
        ssl_encoder = tensor_state(base.encoder)
        del base

        arms = {}
        for arm in ARMS:
            encoder = initial_encoder if arm == "random" else ssl_encoder
            model = outcome_model(encoder, initial_head)
            arms[arm] = {
                stage: supervise(
                    model,
                    bundle.factual(stage + "_train"),
                    bundle.factual(stage + "_val"),
                    output / "full" / arm / stage,
                    seed,
                    stage,
                    device,
                    epochs=supervised_epochs,
                    patience=patience,
                )
                for stage in STAGES
            }
        reports.append({"seed": seed, "ssl": ssl, "budgets": {"full": arms}})
    write_json(run / "development.json", reports)


def main() -> None:
    """Run the five paired training jobs from a local prepared-data catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-catalog", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--ssl-epochs",
        type=int,
        default=SSL_MAX_EPOCHS,
        help=f"SSL pretraining epochs (default {SSL_MAX_EPOCHS})",
    )
    parser.add_argument(
        "--supervised-epochs",
        type=int,
        default=SUPERVISED_MAX_EPOCHS,
        help=f"Epochs per supervised stage (default {SUPERVISED_MAX_EPOCHS})",
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="Stop each stage after this many validation epochs without improvement",
    )
    args = parser.parse_args()
    if args.ssl_epochs < 1:
        parser.error("--ssl-epochs must be positive")
    if args.supervised_epochs < 1:
        parser.error("--supervised-epochs must be positive")
    if args.patience is not None and args.patience < 1:
        parser.error("--patience must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    numerical_environment()
    data.configure_catalog(args.data_catalog)
    train(
        args.run_dir.resolve(),
        args.device,
        ssl_epochs=args.ssl_epochs,
        supervised_epochs=args.supervised_epochs,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
