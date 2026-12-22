"""Point-JEPA pretraining on ShapeNet55 and frozen evaluation on ModelNet40."""

import argparse
import sys
from pathlib import Path

import lightning as pl
import torch
from torch.utils.data import DataLoader

import stable_pretraining as spt


def _pretrain(args: argparse.Namespace) -> None:
    from benchmarks.shapenet55.dataset import ShapeNet55

    dataset = ShapeNet55(split="train")
    model_kwargs = {}
    if args.smoke:
        dataset = spt.data.Subset(
            dataset, range(2 * args.batch_size * args.accumulate_steps)
        )
        model_kwargs = dict(
            embed_dim=48,
            encoder_depth=1,
            encoder_heads=3,
            predictor_dim=24,
            predictor_depth=1,
            predictor_heads=3,
        )
    # Raw clouds have 8192 points. Run FPS after transfer on each batch.
    # This keeps the cached dataset on disk while using the training device.
    dataset.gpu_transform = spt.data.PointCloudTransform()

    train = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=args.accelerator == "gpu",
        shuffle=True,
        drop_last=True,
    )
    data = spt.data.DataModule(train=train)

    global_batch_size = args.batch_size * args.devices
    optimizer_batch_size = global_batch_size * args.accumulate_steps
    # SPT steps at complete accumulation windows within each epoch.
    train_batches = (len(dataset) // optimizer_batch_size) * args.accumulate_steps
    if train_batches == 0:
        raise ValueError("ShapeNet55 split is too small for one optimizer update")
    module = spt.PointJEPA(**model_kwargs)
    module.optim["frequency"] = args.accumulate_steps
    module.hparams.update(
        batch_size_per_device=args.batch_size,
        devices=args.devices,
        global_batch_size=global_batch_size,
        optimizer_batch_size=optimizer_batch_size,
    )

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        strategy="ddp_find_unused_parameters_true" if args.devices > 1 else "auto",
        precision=args.precision,
        sync_batchnorm=args.devices > 1,
        max_epochs=1 if args.smoke else 500,
        limit_train_batches=train_batches,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        log_every_n_steps=1 if args.smoke else 10,
        callbacks=[
            spt.TeacherStudentCallback(),
            pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step"),
            _ModelNet40Evaluation(args),
        ],
        logger=False,
    )
    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=data,
        seed=args.seed,
        ckpt_path=str(args.resume.expanduser().resolve()) if args.resume else None,
        weights_only=False,
    )
    manager()
    if trainer.is_global_zero:
        print(
            f"Global batch: {args.batch_size} × {args.devices} = {global_batch_size}; "
            f"optimizer batch: {global_batch_size} × {args.accumulate_steps} = {optimizer_batch_size}"
        )
        print(f"Checkpoint: {Path(trainer.checkpoint_callback.dirpath) / 'last.ckpt'}")


@torch.inference_mode()
def _features(
    module: spt.PointJEPA, loader: DataLoader
) -> tuple[torch.Tensor, torch.Tensor]:
    transform = spt.data.PointCloudTransform(training=False)
    embeddings, labels = [], []
    for batch in loader:
        sample = transform({"points": batch["points"].to(module.device)})
        output = module(sample, stage="test")
        embeddings.append(output["embedding"].cpu())
        labels.append(batch["label"])
    return torch.cat(embeddings), torch.cat(labels)


def _evaluate(module: spt.PointJEPA, args: argparse.Namespace) -> float:
    from sklearn.svm import SVC

    from benchmarks.utils import get_data_dir

    # Keep random-start FPS independent of how the model reached evaluation.
    pl.seed_everything(args.seed, workers=True)
    original_device = module.device
    module.to("cuda" if args.accelerator == "gpu" else "cpu").eval()

    features = {}
    for split in ("train", "test"):
        dataset = spt.data.HFDataset(
            "jxie/modelnet40-2048",
            revision="5ae9a4a64ed57c5340517862ab0b0bf5d8a99831",
            split=split,
            cache_dir=str(get_data_dir("modelnet40")),
            rename_columns={"inputs": "points"},
        )
        dataset.dataset.set_format("torch")
        if args.smoke:
            dataset = spt.data.Subset(dataset, range(32))
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.accelerator == "gpu",
        )
        features[split] = _features(module, loader)
    module.to(original_device)
    classifier = SVC(kernel="linear", C=0.012).fit(*features["train"])
    accuracy = classifier.score(*features["test"])
    print(f"ModelNet40 linear SVM overall accuracy: {accuracy:.2%}")
    return float(accuracy)


class _ModelNet40Evaluation(pl.Callback):
    """Score the trained encoder once after ShapeNet55 pretraining."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args

    def on_fit_end(self, trainer: pl.Trainer, pl_module: spt.PointJEPA) -> None:
        if trainer.is_global_zero:
            accuracy = _evaluate(pl_module, self.args)
            trainer.logger.log_metrics(
                {"eval/modelnet40_linear_svm_accuracy": accuracy},
                step=trainer.global_step,
            )


def main() -> None:
    """Run the benchmark or score an existing checkpoint on ModelNet40."""
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Resume ShapeNet55 training.")
    mode.add_argument("--evaluate", type=Path, help="Score a checkpoint on ModelNet40.")
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--devices", type=int, default=1, help="Number of training devices."
    )
    parser.add_argument("--batch-size", type=int, help="Per-device batch size.")
    parser.add_argument(
        "--accumulate-steps", type=int, help="Microbatches per optimizer step."
    )
    parser.add_argument(
        "--num-workers", type=int, help="DataLoader workers per device."
    )
    parser.add_argument("--precision", help="Lightning pretraining precision.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--smoke", action="store_true", help="Run on small data subsets."
    )
    args = parser.parse_args()
    if (args.smoke or args.evaluate) and args.devices != 1:
        parser.error("--smoke and --evaluate use a single device")
    if args.batch_size is None:
        args.batch_size = 2 if args.smoke else 64
    if args.accumulate_steps is None:
        args.accumulate_steps = 2 if args.smoke else 8
    if args.num_workers is None:
        args.num_workers = 0 if args.smoke else 8
    if args.precision is None:
        args.precision = "16-mixed" if args.accelerator == "gpu" else "32-true"
    if args.evaluate:
        module = spt.PointJEPA.load_from_checkpoint(args.evaluate, map_location="cpu")
        _evaluate(module, args)
    else:
        pl.seed_everything(args.seed, workers=True)
        _pretrain(args)


if __name__ == "__main__":
    main()
