"""Reproducible CIFAR-10 frozen-feature kNN comparison: untrained, SCE, MoCo v2.

Run from the repository root, for example:

    python benchmarks/cifar10/sce_vs_mocov2.py \
        --epochs 1 --train-limit 1024 --limit-batches 4 \
        --eval-bank-limit 1024 --eval-test-limit 256 --output-dir runs/sce_pilot

    python benchmarks/cifar10/sce_vs_mocov2.py \
        --epochs 50 --batch-size 128 --queue-length 8192 \
        --output-dir runs/sce_cifar10_50ep

Note: This evaluates the repository's existing MoCov2 implementation as-is.
MoCov2 inserts current-batch keys *before* computing InfoNCE, whereas SCE
uses past keys for its loss and enqueues current keys afterward.

Checkpoints are written per epoch and reused automatically on restart.
Both methods receive two independently sampled augmented views from the SAME
augmentation family. This isolates differences in the objectives, rather than
attempting a paper-faithful strong-student/weak-teacher SCE reproduction.

An untrained ResNet18, initialized identically to the trainable methods, is
measured with the same frozen-teacher weighted cosine kNN evaluator.

All results are benchmark measurements, not reported paper numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

import stable_pretraining as spt
from stable_pretraining.methods.mocov2 import MoCov2
from stable_pretraining.methods.sce import SCE

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

AUGMENTATION_PROTOCOL = {
    "train_view1_and_view2": "Independent draws from the same RandomResizedCrop(32, scale=(0.2,1.0)), RandomHorizontalFlip(p=0.5), RandomApply(ColorJitter(0.4,0.4,0.2,0.1),p=0.8), RandomGrayscale(p=0.2), ToTensor, Normalize(CIFAR10) pipeline",
    "evaluation": "ToTensor, Normalize(CIFAR10) (deterministic)",
    "comparison": "Identical data ordering, image augmentations, optimizer, backbone initialization, global batch size, and training steps for SCE and MoCo v2; objectives and queue-insertion ordering differ by method",
}


class TwoViewDataset(Dataset):
    """Apply the same random augmentation family twice per image."""

    def __init__(self, base: Dataset, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        image, _ = self.base[i]
        return self.transform(image), self.transform(image)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def transformations():
    train = transforms.Compose(
        [
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    eval_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    return train, eval_transform


def build_datasets(data_dir: Path, train_limit: int):
    train_aug, eval_transform = transformations()
    train_pil = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=True
    )
    test_pil = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=eval_transform
    )
    train_eval = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=False, transform=eval_transform
    )
    if train_limit:
        train_pil = Subset(train_pil, range(min(train_limit, len(train_pil))))
        train_eval = Subset(train_eval, range(min(train_limit, len(train_eval))))
    train_ssl = TwoViewDataset(train_pil, train_aug)
    return train_ssl, train_eval, test_pil


def build_model(method: str, args):
    """Use the same ResNet18 architecture and random seed in each run."""
    seed_everything(args.seed)
    backbone = spt.backbone.from_torchvision(
        "resnet18", low_resolution=True, weights=None
    )
    backbone.fc = nn.Identity()
    common = dict(
        encoder_name=backbone,
        projector_dims=(args.projector_hidden, args.projector_dim),
        queue_length=args.queue_length,
        temperature=args.temperature,
        ema_decay_start=args.ema,
        ema_decay_end=args.ema,
    )
    if method == "sce":
        return SCE(
            **common,
            target_temperature=args.target_temperature,
            lambda_weight=args.lambda_weight,
        )
    if method == "mocov2":
        return MoCov2(**common)
    raise ValueError(f"Unknown method: {method}")


def dataloader(dataset, batch_size, workers, shuffle=False, drop_last=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def collect_features(model, dataset, args, device, limit=0):
    if limit:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    loader = dataloader(dataset, args.eval_batch_size, args.workers)
    feats, targets = [], []
    model.eval()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        features = model.backbone.forward_teacher(images)
        features = F.normalize(features.float(), dim=1)
        feats.append(features.cpu())
        targets.append(labels.cpu())
    return torch.cat(feats, dim=0), torch.cat(targets, dim=0)


def knn_accuracy(model, bank_dataset, test_dataset, args, device):
    """Weighted cosine 5-NN: distinct train bank and test query splits."""
    bank, bank_labels = collect_features(
        model, bank_dataset, args, device, limit=args.eval_bank_limit
    )
    test, test_labels = collect_features(
        model, test_dataset, args, device, limit=args.eval_test_limit
    )
    bank = bank.to(device)
    bank_labels = bank_labels.to(device)
    k = min(args.knn_k, bank.shape[0])
    correct = 0
    for start in range(0, test.shape[0], args.eval_batch_size):
        query = test[start : start + args.eval_batch_size].to(device)
        similarities = query @ bank.T
        values, neighbors = similarities.topk(k, dim=1)
        labels = bank_labels[neighbors]
        weights = (values / args.knn_temperature).softmax(dim=1)
        votes = torch.zeros(query.shape[0], 10, device=device)
        votes.scatter_add_(1, labels, weights)
        predictions = votes.argmax(dim=1).cpu()
        correct += (
            (predictions == test_labels[start : start + len(predictions)]).sum().item()
        )
    return correct / len(test_labels), len(bank_labels), len(test_labels)


def evaluate_untrained(args, datasets, device, output_dir):
    """Measure frozen-teacher kNN before any SSL optimizer steps."""
    _, bank_dataset, test_dataset = datasets
    # Same seed and architecture as both trainable methods.
    model = build_model("sce", args).to(device)
    accuracy, bank_size, test_size = knn_accuracy(
        model, bank_dataset, test_dataset, args, device
    )
    result = {
        "method": "untrained_resnet18",
        "epochs": 0,
        "optimizer_steps": 0,
        "frozen_weighted_cosine_knn_top1": accuracy,
        "knn_k": args.knn_k,
        "knn_bank_size": bank_size,
        "knn_query_count": test_size,
        "seed": args.seed,
        "augmentation_protocol": AUGMENTATION_PROTOCOL,
    }
    (output_dir / "untrained_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(
        f"[untrained_resnet18] frozen {args.knn_k}-NN top-1: {accuracy * 100:.2f}% "
        f"(bank={bank_size}, test={test_size})",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "limit_batches": args.limit_batches,
            "train_limit": args.train_limit,
            "queue_length": args.queue_length,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def train_method(method, args, datasets, device, output_dir):
    train_dataset, bank_dataset, test_dataset = datasets
    run_dir = output_dir / method
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(method, args).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    checkpoint_path = run_dir / "last.pt"
    start_epoch = 0
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for key in (
            "batch_size",
            "seed",
            "limit_batches",
            "train_limit",
            "queue_length",
        ):
            if saved[key] != getattr(args, key):
                raise ValueError(
                    f"Resume setting changed: {key} ({saved[key]} vs {getattr(args, key)})"
                )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = saved["epoch"]
        print(f"[{method}] Resuming at epoch {start_epoch + 1}", flush=True)

    log_path = run_dir / "epochs.jsonl"
    for epoch in range(start_epoch, args.epochs):
        # Same shuffle and augmentation seed for both methods in each epoch.
        seed_everything(args.seed + 10000 + epoch)
        loader = dataloader(
            train_dataset,
            args.batch_size,
            args.workers,
            shuffle=True,
            drop_last=True,
            seed=args.seed + epoch,
        )
        model.train()
        loss_sum, steps = 0.0, 0
        for view1, view2 in loader:
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=use_amp,
            ):
                if method == "sce":
                    output = model({"view1": view1, "view2": view2}, stage="fit")
                else:
                    output = model(view1, view2)
                loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss for {method}, epoch {epoch + 1}"
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.backbone.update_teacher()
            model.projector.update_teacher()
            loss_sum += loss.detach().item()
            steps += 1
            if args.limit_batches and steps >= args.limit_batches:
                break

        if steps == 0:
            raise RuntimeError(
                "No training batches: reduce --batch-size or increase --train-limit"
            )
        record = {
            "method": method,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch": epoch + 1,
            "steps": steps,
            "mean_training_loss": loss_sum / steps,
            "queue_filled": len(model.queue.get()),
        }
        with log_path.open("a", encoding="utf8") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[{method}] epoch {epoch + 1}/{args.epochs} "
            f"steps={steps} loss={record['mean_training_loss']:.4f} "
            f"queue={record['queue_filled']}",
            flush=True,
        )
        scheduler.step()
        save_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler, epoch + 1, args
        )

    accuracy, bank_size, test_size = knn_accuracy(
        model, bank_dataset, test_dataset, args, device
    )
    result = {
        "method": method,
        "epochs": args.epochs,
        "batch_size_per_gpu": args.batch_size,
        "world_size": 1,
        "global_batch_size": args.batch_size,
        "steps_per_epoch": min(
            len(train_dataset) // args.batch_size,
            args.limit_batches if args.limit_batches else math.inf,
        ),
        "frozen_weighted_cosine_knn_top1": accuracy,
        "knn_k": args.knn_k,
        "knn_bank_size": bank_size,
        "knn_query_count": test_size,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": args.seed,
        "augmentation_protocol": AUGMENTATION_PROTOCOL,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodological_note": (
            "The existing MoCov2 code inserts current keys before InfoNCE; "
            "SCE reads old queue before updating."
        ),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(
        f"[{method}] frozen 5-NN top-1: {accuracy * 100:.2f}% "
        f"(bank={bank_size}, test={test_size})",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sce", "mocov2", "both"), default="both")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cifar10"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/sce_vs_mocov2"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--queue-length", type=int, default=8192)
    parser.add_argument("--projector-hidden", type=int, default=2048)
    parser.add_argument("--projector-dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--target-temperature", type=float, default=0.05)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--knn-temperature", type=float, default=0.07)
    parser.add_argument(
        "--limit-batches", type=int, default=0, help="Pilot only: cap steps per epoch"
    )
    parser.add_argument(
        "--train-limit", type=int, default=0, help="Pilot only: cap training images"
    )
    parser.add_argument(
        "--eval-bank-limit", type=int, default=0, help="Pilot only: cap feature bank"
    )
    parser.add_argument(
        "--eval-test-limit", type=int, default=0, help="Pilot only: cap test images"
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.queue_length <= 0:
        parser.error("epochs, batch-size and queue-length must be positive")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = vars(args).copy()
    for key in ("data_dir", "output_dir"):
        run_config[key] = str(run_config[key])
    run_config["augmentation_protocol"] = AUGMENTATION_PROTOCOL
    (args.output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf8"
    )
    print(
        f"Device={device}, CUDA={torch.cuda.is_available()}, args={run_config}",
        flush=True,
    )
    datasets = build_datasets(args.data_dir, args.train_limit)
    methods = ("sce", "mocov2") if args.method == "both" else (args.method,)
    results = [evaluate_untrained(args, datasets, device, args.output_dir)]
    for method in methods:
        results.append(train_method(method, args, datasets, device, args.output_dir))
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
    print("DONE. Results:", flush=True)
    for result in results:
        print(
            f"  {result['method']}: {result['frozen_weighted_cosine_knn_top1'] * 100:.2f}%",
            flush=True,
        )
    print(f"Saved in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
