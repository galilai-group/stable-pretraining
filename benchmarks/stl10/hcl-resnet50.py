r"""HCL and SimCLR on STL-10 with a ResNet-50.

Reproduces the STL-10 experiment of HCL (Robinson et al., "Contrastive Learning
with Hard Negative Samples", ICLR 2021, Sec. 5.1) with the official recipe
(https://github.com/joshr17/HCL, ``image/main.py`` and ``image/linear.py``):

- **Pretraining** on ``train+unlabeled``: CIFAR-style ResNet-50 (3x3 stem, no
  max-pool), projector ``Linear(2048, 512) -> BN -> ReLU -> Linear(512, 128)``,
  Adam (lr 1e-3, weight decay 1e-6, constant), temperature 0.5, batch size 256
  (510 negatives per anchor), 400 epochs, SimCLR augmentations on 32x32 crops.
- **Linear evaluation**: frozen encoder, linear classifier trained with Adam
  (lr 1e-3, weight decay 1e-6) for 100 epochs at batch size 512 on the labeled
  ``train`` split, evaluated on ``test`` at native 96x96 resolution.

Results (one run each, top-1 of the final linear-evaluation epoch; official
numbers from the HCL repository's README, same setup):

=========================  ======  ========  =============  ==========
Method                     beta    tau_plus  ours           official
=========================  ======  ========  =============  ==========
SimCLR                     0       0         81.13          80.15
HCL                        1.0     0.1       **87.38**      87.44
=========================  ======  ========  =============  ==========

``HCLLoss`` with ``beta=0, tau_plus=0`` is exactly ``NTXEntLoss``, so the
SimCLR baseline is the same script with those two flags.

Usage::

    # 1) Pretraining (HCL with the official defaults, or the SimCLR baseline)
    python benchmarks/stl10/hcl-resnet50.py --phase pretrain --beta 1.0 --tau-plus 0.1
    python benchmarks/stl10/hcl-resnet50.py --phase pretrain --beta 0 --tau-plus 0

    # 2) Linear evaluation of a pretraining checkpoint
    python benchmarks/stl10/hcl-resnet50.py --phase linear \
        --ckpt /abs/path/to/checkpoints/last.ckpt

Pretraining takes about 6.5 h on one NVIDIA L40S (bf16 mixed precision) and
linear evaluation about 30 min. Set ``SPT_CACHE_DIR`` to choose where runs and
checkpoints go, and ``STABLE_PRETRAINING_DATA_DIR`` for the dataset.
"""

import argparse
import json
import sys
from pathlib import Path

import lightning as pl
import torch
import torchvision
from torch import nn

import stable_pretraining as spt
from stable_pretraining.data import transforms

sys.path.append(str(Path(__file__).parent.parent))
from utils import get_data_dir

# The official code normalizes STL-10 with these (CIFAR-10) statistics.
OFFICIAL_NORM = dict(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
NUM_CLASSES = 10
FEATURE_DIM = 2048


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="HCL / SimCLR on STL-10")
    parser.add_argument("--phase", choices=["pretrain", "linear"], default="pretrain")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--tau-plus", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=None, help="400 / 100 by phase")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="256 / 512 by phase"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--data-dir", type=str, default=None, help="STL-10 root")
    parser.add_argument("--resume", type=str, default=None, help="pretrain checkpoint")
    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint to evaluate")
    parser.add_argument(
        "--limit-batches", type=int, default=None, help="cap batches per epoch"
    )
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 400 if args.phase == "pretrain" else 100
    if args.batch_size is None:
        args.batch_size = 256 if args.phase == "pretrain" else 512
    if args.phase == "linear" and args.ckpt is None:
        parser.error("--phase linear requires --ckpt")
    if args.data_dir is None:
        args.data_dir = str(get_data_dir("stl10"))
    return args


def train_view() -> transforms.Compose:
    """Official HCL training augmentation: SimCLR augmentations on 32x32 crops."""
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((32, 32)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8
        ),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0), p=0.5),
        transforms.ToImage(**OFFICIAL_NORM),
    )


def eval_view() -> transforms.Compose:
    """Official HCL test transform: native resolution, normalization only."""
    return transforms.Compose(transforms.RGB(), transforms.ToImage(**OFFICIAL_NORM))


def stl10(split: str, transform, data_dir: str) -> spt.data.FromTorchDataset:
    """STL-10 split (``train+unlabeled``, ``train`` or ``test``) as a dict dataset."""
    dataset = torchvision.datasets.STL10(root=data_dir, split=split, download=True)
    return spt.data.FromTorchDataset(
        dataset, names=["image", "label"], transform=transform
    )


def build_backbone() -> nn.Module:
    """CIFAR-style ResNet-50, matching the official ``Model`` encoder."""
    backbone = spt.backbone.from_torchvision("resnet50", low_resolution=True)
    backbone.fc = nn.Identity()
    return backbone


def make_loader(dataset, args, shuffle: bool, drop_last: bool = False):
    """DataLoader with persistent workers (worker startup is slow under spawn)."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def accelerator_and_precision() -> tuple[str, str]:
    """Mixed precision on CUDA (bf16 where supported), fp32 elsewhere."""
    if torch.cuda.is_available():
        precision = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"
        return "gpu", precision
    if torch.backends.mps.is_available():
        return "mps", "32-true"
    return "cpu", "32-true"


def pretrain(args: argparse.Namespace) -> None:
    """Self-supervised pretraining of :class:`stable_pretraining.HCL`."""
    model = spt.HCL(
        encoder_name=build_backbone(),
        projector_dims=(512, 128),
        temperature=args.temperature,
        beta=args.beta,
        tau_plus=args.tau_plus,
    )

    view = train_view()
    train_set = stl10(
        "train+unlabeled", transforms.MultiViewTransform([view, view]), args.data_dir
    )
    accelerator, precision = accelerator_and_precision()
    # STL-10's unlabeled split has no labels, so online probes cannot train on
    # it; accuracy comes from the linear-evaluation phase instead.
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=accelerator,
        devices=1,
        precision=precision,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_batches,
    )
    manager = spt.Manager(
        trainer=trainer,
        module=model,
        data=spt.data.DataModule(
            train=make_loader(train_set, args, shuffle=True, drop_last=True)
        ),
        seed=args.seed,
        ckpt_path=args.resume,
        weights_only=args.resume is None,
    )
    manager()


@torch.no_grad()
def evaluate(backbone: nn.Module, head: nn.Module, loader, device) -> dict:
    """Top-1 / top-5 accuracy (%) of ``head(backbone(x))`` on ``loader``."""
    backbone.eval()
    head.eval()
    correct1 = correct5 = total = 0
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        top5 = head(backbone(x)).topk(5, dim=-1).indices
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y[:, None]).any(dim=-1).sum().item()
        total += y.numel()
    return {"top1": 100 * correct1 / total, "top5": 100 * correct5 / total}


def linear_eval(args: argparse.Namespace) -> None:
    """Fit a linear classifier on the frozen encoder (official ``linear.py``)."""
    pl.seed_everything(args.seed)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    backbone = build_backbone()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    backbone.load_state_dict(
        {
            k.removeprefix("backbone."): v
            for k, v in state.items()
            if k.startswith("backbone.")
        }
    )
    backbone.requires_grad_(False)
    backbone.to(device)

    head = nn.Linear(FEATURE_DIM, NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-6)
    criterion = nn.CrossEntropyLoss()

    train_loader = make_loader(
        stl10("train", train_view(), args.data_dir), args, shuffle=True
    )
    test_loader = make_loader(
        stl10("test", eval_view(), args.data_dir), args, shuffle=False
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        # The official linear.py keeps the frozen encoder in train mode while
        # fitting the classifier, so BatchNorm statistics keep adapting; keep
        # that behavior to stay comparable with the published numbers.
        backbone.train()
        head.train()
        for step, batch in enumerate(train_loader):
            if args.limit_batches is not None and step >= args.limit_batches:
                break
            x, y = batch["image"].to(device), batch["label"].to(device)
            loss = criterion(head(backbone(x)), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        metrics = evaluate(backbone, head, test_loader, device)
        history.append({"epoch": epoch, **metrics})
        print(
            f"[linear] epoch {epoch}/{args.epochs} test top1 {metrics['top1']:.2f} "
            f"top5 {metrics['top5']:.2f}",
            flush=True,
        )

    result = {
        "ckpt": args.ckpt,
        "final": history[-1],
        "best_top1": max(h["top1"] for h in history),
        "history": history,
    }
    out_path = Path(args.ckpt).parent.parent / "linear_eval.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"[linear] final top1 {result['final']['top1']:.2f} -> {out_path}", flush=True
    )


def main() -> None:
    """Entry point."""
    args = parse_args()
    if args.phase == "pretrain":
        pretrain(args)
    else:
        linear_eval(args)


if __name__ == "__main__":
    main()
