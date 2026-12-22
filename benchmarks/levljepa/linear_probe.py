"""Fixed final-checkpoint CLS probes; no new image-text pretraining or tuning."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import lightning as pl
import stable_pretraining as spt
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def statehash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Images(Dataset):
    """Official trainval or test split with the fixed probe preprocessing."""

    def __init__(self, task, split, data):
        if task == "pets":
            ds = datasets.OxfordIIITPet(
                data, split="trainval" if split == "train" else "test", download=False
            )
            self.rows = list(zip(ds._images, ds._labels))
            expected = 3680 if split == "train" else 3669
        else:
            ds = datasets.FGVCAircraft(
                data,
                split="trainval" if split == "train" else "test",
                annotation_level="variant",
                download=False,
            )
            self.rows = list(zip(ds._image_files, ds._labels))
            expected = 6667 if split == "train" else 3333
        self.classes = len(ds.classes)
        assert len(self.rows) == expected
        self.identity = hashlib.sha256(
            json.dumps(
                [(str(Path(p).relative_to(data)), int(y)) for p, y in self.rows]
            ).encode()
        ).hexdigest()
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y = self.rows[i]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return {"image": x, "target": torch.tensor(y, dtype=torch.long)}


class Features(Dataset):
    """Cached normalized features paired with integer class labels."""

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"features": self.x[i], "target": self.y[i]}


@torch.no_grad()
def extract(model, ds, device):
    x = []
    y = []
    start = time.monotonic()
    for b in DataLoader(ds, batch_size=32, num_workers=2, pin_memory=True):
        z = model.forward_features(b["image"].to(device, non_blocking=True))[
            :, 0
        ].float()
        assert z.shape[1] == 768 and torch.isfinite(z).all()
        x.append(F.normalize(z, dim=-1).cpu())
        y.append(b["target"])
    print("FEATURES", len(ds), time.monotonic() - start, flush=True)
    return torch.cat(x), torch.cat(y)


def classify(self, batch, stage):
    logits = self.head(batch["features"])
    return {"loss": F.cross_entropy(logits, batch["target"]), "logits": logits}


class History(pl.Callback):
    """Record epoch losses and check the fixed probe learning rate."""

    def __init__(self, path):
        self.path = path
        self.rows = []

    def on_train_epoch_start(self, trainer, module):
        self.loss = []

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        loss = float(outputs["loss"].detach())
        assert math.isfinite(loss)
        self.loss.append(loss)
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        assert math.isclose(lr, 0.1, abs_tol=1e-12)

    def on_train_epoch_end(self, trainer, module):
        self.rows.append(
            {
                "epoch": trainer.current_epoch + 1,
                "mean_batch_loss": sum(self.loss) / len(self.loss),
                "lr": trainer.optimizers[0].param_groups[0]["lr"],
            }
        )
        save(self.path, self.rows)
        if (trainer.current_epoch + 1) % 10 == 0:
            print("EPOCH", self.rows[-1], flush=True)


@torch.no_grad()
def metrics(head, x, y, classes, device):
    head.eval().to(device)
    conf = torch.zeros(classes, classes, dtype=torch.long)
    for i in range(0, len(y), 4096):
        pred = head(x[i : i + 4096].to(device)).argmax(1).cpu()
        conf += torch.bincount(
            y[i : i + 4096] * classes + pred, minlength=classes**2
        ).reshape(classes, classes)
    return {
        "top1": float(conf.diag().sum() / conf.sum()),
        "correct": int(conf.diag().sum()),
        "samples": len(y),
        "confusion": conf.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "levljepa", "clip"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    protocol = {
        "paper": "https://arxiv.org/html/2607.00784v1#A3",
        "methods": ["levljepa", "clip"],
        "tasks": ["pets", "aircraft"],
        "backbone": "ViT-B/16 768D frozen CLS without projection; FP32",
        "preprocessing": "shortside256 centercrop224 ImageNet norm, L2 then train-only mean/population std clamp1e-8",
        "head": "bias-free linear; AdamW lr0.1 wd1e-4 batch4096 50epochs",
        "scheduler": "explicit ConstantLR factor1: paper does not specify a head LR schedule; this is a disclosed implementation choice",
        "seed": 42,
        "selection": "fixed final epoch; no best-test selection or tuning",
        "new_pretraining": False,
    }
    save(args.output / "PROTOCOL.json", protocol)
    results = {}
    initial = {}
    for method in protocol["methods"]:
        pl.seed_everything(42, workers=True)
        model = timm.create_model(
            "vit_base_patch16_224", pretrained=False, num_classes=0
        )
        record = {"method": method, "initialization_seed": 42}
        path = getattr(args, method)
        full = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if full["global_step"] != 50000:
            raise ValueError("Expected final 50,000-step checkpoint")
        prefix = "vision_encoder."
        model.load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in full["state_dict"].items()
                if k.startswith(prefix)
            }
        )
        del full
        record["checkpoint_sha256"] = sha(path)
        model.eval().requires_grad_(False).to(args.device)
        before = statehash(model)
        record["frozen_sha256"] = before
        for task in protocol["tasks"]:
            out = args.output / "results" / task / method
            out.mkdir(parents=True, exist_ok=True)
            assert not (out / "RESULT.json").exists()
            save(out / "BACKBONE.json", record)
            train = Images(task, "train", args.data)
            test = Images(task, "test", args.data)
            assert {str(p) for p, y in train.rows}.isdisjoint(
                str(p) for p, y in test.rows
            )
            x, y = extract(model, train, args.device)
            mean = x.mean(0)
            std = x.std(0, correction=0).clamp_min(1e-8)
            x = (x - mean) / std
            assert torch.isfinite(x).all()
            torch.save({"mean": mean, "std": std}, out / "normalization.pt")
            pl.seed_everything(42, workers=True)
            head = nn.Linear(768, train.classes, bias=False)
            init = statehash(head)
            if task in initial:
                assert init == initial[task]
            else:
                initial[task] = init
            history = History(out / "HISTORY.json")
            module = spt.Module(
                forward=classify,
                head=head,
                optim={
                    "optimizer": {"type": "AdamW", "lr": 0.1, "weight_decay": 1e-4},
                    "scheduler": {
                        "type": "ConstantLR",
                        "factor": 1.0,
                        "total_iters": 1,
                    },
                    "interval": "step",
                },
            )
            spt.set(
                cache_dir=str((args.output / "cache" / task / method).resolve()),
                progress_bar="none",
                cleanup={"checkpoints": True},
            )
            trainer = pl.Trainer(
                accelerator="gpu" if args.device == "cuda" else "cpu",
                devices=1,
                max_epochs=50,
                precision="32-true",
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                callbacks=[history],
            )
            spt.Manager(
                trainer=trainer,
                module=module,
                data=spt.data.DataModule(
                    train=DataLoader(
                        Features(x, y),
                        batch_size=4096,
                        shuffle=True,
                        generator=torch.Generator().manual_seed(42),
                        num_workers=0,
                    )
                ),
                seed=42,
            )()
            assert trainer.global_step == math.ceil(len(train) / 4096) * 50
            assert {
                id(p)
                for opt in trainer.optimizers
                for g in opt.param_groups
                for p in g["params"]
            } == {id(p) for p in head.parameters()}
            assert all(torch.isfinite(p).all() for p in head.parameters())
            train_metrics = metrics(head, x, y, train.classes, args.device)
            del x, y
            v, t = extract(model, test, args.device)
            r = metrics(head, (v - mean) / std, t, train.classes, args.device)
            assert statehash(model) == before
            r.update(
                method=method,
                task=task,
                train_metrics=train_metrics,
                steps=trainer.global_step,
                frozen_encoder_unchanged=True,
                head_initial_sha256=init,
                train_manifest_sha256=train.identity,
                test_manifest_sha256=test.identity,
                source=record,
                protocol=protocol,
                head_only=True,
            )
            torch.save(head.state_dict(), out / "head.pt")
            r["head_sha256"] = sha(out / "head.pt")
            r["normalization_sha256"] = sha(out / "normalization.pt")
            save(out / "RESULT.json", r)
            results[task + "/" + method] = {
                "top1_percent": 100 * r["top1"],
                "steps": r["steps"],
            }
            save(args.output / "RESULTS.json", results)
            print(
                "CASE_COMPLETE", task, method, results[task + "/" + method], flush=True
            )
            del module, trainer, head, v, t
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    save(
        args.output / "COMPLETE.json",
        {"completed": True, "cases": 4, "new_pretraining": False, "test_tuning": False},
    )
    print("ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
