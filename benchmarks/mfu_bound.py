r"""How close does a training script get to the fastest that its GPU allows?

Runs an unmodified training script, then trains the same model on the last batch in a
bare PyTorch loop: the same compiled model, loss, precision and optimizer, but no data
loading, augmentation, Lightning, probe or logging. That loop is the bound.

    python benchmarks/mfu_bound.py benchmarks/imagenet10/simclr-vit-small.py
    python benchmarks/mfu_bound.py --batch-size 64 --backbone vit_base_patch16_224 \
        benchmarks/imagenet10/simclr-vit-small.py

MFU depends on the model and the batch size; ``pct_of_bound`` should be close to 100 for
all of them. The last line printed is a JSON summary.
"""

import argparse
import functools
import json
import os
import runpy
import sys
import time
from pathlib import Path

import lightning as pl
import timm
import torch

import stable_pretraining as spt
from stable_pretraining.utils.flops import TrainingFlopCounter
from stable_pretraining.utils.gpu_info import Nvml, TensorCoreMeter, device_peak


def copy_batch(batch):
    """Copy the containers of a batch: training steps add and remove keys."""
    if isinstance(batch, dict):
        return {k: copy_batch(v) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(copy_batch(v) for v in batch)
    return batch


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Bound(pl.Callback):
    """Time ``steps`` training steps of the script, then those of the bare loop."""

    def __init__(self, args):
        self.args = args
        self.seen = -1
        device = torch.device("cuda", torch.cuda.current_device())
        self.peak, _ = device_peak(device)
        nvml = Nvml.open(device)
        self.meter = None
        if nvml is not None and self.peak is not None and self.peak.clock:
            self.meter = TensorCoreMeter(nvml, self.peak.clock)

    def start_clock(self):
        self.start = now()
        if self.meter is not None:
            self.meter.read()  # start again

    def stop_clock(self):
        """Return seconds per step, and the utilization that the GPU measured."""
        step = (now() - self.start) / self.args.steps
        if self.meter is None:
            return step, None
        self.meter.sample_clock()
        measured = self.meter.read()
        return step, measured and round(100 * measured[0], 1)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.seen += 1
        if self.seen == self.args.warmup:
            self.start_clock()
        if self.meter is not None and self.seen % 10 == 0:
            self.meter.sample_clock()
        if self.seen == self.args.warmup + self.args.steps:
            self.report(trainer, pl_module, batch, *self.stop_clock())
            sys.stdout.flush()
            os._exit(0)  # skip the rest of the script, and its data workers

    def report(self, trainer, pl_module, batch, step, tfu):
        batch = copy_batch(batch)
        batch["batch_idx"] = 0
        forward = getattr(pl_module, "_forward_without_probes", pl_module.forward)
        optimizer = trainer.optimizers[0]
        pl_module.log = pl_module.log_dict = lambda *args, **kwargs: None

        def bare_step():
            with trainer.precision_plugin.train_step_context():
                loss = forward(copy_batch(batch), "fit")["loss"]
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        for _ in range(10):
            bare_step()
        self.start_clock()
        for i in range(self.args.steps):
            bare_step()
            if self.meter is not None and i % 10 == 0:
                self.meter.sample_clock()
        bound, bound_tfu = self.stop_clock()
        with TrainingFlopCounter() as counter:
            bare_step()

        size = trainer.train_dataloader.batch_size
        peak = self.peak and self.peak.tflops * 1e12
        flops = counter.total("model", bf16_equivalent=True)
        result = {
            "script": Path(self.args.script).stem,
            "backbone": self.args.backbone,
            "batch_size": size,
            "workers": trainer.train_dataloader.num_workers,
            "samples_per_sec": round(size / step),
            "step_ms": round(1e3 * step, 1),
            "bound_ms": round(1e3 * bound, 1),
            "mfu_pct": peak and round(100 * flops / step / peak, 1),
            "bound_mfu_pct": peak and round(100 * flops / bound / peak, 1),
            "pct_of_bound": round(100 * bound / step, 1),
            # Measured by the GPU; includes recomputed work and padding in kernels.
            "tfu_pct": tfu,
            "bound_tfu_pct": bound_tfu,
        }
        print("MFU_BOUND " + json.dumps(result))


def patch(args):
    """Add the callback, and apply the overrides, without editing the script."""
    trainer_init = pl.Trainer.__init__
    loader_init = torch.utils.data.DataLoader.__init__
    create_model = timm.create_model
    wrap_forward = spt.callbacks.OnlineProbe.wrap_forward

    def new_trainer_init(self, *a, **kwargs):
        kwargs["callbacks"] = [*(kwargs.get("callbacks") or []), Bound(args)]
        kwargs.update(max_epochs=100, limit_val_batches=0, num_sanity_val_steps=0)
        trainer_init(self, *a, **kwargs)

    @functools.wraps(loader_init)
    def new_loader_init(self, dataset, *a, **kwargs):
        if args.batch_size and "batch_size" in kwargs:
            kwargs["batch_size"] = args.batch_size
        if kwargs.pop("shuffle", False):  # no end of epoch while measuring
            kwargs["sampler"] = torch.utils.data.RandomSampler(
                dataset, replacement=True, num_samples=10**8
            )
        loader_init(self, dataset, *a, **kwargs)

    def new_create_model(name, *a, **kwargs):
        return create_model(args.backbone or name, *a, **kwargs)

    def new_wrap_forward(self, pl_module):
        if not hasattr(pl_module, "_forward_without_probes"):
            object.__setattr__(pl_module, "_forward_without_probes", pl_module.forward)
        return wrap_forward(self, pl_module)

    pl.Trainer.__init__ = new_trainer_init
    torch.utils.data.DataLoader.__init__ = new_loader_init
    timm.create_model = new_create_model
    spt.callbacks.OnlineProbe.wrap_forward = new_wrap_forward


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--backbone", help="timm name; replaces that of the script")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    patch(args)
    sys.argv = [args.script, *args.script_args]
    sys.path.insert(0, str(Path(args.script).resolve().parent))
    runpy.run_path(args.script, run_name="__main__")


if __name__ == "__main__":
    main()
