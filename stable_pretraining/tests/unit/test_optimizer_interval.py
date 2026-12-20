"""Regression tests for the per-optimizer ``interval`` knob.

Invariant: ``Module`` runs with ``automatic_optimization = False``, so Lightning
never steps schedulers itself and the ``interval`` key of the scheduler config
is inert. ``Module`` therefore owns the stepping:

* ``interval="step"``  -> ``scheduler.step()`` once per optimizer step
  (:meth:`Module.training_step`), i.e. ``n_batches * n_epochs`` calls.
* ``interval="epoch"`` -> ``scheduler.step()`` once per epoch
  (:meth:`Module.on_train_epoch_end`), i.e. ``n_epochs`` calls.

Regression for the bug where ``interval`` was forwarded to the Lightning
scheduler config and never read, so ``"epoch"`` silently behaved like
``"step"``: ``CosineAnnealingLR(T_max=max_epochs)`` then completed a full
cosine cycle every ``2 * T_max`` batches instead of decaying once over the run.

The epoch step is deliberately not gated by the per-optimizer ``frequency``
(see ``test_epoch_interval_survives_frequency``): respecting ``frequency`` there
would silently drop an epoch's single step whenever the last batch of the epoch
falls off a frequency boundary.
"""

import lightning as pl
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt

N_BATCHES = 12  # per epoch — odd-friendly when combined with frequency=2
N_EPOCHS = 3


class _TinyDS(Dataset):
    """Fixed-length toy dataset: one scalar ``x`` per sample."""

    def __init__(self, n: int = N_BATCHES):
        self.x = torch.arange(n, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i]}


def _fwd(self, batch, stage):
    return {"loss": self.backbone(batch["x"].unsqueeze(-1)).pow(2).mean()}


def _fwd_two(self, batch, stage):
    """Two-stage forward so both ``backbone`` and ``projector`` get gradients."""
    out = self.projector(self.backbone(batch["x"].unsqueeze(-1)))
    return {"loss": out.pow(2).mean()}


class _CountingScheduler:
    """``create_scheduler`` factory that records every ``step()`` call.

    Returns a real ``CosineAnnealingLR`` with its ``step`` wrapped, so the test
    observes the calls the library actually makes without mocking the scheduler
    contract.
    """

    def __init__(self):
        self.calls = []
        self.optimizer = None

    def __call__(self, optimizer, module):
        self.optimizer = optimizer
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=4, eta_min=1e-6
        )
        original_step = sched.step

        def step(*args, **kwargs):
            self.calls.append(module.trainer.current_epoch)
            return original_step(*args, **kwargs)

        sched.step = step
        return sched


def _trainer(epochs: int = N_EPOCHS) -> pl.Trainer:
    return pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )


def _single_optim(interval: str, scheduler, frequency: int = 1) -> dict:
    return {
        "optimizer": {"type": "AdamW", "lr": 1e-4},
        "scheduler": scheduler,
        "interval": interval,
        "frequency": frequency,
    }


def _named_optim(interval: str, scheduler, frequency: int = 1) -> dict:
    """Single optimizer, but in the named ``{name: {...}}`` config form.

    Takes the multi-optimizer branch of ``configure_optimizers`` (there is no
    top-level ``"optimizer"`` key), so the interval is registered per name
    there instead of via the flat ``on_train_start`` fallback.
    """
    return {
        "enc": {
            "modules": r"^backbone(\.|$)",
            "optimizer": {"type": "AdamW", "lr": 1e-4},
            "scheduler": scheduler,
            "interval": interval,
            "frequency": frequency,
        }
    }


def _two_optim(enc_interval: str, head_interval: str, enc_sched, head_sched) -> dict:
    """Two optimizers with disjoint params and independent intervals."""
    return {
        "enc": {
            "modules": r"^backbone(\.|$)",
            "optimizer": {"type": "AdamW", "lr": 1e-4},
            "scheduler": enc_sched,
            "interval": enc_interval,
        },
        "head": {
            "modules": r"^projector(\.|$)",
            "optimizer": {"type": "AdamW", "lr": 1e-4},
            "scheduler": head_sched,
            "interval": head_interval,
        },
    }


def _fit(
    optim: dict,
    epochs: int = N_EPOCHS,
    forward=_fwd,
    projector: nn.Module | None = None,
) -> spt.Module:
    kwargs = {"projector": projector} if projector is not None else {}
    module = spt.Module(
        forward=forward,
        hparams={},
        backbone=nn.Linear(1, 1),
        optim=optim,
        **kwargs,
    )
    loader = DataLoader(_TinyDS(), batch_size=1, shuffle=False)
    _trainer(epochs).fit(module, loader)
    return module


@pytest.mark.unit
class TestSchedulerInterval:
    """``interval`` must select the stepping granularity, per optimizer."""

    def test_single_optimizer_step_interval(self):
        """``interval="step"`` -> one scheduler step per batch."""
        sched = _CountingScheduler()
        _fit(_single_optim("step", sched))
        assert len(sched.calls) == N_BATCHES * N_EPOCHS

    def test_single_optimizer_epoch_interval(self):
        """``interval="epoch"`` -> exactly one scheduler step per epoch."""
        sched = _CountingScheduler()
        _fit(_single_optim("epoch", sched))
        assert len(sched.calls) == N_EPOCHS
        # stepped at the end of each epoch, in order
        assert sched.calls == list(range(N_EPOCHS))

    def test_named_config_step_interval(self):
        """The ``{name: {...}}`` config form reads ``interval`` per name."""
        sched = _CountingScheduler()
        _fit(_named_optim("step", sched))
        assert len(sched.calls) == N_BATCHES * N_EPOCHS

    def test_named_config_epoch_interval(self):
        """Same, for ``"epoch"``: no reliance on the flat-config fallback."""
        sched = _CountingScheduler()
        _fit(_named_optim("epoch", sched))
        assert len(sched.calls) == N_EPOCHS

    def test_two_optimizer_mixed_intervals(self):
        """Each optimizer follows its own interval, keyed by name.

        With two optimizers the index -> name mapping must stay aligned across
        ``optimizers()`` and ``lr_schedulers()``; a shared/global interval would
        collapse both to the same cadence.
        """
        enc = _CountingScheduler()
        head = _CountingScheduler()
        module = _fit(
            _two_optim("step", "epoch", enc, head),
            forward=_fwd_two,
            projector=nn.Linear(1, 1),
        )

        assert len(enc.calls) == N_BATCHES * N_EPOCHS  # per optimizer step
        assert len(head.calls) == N_EPOCHS  # once per epoch
        assert module._optimizer_intervals == {"enc": "step", "head": "epoch"}

    def test_epoch_interval_survives_frequency(self):
        """``frequency > 1`` must not swallow the end-of-epoch step.

        With N_BATCHES odd relative to ``frequency``, a naive "last batch of the
        epoch" check inside the frequency-gated loop loses that epoch's step.
        """
        sched = _CountingScheduler()
        _fit(_single_optim("epoch", sched, frequency=2), epochs=3)
        assert len(sched.calls) == 3

    def test_step_interval_respects_frequency(self):
        """Step-interval schedulers step only on frequency boundaries."""
        sched = _CountingScheduler()
        _fit(_single_optim("step", sched, frequency=3))
        # 12 batches/epoch, frequency 3 -> 4 steps/epoch
        assert len(sched.calls) == (N_BATCHES // 3) * N_EPOCHS

    def test_interval_registered_per_optimizer_name(self):
        """``_optimizer_intervals`` mirrors ``_optimizer_frequencies`` storage."""
        module = _fit(_named_optim("epoch", _CountingScheduler()))
        assert module._optimizer_intervals == {"enc": "epoch"}

    def test_epoch_interval_decays_lr_once_per_epoch(self):
        """End-to-end: the LR follows the epoch schedule, not a per-batch sawtooth."""
        sched = _CountingScheduler()
        _fit(_single_optim("epoch", sched))

        # Reference: the same cosine schedule stepped exactly N_EPOCHS times.
        # ``ref_opt.step()`` first, mirroring the library's optimizer-then-
        # scheduler order — otherwise torch warns that the first LR value of
        # the schedule is being skipped.
        ref_param = nn.Parameter(torch.zeros(1))
        ref_opt = torch.optim.AdamW([ref_param], lr=1e-4)
        ref_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            ref_opt, T_max=4, eta_min=1e-6
        )
        for _ in range(N_EPOCHS):
            ref_opt.step()
            ref_sched.step()

        actual = sched.optimizer.param_groups[0]["lr"]
        assert actual == pytest.approx(ref_opt.param_groups[0]["lr"], rel=1e-6)
        assert actual < 1e-4  # it actually annealed
