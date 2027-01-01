"""The learning rate of every batch, for each way to configure a scheduler.

``Module`` steps the schedulers itself. A wrong unit (batches instead of epochs, or the
reverse) raises no error: the learning rate stays close to constant for the whole run.
So these tests train for several epochs and compare the whole curve with a formula.
"""

import ast
import json
import math
import re
from functools import partial
from pathlib import Path

import lightning as pl
import pytest
import torch
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, IterableDataset

import stable_pretraining as spt
from stable_pretraining.callbacks.utils import TrainableCallback
from stable_pretraining.config import instantiate_from_config

pytestmark = pytest.mark.regression

ROOT = Path(__file__).parents[3]
BATCHES, EPOCHS = 12, 5
SGD = {"type": "SGD", "lr": 1.0}


class _Curve(pl.Callback):
    """Record the learning rate that each batch trains with."""

    def __init__(self):
        self.lrs = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.lrs.append([opt.param_groups[0]["lr"] for opt in trainer.optimizers])

    def of(self, index=0):
        return [lrs[index] for lrs in self.lrs]


class _Probe(TrainableCallback):
    """A callback with its own optimizer, as ``OnlineProbe``."""

    def __init__(self, module, **kwargs):
        super().__init__(module, name="probe", optimizer=SGD, **kwargs)

    def configure_model(self, pl_module):
        return torch.nn.Linear(4, 1)


class _Unsized(IterableDataset):
    def __iter__(self):
        return iter([{"x": torch.ones(4)}] * BATCHES)


def _forward(self, batch, stage):
    out = self.backbone(batch["x"])
    for probe in self.callbacks_modules.values():
        out = out + probe(batch["x"])
    return {"loss": out.pow(2).mean()}


def _module(**optim):
    return spt.Module(
        forward=_forward,
        hparams={},
        backbone=torch.nn.Linear(4, 1),
        optim=optim.pop("config", None) or {"optimizer": SGD, **optim},
    )


def _trainer(curve, epochs=EPOCHS, **kwargs):
    return pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[curve],
        **kwargs,
    )


def _fit(module, epochs=EPOCHS, batches=BATCHES, data=None, ckpt_path=None, **kwargs):
    curve = _Curve()
    data = [{"x": torch.ones(4)}] * batches if data is None else data
    trainer = _trainer(curve, epochs, **kwargs)
    trainer.fit(module, DataLoader(data, batch_size=1), ckpt_path=ckpt_path)
    return curve, trainer


@pytest.fixture
def warnings():
    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    yield messages
    logger.remove(handler)


# The expected learning rate after ``t`` of ``n`` scheduler steps ------------------


def _cosine(t, n):
    return (1 + math.cos(math.pi * t / n)) / 2


def _warmup_cosine(t, n, start=0.01):
    peak = max(1, int(0.01 * n))
    if t < peak:
        return start + (1 - start) * t / peak
    return _cosine(t - peak, n - peak)


def _one_cycle(t, n):
    """Warm up for one step, from 1/25 to 1, then anneal to almost zero."""
    return 1 / 25 if t == 0 else 4e-6 + (1 - 4e-6) * _cosine(t - 1, n - 2)


def _three_steps(t, n):
    peak = max(1, int(0.05 * n))
    if t < peak:
        return 0.001 + 0.999 * t / peak
    return 0.3 ** sum(t - peak >= int((n - peak) * f) for f in (0.4, 0.6, 0.8))


DEFAULTS = {
    "CosineAnnealingLR": _cosine,
    "LinearWarmupCosineAnnealing": _warmup_cosine,
    "LinearWarmupCosineAnnealingLR": lambda t, n: _warmup_cosine(t, n, start=0.0),
    "LinearWarmupThreeStepsAnnealing": _three_steps,
}


def _expected(formula, interval, frequency):
    if interval == "epoch":
        return [formula(i // BATCHES, EPOCHS) for i in range(EPOCHS * BATCHES)]
    steps = EPOCHS * BATCHES // frequency
    return [formula(i // frequency, steps) for i in range(EPOCHS * BATCHES)]


@pytest.mark.parametrize("frequency", [1, 2])
@pytest.mark.parametrize("interval", ["step", "epoch"])
@pytest.mark.parametrize("name", DEFAULTS)
def test_default_length_covers_the_run(name, interval, frequency):
    """A scheduler without a length anneals over the whole run, in any unit."""
    module = _module(scheduler={"type": name}, interval=interval, frequency=frequency)
    curve = _fit(module)[0].of()
    assert curve == pytest.approx(
        _expected(DEFAULTS[name], interval, frequency), abs=1e-9
    )
    # The same, without the formulas
    assert max(curve) == pytest.approx(1.0)
    assert curve[-1] < (0.2 if interval == "epoch" else 0.05)


@pytest.mark.parametrize("frequency", [1, 2])
@pytest.mark.parametrize("interval", ["step", "epoch"])
@pytest.mark.parametrize("form", ["DictConfig", "named", "named DictConfig"])
def test_config_forms_agree(form, interval, frequency):
    """YAML configs are ``DictConfig`` objects, which are not dicts."""
    config = {
        "optimizer": SGD,
        "scheduler": {"type": "LinearWarmupCosineAnnealing"},
        "interval": interval,
        "frequency": frequency,
    }
    if "named" in form:
        config = {"main": {"modules": "backbone", **config}}
    if "DictConfig" in form:
        config = OmegaConf.create(config)
    module = _module(config=config)
    curve = _fit(module)[0].of()
    assert curve == pytest.approx(_expected(_warmup_cosine, interval, frequency))
    assert list(module._optimizer_frequencies.values()) == [frequency]


@pytest.mark.parametrize("interval", ["step", "epoch"])
def test_no_scheduler_is_a_cosine(interval):
    curve = _fit(_module(interval=interval))[0].of()
    assert curve == pytest.approx(_expected(_cosine, interval, 1), abs=1e-9)


@pytest.mark.parametrize(
    "interval,length", [("step", EPOCHS * BATCHES), ("epoch", EPOCHS)]
)
def test_explicit_length_is_in_units_of_the_interval(interval, length, warnings):
    module = _module(
        scheduler={"type": "CosineAnnealingLR", "T_max": length}, interval=interval
    )
    curve = _fit(module)[0].of()
    assert curve == pytest.approx(_expected(_cosine, interval, 1), abs=1e-9)
    assert not any("interval" in message for message in warnings)


def test_one_cycle_per_epoch():
    module = _module(scheduler="OneCycleLR", interval="epoch")
    curve = _fit(module)[0].of()
    assert curve == pytest.approx(_expected(_one_cycle, "epoch", 1))


@pytest.mark.parametrize("epochs", [1, 2, 100])
@pytest.mark.parametrize(
    "name", ["OneCycleLR", "LinearWarmupCyclicAnnealing", *DEFAULTS]
)
def test_epoch_defaults_work_for_any_number_of_epochs(name, epochs, warnings):
    """Short runs divided by zero, and ``OneCycleLR`` did with 100 steps."""
    module = _module(scheduler=name, interval="epoch")
    curve = _fit(module, epochs=epochs, batches=2)[0].of()
    assert len(curve) == 2 * epochs
    if epochs > 1 and (epochs, name) != (2, "LinearWarmupThreeStepsAnnealing"):
        assert max(curve) >= 0.99  # two epochs are too short for three drops
    warned = any("first epoch trains at the starting" in m for m in warnings)
    assert warned == (name != "CosineAnnealingLR")


@pytest.mark.parametrize(
    "interval,frequency,formula",
    [
        ("step", 2, lambda i: _cosine(i // 2, 15)),
        ("epoch", 1, lambda i: _cosine(i // BATCHES, 2)),
        ("epoch", 2, lambda i: _cosine(i // BATCHES, 3)),
    ],
)
@pytest.mark.parametrize("epochs", [-1, 50])
def test_max_steps_shortens_the_defaults(interval, frequency, formula, epochs):
    """``max_steps`` counts optimizer steps: 15 are 30 batches with frequency 2."""
    module = _module(interval=interval, frequency=frequency)
    curve = _fit(module, epochs=epochs, max_steps=15)[0].of()
    assert len(curve) == 15 * frequency
    assert curve == pytest.approx([formula(i) for i in range(len(curve))], abs=1e-9)


def test_epoch_default_works_without_a_dataset_length():
    curve = _fit(_module(interval="epoch"), data=_Unsized())[0].of()
    assert curve == pytest.approx(_expected(_cosine, "epoch", 1), abs=1e-9)


def test_callback_optimizers_step_per_batch():
    """``interval`` and ``frequency`` of the module are not those of its probes."""
    module = _module(interval="epoch", frequency=3)
    probe = _Probe(module, scheduler="CosineAnnealingLR", accumulate_grad_batches=2)
    curve, _ = _fit(module)
    assert module._callback_optimizer_names == {probe.name}
    assert curve.of(0) == pytest.approx(_expected(_cosine, "epoch", 1), abs=1e-9)
    assert curve.of(1) == pytest.approx(_expected(_cosine, "step", 2), abs=1e-9)


def test_second_fit_follows_the_new_interval():
    module = _module(interval="epoch")
    _fit(module)
    module.optim = {"optimizer": SGD, "interval": "step"}
    curve = _fit(module)[0].of()
    assert curve == pytest.approx(_expected(_cosine, "step", 1), abs=1e-9)


@pytest.mark.parametrize("named", [False, True])
def test_unknown_interval_is_refused(named):
    """It would never step the scheduler."""
    config = {"optimizer": SGD, "interval": "epochs"}
    if named:
        config = {"main": {"modules": "backbone", **config}}
    with pytest.raises(ValueError, match="must be 'step' or 'epoch', got 'epochs'"):
        _fit(_module(config=config))


@pytest.mark.parametrize(
    "scheduler",
    [
        {"type": "CosineAnnealingLR", "T_max": EPOCHS * BATCHES},
        {"type": "LinearWarmupCosineAnnealing", "total_steps": EPOCHS * BATCHES},
        {
            "type": "LinearWarmupCosineAnnealingLR",
            "warmup_steps": 2,
            "max_steps": EPOCHS * BATCHES,
        },
        {"type": "OneCycleLR", "max_lr": 1.0, "total_steps": EPOCHS * BATCHES},
        {"type": "MultiStepLR", "milestones": [BATCHES, EPOCHS * BATCHES]},
    ],
    ids=lambda scheduler: scheduler["type"],
)
def test_length_in_batches_with_epoch_interval_warns(scheduler, warnings):
    """Such configs worked while ``interval`` was ignored."""
    _fit(_module(scheduler=scheduler, interval="epoch"))
    messages = [m for m in warnings if "use interval='step'" in m]
    assert len(messages) == 1
    assert f"needs {EPOCHS * BATCHES} steps" in messages[0]
    assert f"only {EPOCHS} times" in messages[0]


SCHEDULERS = ["CosineAnnealingLR", "LinearWarmupCosineAnnealing"]


@pytest.mark.parametrize("stop", [2 * BATCHES, 2 * BATCHES + 5])
@pytest.mark.parametrize("name", SCHEDULERS)
def test_resume_continues_the_epoch_schedule(name, stop, tmp_path, warnings):
    """From the end of an epoch, and from the middle of one."""
    optim = {"scheduler": name, "interval": "epoch"}
    full = _fit(_module(**optim))[0].of()

    class _Save(pl.Callback):
        def on_train_batch_end(self, trainer, *args):
            if trainer.global_step == stop and stop % BATCHES:
                trainer.save_checkpoint(tmp_path / "last.ckpt")

    curve = _Curve()
    trainer = _trainer(curve)
    trainer.callbacks.append(_Save())
    if stop % BATCHES == 0:
        trainer.fit_loop.max_epochs = stop // BATCHES
    module = _module(**optim)
    if stop % BATCHES == 0:
        # Sized for the whole run, as if the job was stopped
        module.optim["scheduler"] = {"type": name, **_lengths(name, EPOCHS)}
    trainer.fit(module, DataLoader([{"x": torch.ones(4)}] * BATCHES, batch_size=1))
    if stop % BATCHES == 0:
        trainer.save_checkpoint(tmp_path / "last.ckpt")

    resumed = _fit(_module(**optim), ckpt_path=tmp_path / "last.ckpt")[0].of()
    assert resumed == pytest.approx(full[stop:], abs=1e-9)
    assert not any("ignored `interval`" in message for message in warnings)


def _lengths(name, total):
    if name == "CosineAnnealingLR":
        return {"T_max": total}
    return {"total_steps": total, "peak_step": 1}


@pytest.mark.parametrize("name", SCHEDULERS)
def test_old_checkpoint_keeps_stepping_per_batch(name, tmp_path, warnings):
    """Its state counts batches: per-epoch steps would freeze the learning rate."""
    full = _fit(_module(scheduler=name, interval="step"))[0].of()
    stop = 2 * BATCHES
    scheduler = {"type": name, **_lengths(name, EPOCHS * BATCHES)}
    old = _module(scheduler=scheduler, interval="step")
    _fit(old, epochs=2)[1].save_checkpoint(tmp_path / "old.ckpt")

    module = _module(scheduler=name, interval="epoch")
    resumed = _fit(module, ckpt_path=tmp_path / "old.ckpt")[0].of()
    assert resumed == pytest.approx(full[stop:], abs=1e-9)
    assert sum("ignored `interval`" in message for message in warnings) == 1


@pytest.mark.usefixtures("interaction_runtime")
def test_yaml_example_warms_up_and_anneals():
    """Build the example as ``spt run`` does, with a tiny model, data and schedule."""
    config = OmegaConf.load(ROOT / "examples/simclr_cifar10_config.yaml")
    scheduler = config.module.optim.scheduler
    assert (scheduler.warmup_steps, scheduler.max_steps) == (1960, 196000)
    scheduler.warmup_steps, scheduler.max_steps = 4, 3 * 8
    config.trainer = {
        "_target_": "lightning.Trainer",
        "max_epochs": 3,
        "accelerator": "cpu",
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "num_sanity_val_steps": 0,
        "limit_val_batches": 0,
        "callbacks": [{"_target_": f"{__name__}._Curve"}],
    }
    config.module.backbone = {
        "_target_": "torch.nn.Sequential",
        "_args_": [
            {"_target_": "torch.nn.Flatten"},
            {"_target_": "torch.nn.Linear", "in_features": 12, "out_features": 512},
        ],
    }
    for split in (config.data.train, config.data.val):
        split.batch_size, split.num_workers = 2, 0
        split.dataset = {"_target_": f"{__name__}._two_views"}
    manager = instantiate_from_config(config)
    manager()
    curve = next(c for c in manager.trainer.callbacks if isinstance(c, _Curve)).of()
    peak = config.module.optim.optimizer.lr
    warmup = [peak * t / 4 for t in range(4)]
    anneal = [peak * _cosine(t, 20) for t in range(20)]
    assert curve == pytest.approx(warmup + anneal)


def _two_views():
    views = [{"image": torch.randn(3, 2, 2), "label": 0} for _ in range(2)]
    return [{"views": views}] * 16


@pytest.mark.usefixtures("interaction_runtime")
@pytest.mark.parametrize("interval", ["step", "epoch"])
@pytest.mark.parametrize("from_trainer", [False, True])
def test_manager_accumulation_does_not_shorten_the_schedule(interval, from_trainer):
    """Accumulation comes from ``optim`` or, moved by ``Manager``, from the Trainer."""
    optim = {"optimizer": SGD, "interval": interval}
    if not from_trainer:
        optim["frequency"] = 3
    module = _module(config=OmegaConf.create(optim))
    curve = _Curve()
    trainer = _trainer(curve, accumulate_grad_batches=3 if from_trainer else 1)
    data = spt.data.DataModule(
        train=DataLoader([{"x": torch.ones(4)}] * BATCHES, batch_size=1)
    )
    spt.Manager(trainer=trainer, module=module, data=data)()
    assert trainer.global_step == EPOCHS * BATCHES // 3
    assert curve.of() == pytest.approx(_expected(_cosine, interval, 3), abs=1e-9)


def _recipes():
    """Yield ``(place, optimizer config)`` for each one in the repository, as AST."""
    sources = []
    for folder in ("benchmarks", "examples", "stable_pretraining/methods"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            sources.append((path, path.read_text()))
    for path in sorted((ROOT / "examples").rglob("*.ipynb")):
        cells = json.loads(path.read_text())["cells"]
        sources += [
            (path, "".join(c["source"])) for c in cells if c["cell_type"] == "code"
        ]
    readme = ROOT / "README.md"
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text(), re.DOTALL)
    sources += [(readme, block) for block in blocks]
    for path, source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:  # shortened code in the README, or notebook magics
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                config = _items(node)
                if {"optimizer", "scheduler"} <= set(config):
                    yield f"{path.relative_to(ROOT)}:{node.lineno}", config


def _items(node):
    return {
        key.value: value
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant)
    }


def _unit_error(config):
    """Explain why the scheduler and the interval of a recipe do not match, if so."""
    interval = ast.unparse(config["interval"]) if "interval" in config else "'step'"
    scheduler = config["scheduler"]
    options = _items(scheduler) if isinstance(scheduler, ast.Dict) else {}
    name = ast.unparse(options.get("type", scheduler))
    lengths = [
        ast.unparse(options[key])
        for key in ("T_max", "total_steps", "max_steps")
        if key in options
    ]
    in_epochs = [bool(re.fullmatch(r"([\w.]+[._])?epochs", x)) for x in lengths]
    if interval == "'epoch'":
        if "Warmup" in name or "OneCycle" in name:
            return "a warmup needs 'step'"
        if not all(in_epochs):
            return f"{lengths} must be a number of epochs"
    elif any(in_epochs):
        return f"{lengths} must be a number of optimizer steps"
    return None


def test_recipes_use_the_unit_of_their_interval():
    """Most recipes are too slow to train here, so only read them."""
    if not (ROOT / "benchmarks").is_dir():
        pytest.skip("needs the repository")
    recipes = list(_recipes())
    assert len(recipes) > 100
    errors = {place: _unit_error(config) for place, config in recipes}
    assert {place: error for place, error in errors.items() if error} == {}


@pytest.mark.parametrize(
    "recipe,wrong",
    [
        (
            "{'scheduler': {'type': 'LinearWarmupCosineAnnealing'}, 'interval': 'epoch'}",
            1,
        ),
        (
            "{'scheduler': {'type': 'LinearWarmupCosineAnnealing'}, 'interval': 'step'}",
            0,
        ),
        ("{'scheduler': {'T_max': args.epochs}, 'interval': 'epoch'}", 0),
        ("{'scheduler': {'T_max': args.epochs}, 'interval': 'step'}", 1),
        ("{'scheduler': {'T_max': max_epochs}}", 1),
        ("{'scheduler': {'T_max': epochs * len(loader)}, 'interval': 'step'}", 0),
        ("{'scheduler': {'T_max': epochs * len(loader)}, 'interval': 'epoch'}", 1),
    ],
)
def test_recipe_check_finds_wrong_units(recipe, wrong):
    config = _items(ast.parse(recipe, mode="eval").body)
    assert bool(_unit_error(config)) == bool(wrong)


# Schedulers that follow a metric -------------------------------------------------


PLATEAU = {"type": "ReduceLROnPlateau", "patience": 1, "factor": 0.1}
# Two epochs without progress divide the learning rate by 10
LOSSES = [3.0, 2.0, 2.0, 2.0, 1.0]
PLATEAU_LRS = [1.0, 1.0, 1.0, 1.0, 0.1]


def _metric_module(values, name="val_loss", stage="validate", **optim):
    """Log ``values[epoch]`` under ``name``."""

    def forward(self, batch, stage_):
        out = _forward(self, batch, stage_)
        if stage_ == stage:
            self.log(name, torch.tensor(values[self.current_epoch]), on_epoch=True)
        return out

    module = _module(**optim)
    module.forward = lambda batch, stage: forward(module, batch, stage)
    return module


def _fit_metric(module, epochs=EPOCHS, **kwargs):
    curve = _Curve()
    trainer = _trainer(curve, epochs, num_sanity_val_steps=0, **kwargs)
    loader = DataLoader([{"x": torch.ones(4)}] * 3, batch_size=1)
    return curve, trainer, loader


def _epoch_lrs(module, epochs=EPOCHS, ckpt_path=None, index=0, **kwargs):
    """Return the learning rate of each epoch, which must not change within it."""
    curve, trainer, loader = _fit_metric(module, epochs, **kwargs)
    trainer.fit(module, loader, loader, ckpt_path=ckpt_path)
    lrs = curve.of(index)
    assert lrs[0::3] == lrs[1::3] == lrs[2::3]
    return lrs[::3], trainer


@pytest.mark.parametrize(
    "optim",
    [
        {"scheduler": PLATEAU},
        {"scheduler": PLATEAU, "interval": "epoch"},
        {"scheduler": {**PLATEAU, "monitor": "acc"}},
        {"scheduler": PLATEAU, "monitor": "acc"},
        {"scheduler": PLATEAU, "monitor": "acc", "frequency": 2},
        {
            "scheduler": partial(
                torch.optim.lr_scheduler.ReduceLROnPlateau, patience=1, factor=0.1
            )
        },
        {
            "scheduler": lambda opt: torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, patience=1, factor=0.1
            )
        },
    ],
)
@pytest.mark.parametrize("form", ["dict", "DictConfig", "named"])
def test_plateau_follows_its_metric(optim, form, recwarn):
    name = "acc" if "acc" in str(optim) else "val_loss"
    config = {"optimizer": SGD, **optim}
    if form == "DictConfig":
        if callable(config["scheduler"]):
            pytest.skip("not possible in YAML")
        config = OmegaConf.create(config)
    elif form == "named":
        config = {"main": {"modules": "backbone", **config}}
    lrs, _ = _epoch_lrs(_metric_module(LOSSES, name, config=config))
    assert lrs == pytest.approx(PLATEAU_LRS)
    # Lightning says so about keys that it does not use
    assert not any("keys will be ignored" in str(w.message) for w in recwarn)


def test_plateau_from_a_hydra_target():
    config = OmegaConf.create(
        {
            "optimizer": SGD,
            "scheduler": {
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "patience": 1,
            },
            "monitor": "acc",
        }
    )
    lrs, _ = _epoch_lrs(_metric_module(LOSSES, "acc", config=config))
    assert lrs == pytest.approx(PLATEAU_LRS)


def test_plateau_defaults_wait_for_ten_epochs():
    module = _metric_module([1.0] * 13, scheduler="ReduceLROnPlateau")
    lrs, _ = _epoch_lrs(module, epochs=13)
    assert lrs == pytest.approx([1.0] * 12 + [0.1])


def test_plateau_can_maximize_a_training_metric():
    """The mean over the epoch, which is complete when the scheduler steps."""
    scheduler = {**PLATEAU, "mode": "max", "monitor": "train_acc"}
    values = [1.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    module = _metric_module(values, "train_acc", "fit", scheduler=scheduler)
    lrs, _ = _epoch_lrs(module, epochs=6)
    assert lrs == pytest.approx([1.0] * 5 + [0.1])


def test_plateau_per_step():
    """A training metric is new after each batch."""
    scheduler = {**PLATEAU, "monitor": "train"}
    module = _metric_module([1.0], "train", "fit", scheduler=scheduler, interval="step")
    curve, trainer, loader = _fit_metric(module, epochs=1)
    trainer.fit(module, DataLoader([{"x": torch.ones(4)}] * 6, batch_size=1))
    assert curve.of() == pytest.approx([1, 1, 1, 0.1, 0.1, 0.01])


def test_plateau_without_its_metric_lists_the_others():
    module = _metric_module(LOSSES, scheduler=PLATEAU, monitor="val_los")
    with pytest.raises(ValueError, match=r"'val_los'.*Available metrics: .*'val_loss'"):
        _epoch_lrs(module)


def test_plateau_with_rare_validation():
    """Without ``scheduler_frequency`` an old value would count as no progress."""
    optim = {"scheduler": PLATEAU, "scheduler_frequency": 2}
    values = [None, 3.0, None, 2.0, None, 2.0, None, 2.0, None, 2.0]
    module = _metric_module(values, **optim)
    lrs, _ = _epoch_lrs(module, epochs=10, check_val_every_n_epoch=2)
    assert lrs == pytest.approx([1.0] * 8 + [0.1] * 2)


def test_plateau_resumes_its_count(tmp_path):
    values = [1.0] * 6
    full, _ = _epoch_lrs(_metric_module(values, scheduler=PLATEAU), epochs=6)
    assert full == pytest.approx([1, 1, 1, 0.1, 0.1, 0.01])
    _, trainer = _epoch_lrs(_metric_module(values, scheduler=PLATEAU), epochs=2)
    trainer.save_checkpoint(tmp_path / "last.ckpt")
    module = _metric_module(values, scheduler=PLATEAU)
    resumed, _ = _epoch_lrs(module, epochs=6, ckpt_path=tmp_path / "last.ckpt")
    assert resumed == pytest.approx(full[2:])


def test_plateau_of_a_callback():
    """Independent of the module, which anneals per step here."""
    module = _metric_module(LOSSES, scheduler="ConstantLR")
    _Probe(module, scheduler={**PLATEAU, "monitor": "val_loss"})
    lrs, _ = _epoch_lrs(module, index=1)
    assert lrs == pytest.approx(PLATEAU_LRS)
    assert module._optimizer_intervals == {"default_0": "step", "probe": "epoch"}


class _RankModule(spt.Module):
    """Log a metric that only improves in the first process, without syncing it."""

    def forward(self, batch, stage):
        loss = self.backbone(batch["x"]).pow(2).mean()
        if stage == "validate":
            rank, epoch = self.trainer.global_rank, self.current_epoch
            value = torch.tensor(1.0 if rank else -float(epoch))
            self.log("val_loss", value, sync_dist=False)
        return {"loss": loss}


class _SaveCurve(_Curve):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def on_train_end(self, trainer, pl_module):
        torch.save(self.of(), self.path / f"{trainer.global_rank}.pt")


@pytest.mark.usefixtures("interaction_runtime")
def test_plateau_is_the_same_in_all_processes(tmp_path):
    """Different learning rates would silently pull the model copies apart."""
    optim = {"optimizer": SGD, "scheduler": PLATEAU}
    module = _RankModule(hparams={}, backbone=torch.nn.Linear(4, 1), optim=optim)
    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[_SaveCurve(tmp_path)],
    )
    loader = DataLoader([{"x": torch.ones(4)}] * 4, batch_size=1)
    trainer.fit(module, loader, loader)
    first, second = (torch.load(tmp_path / f"{rank}.pt") for rank in (0, 1))
    assert len(first) == 2 * EPOCHS
    # The mean improves, although the metric of the second process does not
    assert first == second == [1.0] * len(first)


# ``scheduler_frequency`` -----------------------------------------------------------


@pytest.mark.parametrize("form", ["dict", "DictConfig", "named"])
@pytest.mark.parametrize(
    "interval,frequency,every,steps",
    [
        ("step", 1, 3, [i // 3 for i in range(60)]),
        ("step", 2, 3, [i // 6 for i in range(60)]),
        # 12 batches are 2 scheduler steps, and the count restarts in each epoch
        ("step", 1, 5, [2 * (i // 12) + i % 12 // 5 for i in range(60)]),
        ("epoch", 1, 2, [i // 24 for i in range(60)]),
        ("epoch", 2, 2, [i // 24 for i in range(60)]),
    ],
)
def test_scheduler_frequency_skips_intervals(interval, frequency, every, steps, form):
    """And the default length still covers the run."""
    config = {
        "optimizer": SGD,
        "interval": interval,
        "frequency": frequency,
        "scheduler_frequency": every,
    }
    if form == "DictConfig":
        config = OmegaConf.create(config)
    elif form == "named":
        config = {"main": {"modules": "backbone", **config}}
    curve = _fit(_module(config=config))[0].of()
    total = steps[-1] + 1
    assert curve == pytest.approx([_cosine(t, total) for t in steps], abs=1e-9)


@pytest.mark.parametrize("epochs", [-1, 50])
def test_scheduler_frequency_with_max_steps(epochs):
    """20 steps are 12 in the first epoch, and 8 in the second one."""
    module = _module(interval="step", scheduler_frequency=5)
    curve = _fit(module, epochs=epochs, max_steps=20)[0].of()
    steps = [i // 5 if i < 12 else 2 + (i - 12) // 5 for i in range(20)]
    # Steps 10 and 11 already have the learning rate of the next scheduler step
    assert curve == pytest.approx([_cosine(t, steps[-1] + 1) for t in steps], abs=1e-9)


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", None])
def test_invalid_scheduler_frequency_is_refused(value):
    with pytest.raises(ValueError, match="must be a positive integer"):
        _fit(_module(scheduler_frequency=value))


# ``OneCycleLR`` -------------------------------------------------------------------


@pytest.mark.parametrize(
    "batches,epochs", [(99, 1), (100, 1), (20, 5), (3, 1), (50, 1)]
)
def test_one_cycle_warms_up_in_short_runs(batches, epochs):
    """It had no warmup below 100 steps, and divided by zero with 100."""
    module = _module(scheduler="OneCycleLR")
    curve = _fit(module, epochs=epochs, batches=batches)[0].of()
    total = batches * epochs
    assert curve == pytest.approx([_one_cycle(t, total) for t in range(total)])


@pytest.mark.parametrize("batches", [1, 2])
def test_one_cycle_runs_with_one_or_two_steps(batches):
    curve = _fit(_module(scheduler="OneCycleLR"), epochs=1, batches=batches)[0].of()
    assert curve == pytest.approx([1 / 25, 1.0][:batches])


def test_one_cycle_with_max_steps_only():
    """``max_epochs`` is then -1, which gave a negative warmup."""
    module = _module(scheduler="OneCycleLR")
    curve = _fit(module, epochs=-1, max_steps=30)[0].of()
    assert curve == pytest.approx([_one_cycle(t, 30) for t in range(30)])


def test_long_one_cycle_is_unchanged():
    curve = _fit(_module(scheduler="OneCycleLR"), batches=60)[0].of()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    reference = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1.0, total_steps=300, pct_start=0.01
    )
    expected = []
    for _ in range(300):
        expected.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        reference.step()
    assert curve == expected
