"""The learning rate of every batch, for each way to configure a scheduler.

``Module`` steps the schedulers itself. A wrong unit (batches instead of epochs, or the
reverse) raises no error: the learning rate stays close to constant for the whole run.
So these tests train for several epochs and compare the whole curve with a formula.
"""

import ast
import json
import math
import re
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


def test_plateau_is_refused_before_training():
    module = _module(scheduler="ReduceLROnPlateau", interval="epoch")
    with pytest.raises(NotImplementedError, match="ReduceLROnPlateau"):
        _fit(module)
    assert module.trainer.global_step == 0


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
