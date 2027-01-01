import math

import numpy as np
import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    LinearLR,
    MultiStepLR,
    SequentialLR,
    _LRScheduler,
)
import inspect
from functools import partial
from loguru import logger as logging
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from typing import Any, Union


def _num_scheduler_steps(
    trainer: Any, interval: str, frequency: int, scheduler_frequency: int = 1
):
    """Count how often ``Module`` steps a scheduler during the run.

    Args:
        trainer: The trainer that runs the module.
        interval: ``"step"`` (after each optimizer step) or ``"epoch"``.
        frequency: Number of batches per optimizer step.
        scheduler_frequency: Number of intervals per scheduler step.

    Returns:
        The number of scheduler steps, or ``None`` if the trainer does not know it.
    """
    total = getattr(trainer, "estimated_stepping_batches", None)
    if interval == "step" and frequency == scheduler_frequency == 1:
        return total
    if trainer.train_dataloader is None:  # only max_steps is set: not loaded yet
        trainer.fit_loop.setup_data()
    batches = trainer.num_training_batches
    per_epoch = math.inf if batches == math.inf else max(1, batches // frequency)
    epochs = trainer.max_epochs if trainer.max_epochs > 0 else math.inf
    # ``max_steps`` counts optimizer steps
    max_steps = trainer.max_steps if trainer.max_steps > 0 else math.inf
    if interval == "step":
        updates = min(epochs * per_epoch, max_steps)
        if updates == math.inf:
            return total
        if per_epoch == math.inf:
            return math.ceil(updates / scheduler_frequency)
        # The count starts again in each epoch, as for ``frequency``
        full, last = divmod(updates - 1, per_epoch)
        steps = full * (per_epoch // scheduler_frequency)
        return steps + math.ceil((last + 1) / scheduler_frequency)
    if max_steps < math.inf and per_epoch < math.inf:
        epochs = min(epochs, math.ceil(max_steps / per_epoch))
    if epochs == math.inf:
        logging.warning(
            "! The number of epochs is unknown, so the scheduler has no default "
            'length. Set its length, or use "interval": "step".'
        )
        return epochs
    # A warmup takes one epoch at least, and the decay another one.
    return max(math.ceil(epochs / scheduler_frequency), 2)


def _warmup_steps(total, fraction: float) -> int:
    return max(1, int(fraction * (1 if total is None else total)))


def _one_cycle_defaults(module, opt, length, interval):
    total = length()
    max_epochs = getattr(module.trainer, "max_epochs", 1)
    # ``max_epochs`` is -1 if only ``max_steps`` is set
    pct_start = min(10 / max_epochs, 0.01) if max_epochs > 0 else 0.01
    if interval == "epoch" or 0 < pct_start * total <= 1:
        # The peak is at step ``pct_start * total_steps - 1``. Torch divides by zero if
        # that is the first step or the last one, so leave a step on each side.
        total = max(total, 3)
        pct_start = (_warmup_steps(total, 0.01) + 1) / total
    return {
        "max_lr": opt.param_groups[0]["lr"],
        "total_steps": total,
        "pct_start": pct_start,
    }


# Default parameter factories for common schedulers (both torch and custom)
# These callables receive the calling module (for trainer context), the optimizer, a
# function that returns how often the scheduler will step, and its interval
DEFAULT_SCHEDULER_FACTORIES = {
    # torch schedulers
    "CosineAnnealingLR": lambda module, opt, length, interval: {"T_max": length()},
    "OneCycleLR": _one_cycle_defaults,
    "StepLR": lambda module, opt, length, interval: {"step_size": 30, "gamma": 0.1},
    "ExponentialLR": lambda module, opt, length, interval: {"gamma": 0.9},
    "ReduceLROnPlateau": lambda module, opt, length, interval: {
        "mode": "min",
        "patience": 10,
        "factor": 0.1,
    },
    "LinearLR": lambda module, opt, length, interval: {},
    "ConstantLR": lambda module, opt, length, interval: {},
    # custom schedulers (defined below)
    "LinearWarmup": lambda module, opt, length, interval: {
        "total_steps": length(),
        "start_factor": 0.01,
        "peak_step": _warmup_steps(length(), 0.01),
    },
    "LinearWarmupCosineAnnealing": lambda module, opt, length, interval: {
        "total_steps": length(),
        "start_factor": 0.01,
        "end_lr": 0.0,
        "peak_step": _warmup_steps(length(), 0.01),
    },
    "LinearWarmupCyclicAnnealing": lambda module, opt, length, interval: {
        "total_steps": length(),
        "start_factor": 0.01,
        "peak_step": _warmup_steps(length(), 0.1),
    },
    "LinearWarmupThreeStepsAnnealing": lambda module, opt, length, interval: {
        "total_steps": length(),
        "start_factor": 0.001,
        "gamma": 0.3,
        "peak_step": _warmup_steps(length(), 0.05),
    },
    "LinearWarmupCosineAnnealingLR": lambda module, opt, length, interval: {
        "warmup_steps": _warmup_steps(length(), 0.01),
        "max_steps": length(),
        "warmup_start_lr": 0.0,
        "eta_min": 0.0,
    },
}


def _build_default_params(
    name: str,
    module,
    optimizer,
    interval: str = "step",
    frequency: int = 1,
    scheduler_frequency: int = 1,
):
    factory = DEFAULT_SCHEDULER_FACTORIES.get(name)
    if factory is None:
        return {}
    params = factory(
        module,
        optimizer,
        lambda: _num_scheduler_steps(
            module.trainer, interval, frequency, scheduler_frequency
        ),
        interval,
    )
    if interval == "epoch" and {"peak_step", "warmup_steps", "pct_start"} & set(params):
        logging.warning(
            f"! {name} with interval='epoch': the whole first epoch trains at the "
            "starting learning rate, which is close to zero. Use interval='step' to "
            "warm up within the epoch."
        )
    # Remove None in case trainer context is missing
    return {k: v for k, v in params.items() if v is not None}


def _schedule_length(scheduler) -> Any:
    """Return after how many steps a schedule ends, or ``None`` if it has no end."""
    if isinstance(scheduler, SequentialLR):
        last = _schedule_length(scheduler._schedulers[-1])
        return None if last is None else scheduler._milestones[-1] + last
    if isinstance(scheduler, MultiStepLR):
        return max(scheduler.milestones, default=None)
    for name in ("T_max", "total_steps", "max_steps"):
        length = getattr(scheduler, name, None)
        if length is not None:
            return length
    return None


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: Union[str, dict, partial, type],
    module: Any = None,
    interval: str = "step",
    frequency: int = 1,
    scheduler_frequency: int = 1,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a learning rate scheduler with flexible configuration.

    This function provides a unified way to create schedulers from various configuration formats,
    used by both Module and OnlineProbe for consistency.

    Args:
        optimizer: The optimizer to attach the scheduler to
        scheduler_config: Can be:
            - str: Name of scheduler (e.g., "CosineAnnealingLR")
            - dict: {"type": "CosineAnnealingLR", "T_max": 1000, ...}
            - partial: Pre-configured scheduler (e.g., partial(CosineAnnealingLR, T_max=1000))
            - class: Direct scheduler class (will use smart defaults)
        module: Optional module instance for accessing trainer properties (for smart defaults)
        interval: When the scheduler steps: ``"step"`` (after each optimizer step) or
            ``"epoch"``. The smart defaults count their lengths in this unit. Lengths
            that you give are used unchanged.
        frequency: Number of batches per optimizer step (for smart defaults)
        scheduler_frequency: Number of intervals per scheduler step (for smart defaults)

    Returns:
        Configured scheduler instance

    Examples:
        >>> # Simple string (uses smart defaults)
        >>> scheduler = create_scheduler(opt, "CosineAnnealingLR")

        >>> # With custom parameters
        >>> scheduler = create_scheduler(
        ...     opt, {"type": "StepLR", "step_size": 30, "gamma": 0.1}
        ... )

        >>> # Using partial for full control
        >>> from functools import partial
        >>> scheduler = create_scheduler(
        ...     opt, partial(torch.optim.lr_scheduler.ExponentialLR, gamma=0.95)
        ... )
    """
    # partial -> call directly
    # Handle Hydra config objects
    if hasattr(scheduler_config, "_target_"):
        logging.info("\tUser provided a Hydra object, instantiating with optimizer!!")
        return instantiate(scheduler_config, optimizer=optimizer, _convert_="object")
    elif isinstance(scheduler_config, partial):
        # It's a functools.partial (duck-typing), call with optimizer
        logging.info("\tUser provided a partial function, calling with optimizer!!")
        return scheduler_config(optimizer)
    elif isinstance(scheduler_config, type):
        scheduler_type = scheduler_config.__name__
        params = {}
    elif callable(scheduler_config):
        # Get the signature of the original function
        signature = inspect.signature(scheduler_config)
        # Count the total parameters in the function
        num_args = len(signature.parameters)

        if num_args == 1:
            logging.info(
                "\tUser provided a callable with one arg, calling with optimizer!!"
            )
            return scheduler_config(optimizer)
        elif num_args == 2:
            logging.info(
                "\tUser provided a callable with two args, calling with optimizer, module!!"
            )
            return scheduler_config(optimizer, module)
        else:
            raise NotImplementedError("Not more than 2 args in your lambda scheduler")
    elif isinstance(scheduler_config, (dict, DictConfig)):
        logging.info("\tUser provided a dict")
        # Convert DictConfig to dict if needed
        if isinstance(scheduler_config, DictConfig):
            cfg = OmegaConf.to_container(scheduler_config, resolve=True)
        else:
            cfg = dict(scheduler_config)
        scheduler_type = cfg.pop("type", "CosineAnnealingLR")
        if type(scheduler_type) is not str:
            raise ValueError(
                "When using a dict specification for scheduler"
                "the value of `type` must be a string! got"
                f"{scheduler_type}"
            )
        if scheduler_type == "ReduceLROnPlateau":
            cfg.pop("monitor", None)  # for ``Module``, which passes the metric
        params = cfg
    elif isinstance(scheduler_config, str):
        logging.info("\tUser provided a str (name)")
        scheduler_type = scheduler_config
        params = {}
    else:
        raise TypeError(
            "scheduler_config must be a scheduler name, dict, class, or callable; "
            f"got {type(scheduler_config).__name__}"
        )
    if isinstance(scheduler_config, type):
        fn = scheduler_config
    elif hasattr(torch.optim.lr_scheduler, scheduler_type):
        fn = getattr(torch.optim.lr_scheduler, scheduler_type)
    elif scheduler_type in globals():
        fn = globals()[scheduler_type]
    else:
        raise ValueError(
            f"Scheduler '{scheduler_type}' not found in torch.optim.lr_scheduler or stable_pretraining.optim.lr_scheduler."
        )
    # If no params provided, use smart defaults if known
    if not params:
        name = fn.__name__ if hasattr(fn, "__name__") else str(fn)
        try:
            params = _build_default_params(
                name, module, optimizer, interval, frequency, scheduler_frequency
            )
        except Exception:
            params = {}

    # Instantiate. Works for both torch classes and our function factories.
    return fn(optimizer, **params)


class CosineDecayer:
    """Apply cosine decay with multiple cycles for learning rate scheduling.

    This class implements a cosine decay function with multiple cycles that can be used
    as a learning rate scheduler. The decay follows a cosine curve with additional
    cyclic variations.

    Args:
        total_steps (int): Total number of training steps.
        n_cycles (int, optional): Number of cycles in the cosine decay. Defaults to 3.
        gamma (float, optional): Gamma parameter for cycle amplitude. Defaults to 0.2.

    Example:
        >>> decayer = CosineDecayer(total_steps=1000, n_cycles=3)
        >>> lr_factor = decayer(step=500)
    """

    def __init__(self, total_steps, n_cycles=3, gamma=0.2):
        self.total_steps = total_steps
        self.n_cycles = n_cycles

    def __call__(self, step):
        """Compute the learning rate factor for the given step.

        Args:
            step (int): Current training step.

        Returns:
            float: Learning rate multiplier factor.
        """
        alpha = 1 - step / self.total_steps
        cycle = 1 + np.sin(self.n_cycles * 2 * np.pi * step / self.total_steps) / 2
        return alpha * cycle


def LinearWarmup(optimizer, total_steps, start_factor=0.01, peak_step=0.1):
    """Create a linear warmup learning rate scheduler.

    This function creates a linear warmup scheduler that gradually increases the
    learning rate from a small value to the full learning rate over a specified
    number of steps.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule.
        total_steps (int): Total number of training steps.
        start_factor (float, optional): Initial learning rate factor. Defaults to 0.01.
        peak_step (float, optional): Step at which warmup peaks (as fraction of total_steps).
                                   Defaults to 0.1.

    Returns:
        torch.optim.lr_scheduler.LinearLR: Linear warmup scheduler.

    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> scheduler = LinearWarmup(optimizer, total_steps=1000, start_factor=0.01)
    """
    if peak_step < 1:
        peak_step = int(peak_step * total_steps)
    warmup = LinearLR(optimizer, start_factor, total_iters=peak_step)
    return warmup


def LinearWarmupCosineAnnealing(
    optimizer, total_steps, start_factor=0.01, end_lr=0.0, peak_step=0.01
):
    """Combine linear warmup with cosine annealing decay.

    This function creates a scheduler that first linearly warms up the learning rate,
    then applies cosine annealing decay. This is commonly used in self-supervised
    learning to achieve better convergence.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule.
        total_steps (int): Total number of training steps.
        start_factor (float, optional): Initial learning rate factor for warmup. Defaults to 0.01.
        end_lr (float, optional): Final learning rate after annealing. Defaults to 0.0.
        peak_step (float, optional): Step at which warmup ends (as fraction of total_steps).
                                   Defaults to 0.01.

    Returns:
        torch.optim.lr_scheduler.SequentialLR: Combined warmup and annealing scheduler.

    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> scheduler = LinearWarmupCosineAnnealing(optimizer, total_steps=1000)
    """
    if peak_step < 1:
        peak_step = int(peak_step * total_steps)
    warmup = LinearLR(optimizer, start_factor, total_iters=peak_step)
    anneal = CosineAnnealingLR(optimizer, T_max=total_steps - peak_step, eta_min=end_lr)
    scheduler = SequentialLR(
        optimizer,
        [warmup, anneal],
        milestones=[peak_step],
    )
    return scheduler


def LinearWarmupCyclicAnnealing(
    optimizer, total_steps, start_factor=0.01, peak_step=0.1
):
    """Combine linear warmup with cyclic cosine annealing.

    This function creates a scheduler that combines linear warmup with cyclic cosine
    annealing. The cyclic annealing provides multiple learning rate cycles which can
    help escape local minima during training.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule.
        total_steps (int): Total number of training steps.
        start_factor (float, optional): Initial learning rate factor for warmup. Defaults to 0.01.
        peak_step (float, optional): Step at which warmup ends (as fraction of total_steps).
                                   Defaults to 0.1.

    Returns:
        torch.optim.lr_scheduler.SequentialLR: Combined warmup and cyclic annealing scheduler.

    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> scheduler = LinearWarmupCyclicAnnealing(optimizer, total_steps=1000)
    """
    if peak_step < 1:
        peak_step = int(peak_step * total_steps)

    warmup = LinearLR(optimizer, start_factor, total_iters=peak_step)
    decay = LambdaLR(optimizer, CosineDecayer(total_steps - peak_step))
    scheduler = SequentialLR(
        optimizer,
        [warmup, decay],
        milestones=[peak_step],
    )
    return scheduler


def LinearWarmupThreeStepsAnnealing(
    optimizer, total_steps, start_factor=0.001, gamma=0.3, peak_step=0.05
):
    """Combine linear warmup with a three-step learning rate annealing.

    This function creates a scheduler that combines linear warmup with a three-step
    annealing schedule. The annealing reduces the learning rate at three predefined
    milestones, which can help with fine-tuning and convergence.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule.
        total_steps (int): Total number of training steps.
        start_factor (float, optional): Initial learning rate factor for warmup. Defaults to 0.001.
        gamma (float, optional): Multiplicative factor for learning rate reduction. Defaults to 0.3.
        peak_step (float, optional): Step at which warmup ends (as fraction of total_steps).
                                   Defaults to 0.05.

    Returns:
        torch.optim.lr_scheduler.SequentialLR: Combined warmup and three-step annealing scheduler.

    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> scheduler = LinearWarmupThreeStepsAnnealing(optimizer, total_steps=1000)
    """
    if peak_step < 1:
        peak_step = int(peak_step * total_steps)
    warmup = LinearLR(optimizer, start_factor, total_iters=peak_step)
    anneal = MultiStepLR(
        optimizer,
        milestones=[
            int((total_steps - peak_step) * 0.4),
            int((total_steps - peak_step) * 0.6),
            int((total_steps - peak_step) * 0.8),
        ],
        gamma=gamma,
    )
    scheduler = SequentialLR(
        optimizer,
        [warmup, anneal],
        milestones=[peak_step],
    )
    return scheduler


class LinearWarmupCosineAnnealingLR(_LRScheduler):
    """Learning rate scheduler with linear warmup followed by cosine annealing.

    This scheduler implements a custom learning rate schedule that combines linear
    warmup with cosine annealing. It provides more control over the warmup and
    annealing phases compared to the factory function approach.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule.
        warmup_steps (int): Number of steps for linear warmup.
        max_steps (int): Total number of training steps.
        warmup_start_lr (float, optional): Starting learning rate for warmup. Defaults to 0.0.
        eta_min (float, optional): Minimum learning rate after annealing. Defaults to 0.0.
        last_epoch (int, optional): The index of last epoch. Defaults to -1.

    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> scheduler = LinearWarmupCosineAnnealingLR(
        ...     optimizer, warmup_steps=100, max_steps=1000
        ... )
    """

    def __init__(
        self,
        optimizer,
        warmup_steps,
        max_steps,
        warmup_start_lr=0.0,
        eta_min=0.0,
        last_epoch=-1,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super(LinearWarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        """Compute the learning rate for the current epoch.

        Returns:
            list: List of learning rates for each parameter group.
        """
        if self.last_epoch < self.warmup_steps:
            return [
                (
                    self.warmup_start_lr
                    + (base_lr - self.warmup_start_lr)
                    * self.last_epoch
                    / self.warmup_steps
                )
                for base_lr in self.base_lrs
            ]
        else:
            return [
                self.eta_min
                + (base_lr - self.eta_min)
                * (
                    1
                    + math.cos(
                        math.pi
                        * (self.last_epoch - self.warmup_steps)
                        / (self.max_steps - self.warmup_steps)
                    )
                )
                / 2
                for base_lr in self.base_lrs
            ]
