import copy
import inspect
import json
import os
import signal
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Union

import hydra
import lightning
import lightning as pl
import pandas as pd
import submitit
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from loguru import logger as logging

from .utils.distributed import get_rank, rank_zero_only, seed_everything
from omegaconf import DictConfig, OmegaConf

from . import WANDB_AVAILABLE
from ._config import get_config

if WANDB_AVAILABLE:
    import wandb
else:
    wandb = None

from .callbacks.checkpoint_sklearn import find_wandb_logger, _WANDB_RESUME_FILENAME
from .callbacks.checkpoint_trackio import _TRACKIO_RESUME_FILENAME
from .callbacks.checkpoint_swanlab import _SWANLAB_RESUME_FILENAME
from .loggers.trackio import find_trackio_logger
from .loggers.swanlab import find_swanlab_logger
from .utils import get_required_fn_parameters
from stable_pretraining.callbacks.utils import log_header
from stable_pretraining.utils.auto_precision import (
    set_precision,
    why_not_bf16,
)
from stable_pretraining.utils.error_handling import catch_errors_class


def print_logger_info(logger):
    if isinstance(logger, lightning.pytorch.loggers.logger.DummyLogger):
        log_header("DummyLogger")

    elif isinstance(logger, lightning.pytorch.loggers.tensorboard.TensorBoardLogger):
        log_header("TensorBoardLogger")
        logging.info(f"  root_dir: {logger.root_dir}")
        logging.info(f"  save_dir: {logger.save_dir}")
        logging.info(f"  log_dir: {logger.log_dir}")

    elif isinstance(logger, lightning.pytorch.loggers.csv_logs.CSVLogger):
        log_header("CSVLogger")
        logging.info(f"  root_dir: {logger.root_dir}")
        logging.info(f"  save_dir: {logger.save_dir}")
        logging.info(f"  log_dir: {logger.log_dir}")

    elif isinstance(logger, lightning.pytorch.loggers.wandb.WandbLogger):
        log_header("WandbLogger")
        logging.info(f"  init: {logger._wandb_init}")

    elif logger is None:
        logging.warning("! No logger used!")
    else:
        # Check for known loggers without importing at module level
        cls_name = type(logger).__name__
        if cls_name == "RegistryLogger":
            log_header("RegistryLogger")
            logging.info(f"  db_path: {logger._db.db_path}")
            logging.info(f"  run_id:  {logger.version}")
            if logger._tags:
                logging.info(f"  tags:    {logger._tags}")
        elif cls_name == "TrackioLogger":
            log_header("TrackioLogger")
            logging.info(f"  project: {logger._project}")
            logging.info(f"  name:    {logger._name}")
            if logger._group:
                logging.info(f"  group:   {logger._group}")
            logging.info(f"  resume:  {logger._resume}")
        elif cls_name == "SwanLabLogger":
            log_header("SwanLabLogger")
            init_cfg = getattr(logger, "_swanlab_init", {}) or {}
            logging.info(f"  project:         {init_cfg.get('project')}")
            logging.info(f"  experiment_name: {init_cfg.get('experiment_name')}")
            if init_cfg.get("group"):
                logging.info(f"  group:           {init_cfg.get('group')}")
            if init_cfg.get("id"):
                logging.info(f"  id:              {init_cfg.get('id')}")
            if init_cfg.get("mode"):
                logging.info(f"  mode:            {init_cfg.get('mode')}")
        else:
            logging.warning("! Unrecognized logger!")


def _describe_handler(handler) -> str:
    """Human-readable description of a signal handler — module, qualname, origin tag."""
    if handler is None:
        return "<None>"
    if handler == signal.SIG_DFL:
        return "SIG_DFL (default OS action — terminate process)"
    if handler == signal.SIG_IGN:
        return "SIG_IGN (ignored)"
    if not callable(handler):
        return repr(handler)
    mod = getattr(handler, "__module__", "?") or "?"
    qual = getattr(handler, "__qualname__", None) or getattr(
        handler, "__name__", repr(handler)
    )
    bound = getattr(handler, "__self__", None)
    if bound is not None:
        cls = type(bound).__name__
        mod = type(bound).__module__
        qual = f"{cls}.{getattr(handler, '__name__', qual)}"
    origin = ""
    if "submitit" in mod:
        origin = " [submitit]"
    elif "pytorch_lightning" in mod or "lightning" in mod:
        origin = " [lightning]"
    elif "stable_pretraining" in mod or qual.startswith(
        "_install_sigterm_preempt_handler"
    ):
        origin = " [spt]"
    return f"<{mod}.{qual}>{origin}"


def print_signal_info(label: str = "current"):
    """Dump the currently-bound signal handlers for the four signals we care about.

    ``label`` is folded into the section header so successive dumps are easy to
    distinguish in the log (e.g. ``"pre-fit"``, ``"post-fit"``). Signals that do
    not exist on the current platform (e.g. ``SIGUSR1``/``SIGUSR2``/``SIGCONT`` on
    Windows) are logged as unavailable rather than raising ``AttributeError``.
    """
    log_header(f"SignalHandlers ({label})")
    for sig_name in ("SIGUSR1", "SIGUSR2", "SIGCONT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            logging.info(f"  {sig_name:<8} → <unavailable on {os.name}>")
            continue
        logging.info(f"  {sig.name:<8} → {_describe_handler(signal.getsignal(sig))}")


class SIGTERMException(Exception):
    """Marker exception for SIGTERM-triggered preemption.

    Raised by the pre-fit SIGTERM handler only as a last-resort fallback
    when forwarding to submitit's USR signal fails. The normal path is
    silent: SIGTERM → forward to USR_SIG → submitit's
    ``SignalHandler.checkpoint_and_try_requeue`` runs requeue + sys.exit(-1).
    """


def _install_sigterm_preempt_handler() -> None:
    """Install a SIGTERM handler that triggers submitit's requeue.

    Why: PyTorch Lightning's ``_SignalConnector`` treats SIGTERM as a
    graceful stop — ``fit()`` returns normally, submitit sees a successful
    completion, and the job is *not* requeued. Submitit's own preempt path
    is bound to ``SIGUSR2`` (or ``$SUBMITIT_PREEMPT_SIGNAL``); when SLURM
    sends SIGTERM directly (e.g., short grace period, ``scancel`` during
    preempt) the requeue mechanism never fires.

    Fix: install our SIGTERM handler at the top of ``Manager.__init__`` so
    it's already in place during the long data/DDP/hydra setup window
    (where SLURM frequently delivers SIGTERM under cluster contention).
    Later, when ``Trainer.fit()`` runs, Lightning's
    ``_SignalConnector.register_signal_handlers`` appends it to the
    composed chain (see ``signal_connector.py``: it preserves an existing
    SIGTERM handler) — and Lightning leaves submitit's USR_SIG handler in
    place because it skips USR registration when one already exists. Our
    handler forwards SIGTERM to USR_SIG, which causes submitit's
    ``checkpoint_and_try_requeue`` to fire on the next interpreter tick.

    No-op outside SLURM (handler is only useful when submitit installed a
    USR_SIG handler upstream).
    """
    log_header("SIGTERM preempt handler — install")
    job_id = os.environ.get("SLURM_JOB_ID")
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    proc_id = os.environ.get("SLURM_PROCID", "?")
    node_id = os.environ.get("SLURM_NODEID", "?")
    logging.info(f"  SLURM_JOB_ID         = {job_id!r}")
    logging.info(f"  SLURM_RESTART_COUNT  = {restart!r}")
    logging.info(f"  SLURM_PROCID         = {proc_id!r}")
    logging.info(f"  SLURM_NODEID         = {node_id!r}")
    if job_id is None:
        logging.info(
            "  → not under SLURM (SLURM_JOB_ID unset); leaving SIGTERM handler "
            "as-is. Forwarding to submitit's USR signal would be a no-op since "
            "submitit isn't running upstream."
        )
        return

    preempt_env = os.environ.get("SUBMITIT_PREEMPT_SIGNAL")
    try:
        usr_sig = submitit.JobEnvironment._usr_sig()
        usr_src = (
            f"$SUBMITIT_PREEMPT_SIGNAL={preempt_env!r}"
            if preempt_env
            else "submitit default (USR2)"
        )
    except Exception as e:
        usr_sig = getattr(signal, "SIGUSR2", None)
        if usr_sig is None:
            logging.warning(
                f"  ! submitit query failed ({e!r}) and SIGUSR2 is unavailable on {os.name}; "
                "leaving SIGTERM handler unchanged."
            )
            return
        usr_src = f"fallback to SIGUSR2 (submitit query failed: {e!r})"
    try:
        usr_sig_enum = signal.Signals(usr_sig)
        prior_usr = signal.getsignal(usr_sig)
    except (ValueError, OSError, TypeError) as sig_err:
        logging.warning(
            f"  ! submitit preempt signal {usr_sig!r} is unsupported on {os.name} ({sig_err!r}); "
            "leaving SIGTERM handler unchanged."
        )
        return

    logging.info(
        f"  submitit preempt signal = {usr_sig_enum.name} "
        f"(signum={int(usr_sig)}; source: {usr_src})"
    )

    prior_term = signal.getsignal(signal.SIGTERM)
    logging.info(f"  prior SIGTERM handler   = {_describe_handler(prior_term)}")
    logging.info(
        f"  prior {usr_sig_enum.name} handler   = {_describe_handler(prior_usr)}"
    )
    if not callable(prior_usr):
        logging.warning(
            f"  ! {usr_sig_enum.name} has no callable handler — "
            "submitit may not have installed its SignalHandler yet. Forwarding "
            "SIGTERM to it will hit the OS default action instead of "
            "checkpoint_and_try_requeue. Requeue will likely NOT happen."
        )

    def _handler(signum, frame):
        # Signal handlers run between Python bytecodes — keep work minimal.
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = str(signum)
        try:
            host = os.uname().nodename
        except Exception:
            host = "?"
        rank = os.environ.get(
            "SLURM_PROCID", os.environ.get("LOCAL_RANK", os.environ.get("RANK", "?"))
        )
        ts = datetime.now().isoformat(timespec="seconds")
        logging.warning(
            f"🛑 [SIGTERM-handler] {sig_name} (signum={signum}) caught at {ts} "
            f"on host={host} pid={os.getpid()} rank={rank}"
        )
        logging.warning(
            "   This handler runs AFTER lightning's _sigterm_notifier_fn and "
            "_sigterm_handler_fn (lightning composed us in via _HandlersCompose; "
            "see signal_connector.py:66-68)."
        )
        forward_name = signal.Signals(usr_sig).name
        # Re-check the USR_SIG binding at fire time — surfaces any drift caused
        # by lightning's teardown / a third-party handler that grabbed it.
        cur_usr = signal.getsignal(usr_sig)
        logging.warning(
            f"   {forward_name} currently bound to {_describe_handler(cur_usr)} "
            "— this is what we are about to invoke via os.kill."
        )
        logging.warning(
            f"   Forwarding SIGTERM → {forward_name} so submitit's "
            "SignalHandler.checkpoint_and_try_requeue takes over: "
            "(1) self.checkpoint() dumps state, (2) scontrol requeue submits a "
            "fresh job, (3) sys.exit(-1) terminates this process."
        )
        try:
            os.kill(os.getpid(), usr_sig)
        except Exception as e:
            logging.error(
                f"   ✗ os.kill(pid={os.getpid()}, sig={forward_name}) FAILED: "
                f"{e!r}. Raising SIGTERMException as a fallback so the in-flight "
                "fit() unwinds visibly instead of looking like a clean exit."
            )
            raise SIGTERMException(
                f"SIGTERM received but forward to {forward_name} failed: {e}"
            ) from e
        logging.warning(
            f"   ✓ os.kill(pid={os.getpid()}, sig={forward_name}) sent. "
            "submitit's handler will fire on the next interpreter bytecode."
        )

    signal.signal(signal.SIGTERM, _handler)
    new_term = signal.getsignal(signal.SIGTERM)
    logging.success(
        f"  ✓ Installed pre-fit SIGTERM handler: {_describe_handler(new_term)}"
    )
    logging.info(
        f"    → forwards to {signal.Signals(usr_sig).name} on receipt; "
        "lightning's _SignalConnector will compose this handler into its chain "
        "(notifier → bypass → ours) when Trainer.fit() runs."
    )


_RUN_META_FILENAME = "run_meta.json"


def _generate_run_id() -> str:
    """Always return a fresh uuid4 hex (12 chars).

    Run dirs are now uniquely identified by uuid regardless of execution
    context (interactive shell, batch, array task, torchrun, ...). SLURM
    preempt/requeue resume is handled separately by ``_resolve_run_dir``,
    which records ``SLURM_JOB_ID[_SLURM_ARRAY_TASK_ID] → run_dir`` in
    ``cache_dir/.slurm_index/`` and looks the value up when
    ``SLURM_RESTART_COUNT > 0`` on a re-run.

    This sidesteps the historical trap where every consecutive ``python``
    invocation inside ``srun --pty`` would land in the same run dir
    because ``SLURM_JOB_ID`` is shared across them.
    """
    return uuid.uuid4().hex[:12]


def _slurm_session_key() -> Optional[str]:
    """Stable per-SLURM-task key for requeue lookup, or ``None`` outside SLURM.

    Form: ``"<SLURM_JOB_ID>"`` or ``"<SLURM_JOB_ID>_<SLURM_ARRAY_TASK_ID>"``.
    Same value across preempt/requeue cycles (SLURM keeps job/task ids
    stable on requeue), so a requeued process can find the run_dir of
    the original invocation.
    """
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    return f"{job}_{task}" if task is not None else job


def _is_slurm_requeue() -> bool:
    """SLURM exports ``SLURM_RESTART_COUNT >= 1`` only on requeue.

    Interactive ``srun --pty`` reruns share ``SLURM_JOB_ID`` but never bump
    ``SLURM_RESTART_COUNT`` — so checking it lets us distinguish a real
    preempt-resume from an interactive re-invocation.
    """
    try:
        return int(os.environ.get("SLURM_RESTART_COUNT", "0")) >= 1
    except (TypeError, ValueError):
        return False


def _ddp_launch_key() -> Optional[str]:
    """Identifier shared by every rank in the same DDP launch, or ``None``.

    Used as the filename under ``{cache_dir}/.rank_handoff/`` so rank-0 can
    publish its chosen ``run_dir`` and other ranks can read the same value
    instead of each generating their own.

    Returns ``None`` for single-process invocations (no DDP env vars set) —
    in that case no handoff is needed.

    The key is intentionally identical for every rank in the same launch
    AND distinct between concurrent launches:

    * SLURM (batch / array) — keyed on ``SLURM_JOB_ID[_TASK_ID]``.
    * ``torchrun`` / torchelastic — keyed on ``TORCHELASTIC_RUN_ID``.
    * Local DDP via Lightning's ``SubprocessScriptLauncher`` — keyed on
      ``MASTER_ADDR:MASTER_PORT`` plus the launcher's process group id, so
      two parallel local-DDP launches on the same machine don't collide
      even if they happen to pick the same MASTER_PORT.
    """
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        return f"slurm-{job}_{task}" if task is not None else f"slurm-{job}"
    er = os.environ.get("TORCHELASTIC_RUN_ID")
    if er:
        return f"elastic-{er}"
    addr = os.environ.get("MASTER_ADDR")
    port = os.environ.get("MASTER_PORT")
    if addr and port:
        try:
            pgid = str(os.getpgid(0))
        except (OSError, AttributeError):
            pgid = "nopgid"
        return f"local-{addr}-{port}-{pgid}"
    return None


# Rank-N waits up to this many seconds for rank-0 to publish run_dir before
# falling back to local resolution. Generous to absorb slow NFS mkdir + the
# actual time rank-0 spends resolving (requeue index lookup, mkdir, etc.).
# Override via env var ``SPT_RANK_HANDOFF_TIMEOUT_S`` if the cluster's NFS
# is unusually slow.
try:
    _RANK_HANDOFF_TIMEOUT_S = float(
        os.environ.get("SPT_RANK_HANDOFF_TIMEOUT_S", "60.0")
    )
except ValueError:
    _RANK_HANDOFF_TIMEOUT_S = 60.0
_RANK_HANDOFF_POLL_S = 0.05


class _RunDirCallback(Callback):
    """Internal callback that persists the run directory path inside every checkpoint.

    Also acts as a defensive *guard* on the SLURM index: at
    ``on_train_start`` (after the user's setup is done, before any
    training step) it verifies that
    ``<cache_dir>/.slurm_index/<SLURM_JOB_ID[_TASK_ID]>`` exists and
    points at this run's ``run_dir``. If it's missing or stale, the
    callback re-writes it (atomically) and logs loudly so it's obvious
    in the run output. This is a belt-and-braces check — every code
    path in :meth:`Manager._resolve_run_dir` already calls
    :meth:`Manager._write_slurm_index`, but a future regression in
    that wiring would otherwise only surface as a cryptic
    ``RuntimeError`` on the *next* requeue, hours into a sweep.
    """

    def __init__(self, run_dir: str, cache_dir: Optional[str] = None):
        self.run_dir = run_dir
        self.cache_dir = cache_dir

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["spt_run_dir"] = self.run_dir

    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        slurm_key = _slurm_session_key()
        if slurm_key is None or self.cache_dir is None:
            return
        idx_path = Path(self.cache_dir) / ".slurm_index" / slurm_key
        if idx_path.is_file():
            return  # index already there for this SLURM session — done

        # Missing index by the time training starts means
        # ``Manager._resolve_run_dir`` settled on a ``run_dir`` without
        # going through ``_write_slurm_index`` — a real regression in
        # that wiring. Don't self-heal: papering over the bug here lets
        # it persist silently. Kill the run loudly with every piece of
        # state we have so it can be diagnosed quickly.
        idx_dir = Path(self.cache_dir) / ".slurm_index"
        existing_entries = (
            sorted(p.name for p in idx_dir.iterdir() if p.is_file())
            if idx_dir.is_dir()
            else []
        )
        slurm_env = {
            k: os.environ.get(k)
            for k in (
                "SLURM_JOB_ID",
                "SLURM_ARRAY_JOB_ID",
                "SLURM_ARRAY_TASK_ID",
                "SLURM_RESTART_COUNT",
                "SLURM_PROCID",
                "SLURMD_NODENAME",
            )
        }
        diagnostic = (
            "SLURM-index guard FAILED: index file is missing at training "
            f"start — this should never happen.\n"
            f"  expected path : {idx_path}\n"
            f"  expected → run_dir : {self.run_dir}\n"
            f"  cache_dir : {self.cache_dir}\n"
            f"  slurm_key : {slurm_key}\n"
            f"  index dir exists : {idx_dir.is_dir()}\n"
            f"  index dir contents ({len(existing_entries)} entries): "
            f"{existing_entries[:20]}"
            f"{' ...' if len(existing_entries) > 20 else ''}\n"
            f"  SLURM env : {slurm_env}\n"
            "Possible causes: a code path in Manager._resolve_run_dir "
            "settled on a run_dir without calling _write_slurm_index "
            "(regression), the index dir was wiped between resolution "
            "and now, or the cache_dir on this node differs from the "
            "one used to write the entry. Refusing to silently rewrite — "
            "fix the root cause."
        )
        logging.error(diagnostic)
        raise RuntimeError(diagnostic)


class _RequeueCheckpoint(ModelCheckpoint):
    """Save the first completed training step as well as the regular schedule."""

    @property
    def state_key(self) -> str:
        """Preserve the identity of the previous plain ModelCheckpoint callback."""
        return "ModelCheckpoint" + super().state_key[len(type(self).__qualname__) :]

    def on_train_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Arm the initial save only when the run has no requeue checkpoint."""
        super().on_train_start(trainer, pl_module)
        self._initial_global_step = trainer.global_step
        # file_exists synchronizes rank zero's decision, including for sharded
        # checkpoints, so every rank participates in the same save operation.
        self._first_step_pending = not self.file_exists(
            str(Path(self.dirpath) / "last.ckpt"), trainer
        )

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Save after the first optimizer update and at regular step intervals."""
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if self._first_step_pending and trainer.global_step > self._initial_global_step:
            self._first_step_pending = False
            # The regular schedule may already have saved this step. Waiting
            # for global_step to advance also respects gradient accumulation.
            if not self._should_skip_saving_checkpoint(trainer):
                self._save_topk_checkpoint(trainer, self._monitor_candidates(trainer))

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Keep an epoch-end checkpoint regardless of the step interval."""
        super().on_train_epoch_end(trainer, pl_module)
        # Lightning makes step and epoch schedules mutually exclusive; the
        # requeue policy needs an epoch-end save even between step intervals.
        if self._every_n_train_steps > 0 and not self._should_skip_saving_checkpoint(
            trainer
        ):
            self._save_topk_checkpoint(trainer, self._monitor_candidates(trainer))


@catch_errors_class()
class Manager(submitit.helpers.Checkpointable):
    """Manages training with logging, scheduling, and checkpointing support.

    Args:
        trainer (Union[dict, DictConfig, pl.Trainer]): PyTorch Lightning trainer configuration or instance.
        module (Union[dict, DictConfig, pl.LightningModule]): Lightning module configuration or instance.
        data (Union[dict, DictConfig, pl.LightningDataModule]): Data module configuration or instance.
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        ckpt_path (str, optional): **Absolute** path to a checkpoint to load
            from at the very start of a *fresh* run. Loaded once at step 0;
            after that the run lives in its own freshly-created ``run_dir``
            and produces its own ``last.ckpt``. **Ignored** on SLURM requeue
            — see below. Must be absolute and must exist on disk; otherwise
            ``Manager`` raises before training. Defaults to ``None`` (train
            from scratch / pretrained backbone).
        weights_only (bool, optional): Controls how ``ckpt_path`` is loaded
            on a fresh run. Forwarded to ``Trainer.fit(weights_only=...)``
            when supported by the installed Lightning version. ``True``
            (the PyTorch ≥ 2.6 default for ``torch.load``) loads only model
            weights — optimizer / scheduler / RNG state are discarded, which
            is the usual "transfer-learning init" semantics. Set ``False``
            to fully restore everything from the checkpoint.

            **Has no effect on SLURM requeue**: when ``SLURM_RESTART_COUNT
            >= 1`` the Manager always loads ``<run_dir>/checkpoints/last.ckpt``
            with full state (``weights_only=False``) regardless of this flag,
            because the goal is to resume in-flight training exactly where
            preempt struck.
        compile (bool, optional): ``None`` (default) compiles the repeated blocks of the
            model on CUDA when it is safe. ``True`` compiles the whole module instead,
            ``False`` nothing.
    """

    def __init__(
        self,
        trainer: Union[dict, DictConfig, pl.Trainer],
        module: Union[dict, DictConfig, pl.LightningModule],
        data: Union[dict, DictConfig, pl.LightningDataModule],
        seed: int = None,
        ckpt_path: str = None,
        weights_only: bool = True,
        compile: Optional[bool] = None,
    ):
        # Install the SIGTERM→USR_SIG forwarder FIRST — before any other init
        # work — so the long DDP / data / hydra setup window (which can take
        # minutes on a busy cluster) is also covered. SLURM frequently
        # delivers SIGTERM during this window; without an installed handler
        # the default action terminates the process and submitit sees a
        # clean exit instead of triggering requeue.
        _install_sigterm_preempt_handler()
        if seed is None:
            logging.warning(
                "User didn't specify seed, runs won't be exactly reproducible!"
            )
        # Fail-fast on bad user input BEFORE any heavy setup
        # (trainer/module/data instantiation), so a typo doesn't waste
        # multi-second config loads / hydra instantiation.
        # Strict validation of ckpt_path: must be absolute + must exist.
        # We refuse a relative path because a fresh-run resolver creates a
        # run_dir under cache_dir, so a relative path is ambiguous (resolved
        # against what — CWD? run_dir? cache_dir?). We refuse a missing file
        # because falling back to "no ckpt" silently turns a fine-tune
        # request into a from-scratch run, which is a common foot-gun.
        if ckpt_path is not None:
            p = Path(ckpt_path).expanduser()
            if not p.is_absolute():
                raise ValueError(
                    f"`ckpt_path` must be an absolute path; got {ckpt_path!r}. "
                    "Pass a fully-qualified path so loading is unambiguous "
                    "regardless of where the process is launched from."
                )
            p = p.with_suffix(".ckpt")
            # ``exists()`` not ``is_file()``: a distributed (FSDP2) checkpoint
            # is a directory of ``*.distcp`` shards, not a single file. Accept
            # both so an FSDP2 ``last.ckpt`` can be passed as a fresh-run
            # ``ckpt_path`` too.
            if not p.exists():
                raise FileNotFoundError(
                    f"`ckpt_path` was set to {p} but no such file/dir exists. "
                    "Refusing to silently start training from scratch."
                )
            ckpt_path = p
        self.ckpt_path = ckpt_path
        self.weights_only = bool(weights_only)
        logging.info(
            f"  Manager init: ckpt_path={self.ckpt_path}, "
            f"weights_only={self.weights_only}"
        )
        # Flips to True if `_resolve_run_dir` detects the "SLURM says
        # requeue but no index exists" early-preempt scenario and falls
        # back to fresh-run resolution. `_resolve_load_path` reads it so
        # it doesn't insist on a non-existent ``last.ckpt``. Non-zero DDP
        # ranks copy rank-0's value from the handoff record: every rank
        # must resolve the same load path.
        self._early_preempt_fallback: bool = False

        self.compile = compile
        self._register_trainer(trainer)
        self._register_module(module)
        self._register_data(data)
        self.seed = seed

    def _maybe_restore_wandb_run_id(self):
        """Inject a previous wandb run ID into the logger BEFORE wandb.init() fires.

        Reads the sidecar ``wandb_resume.json`` written by :class:`WandbCheckpoint`
        and, if the checkpoint file also exists, sets ``_wandb_init["id"]`` on the
        WandbLogger so that ``wandb.init()`` resumes the correct run instead of
        creating (and later deleting) a throwaway one.

        Must be called after the Trainer is created but before anything accesses
        ``trainer.logger.experiment``.
        """
        wandb_logger = find_wandb_logger(self._trainer)
        if wandb_logger is None:
            return

        # Only attempt resume if there's evidence of a previous run.
        # In cache_dir mode, the run_dir sidecar is sufficient (ckpt_path may be None).
        # In legacy mode, we need ckpt_path to exist on disk.
        has_run_dir = hasattr(self, "_run_dir")
        has_ckpt = self.ckpt_path is not None and self.ckpt_path.is_file()
        if not has_run_dir and not has_ckpt:
            return

        # Check run_dir first (cache_dir mode), then CWD (legacy)
        sidecar = None
        if hasattr(self, "_run_dir"):
            candidate = self._run_dir / _WANDB_RESUME_FILENAME
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            candidate = Path(_WANDB_RESUME_FILENAME)
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            logging.debug("  No wandb_resume.json found, skipping run ID injection")
            return

        try:
            resume_info = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logging.warning(
                f"! Failed to read {sidecar}: {e} — skipping run ID injection"
            )
            return

        if not isinstance(resume_info, dict):
            logging.warning(f"! {sidecar} must contain a JSON object — skipping resume")
            return
        run_id = resume_info.get("id")
        if not run_id:
            logging.warning("! wandb_resume.json has no 'id' — skipping")
            return

        # Validate project/entity match the current logger config
        saved_project = resume_info.get("project")
        saved_entity = resume_info.get("entity")
        current_project = wandb_logger._wandb_init.get("project")
        current_entity = wandb_logger._wandb_init.get("entity")

        if saved_project and current_project and saved_project != current_project:
            logging.error(
                f"! wandb_resume.json project '{saved_project}' does not match "
                f"current logger project '{current_project}'. "
                "Skipping run ID injection to avoid resuming into the wrong project."
            )
            return

        if saved_entity and current_entity and saved_entity != current_entity:
            logging.error(
                f"! wandb_resume.json entity '{saved_entity}' does not match "
                f"current logger entity '{current_entity}'. "
                "Skipping run ID injection to avoid resuming into the wrong entity."
            )
            return

        # Inject the run ID — wandb.init() hasn't been called yet
        wandb_logger._wandb_init["id"] = run_id
        wandb_logger._id = run_id
        log_header("WandbResume")
        logging.info(f"  Injected wandb run ID '{run_id}' from {sidecar}")
        logging.info(f"  project={saved_project}  entity={saved_entity}")

    def _maybe_restore_trackio_run(self):
        """Inject a previous Trackio run name into the logger BEFORE trackio.init().

        Reads the sidecar ``trackio_resume.json`` written by
        :class:`TrackioCheckpoint` and, if present, calls
        ``set_resume(name)`` on the :class:`TrackioLogger` so that
        ``trackio.init()`` resumes the correct run.

        Must be called after the Trainer is created but before anything
        accesses ``trainer.logger.experiment``.
        """
        trackio_logger = find_trackio_logger(self._trainer)
        if trackio_logger is None:
            return

        has_run_dir = hasattr(self, "_run_dir")
        has_ckpt = self.ckpt_path is not None and self.ckpt_path.is_file()
        if not has_run_dir and not has_ckpt:
            return

        sidecar = None
        if hasattr(self, "_run_dir"):
            candidate = self._run_dir / _TRACKIO_RESUME_FILENAME
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            candidate = Path(_TRACKIO_RESUME_FILENAME)
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            logging.debug("  No trackio_resume.json found, skipping run name injection")
            return

        try:
            resume_info = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logging.warning(
                f"! Failed to read {sidecar}: {e} — skipping trackio resume"
            )
            return

        if not isinstance(resume_info, dict):
            logging.warning(f"! {sidecar} must contain a JSON object — skipping resume")
            return
        run_name = resume_info.get("name")
        if not run_name:
            logging.warning("! trackio_resume.json has no 'name' — skipping")
            return

        saved_project = resume_info.get("project")
        current_project = trackio_logger._project
        if saved_project and current_project and saved_project != current_project:
            logging.error(
                f"! trackio_resume.json project '{saved_project}' does not match "
                f"current logger project '{current_project}'. "
                "Skipping run name injection to avoid resuming into the wrong project."
            )
            return

        trackio_logger.set_resume(run_name)
        log_header("TrackioResume")
        logging.info(f"  Injected trackio run name '{run_name}' from {sidecar}")
        logging.info(f"  project={saved_project}")

    def _maybe_restore_swanlab_run(self):
        """Inject a previous SwanLab experiment ID into the logger BEFORE swanlab.init().

        Reads the sidecar ``swanlab_resume.json`` written by
        :class:`SwanLabCheckpoint` and, if present, calls
        ``set_resume(id)`` on the :class:`SwanLabLogger` so that
        ``swanlab.init()`` resumes the correct experiment.

        Must be called after the Trainer is created but before anything
        accesses ``trainer.logger.experiment``.
        """
        swanlab_logger = find_swanlab_logger(self._trainer)
        if swanlab_logger is None:
            return

        has_run_dir = hasattr(self, "_run_dir")
        has_ckpt = self.ckpt_path is not None and self.ckpt_path.is_file()
        if not has_run_dir and not has_ckpt:
            return

        sidecar = None
        if hasattr(self, "_run_dir"):
            candidate = self._run_dir / _SWANLAB_RESUME_FILENAME
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            candidate = Path(_SWANLAB_RESUME_FILENAME)
            if candidate.is_file():
                sidecar = candidate
        if sidecar is None:
            logging.debug(
                "  No swanlab_resume.json found, skipping experiment id injection"
            )
            return

        try:
            resume_info = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logging.warning(
                f"! Failed to read {sidecar}: {e} — skipping swanlab resume"
            )
            return

        if not isinstance(resume_info, dict):
            logging.warning(f"! {sidecar} must contain a JSON object — skipping resume")
            return
        run_id = resume_info.get("id")
        if not run_id:
            logging.warning("! swanlab_resume.json has no 'id' — skipping")
            return

        saved_project = resume_info.get("project")
        current_project = swanlab_logger._project
        if saved_project and current_project and saved_project != current_project:
            logging.error(
                f"! swanlab_resume.json project '{saved_project}' does not match "
                f"current logger project '{current_project}'. "
                "Skipping id injection to avoid resuming into the wrong project."
            )
            return

        swanlab_logger.set_resume(run_id)
        log_header("SwanLabResume")
        logging.info(f"  Injected swanlab experiment id '{run_id}' from {sidecar}")
        logging.info(f"  project={saved_project}")

    # -- cache_dir / run_dir ----------------------------------------------------

    def _resolve_run_dir(self) -> Optional[Path]:
        """Compute the run directory under ``cache_dir``.

        Layout::

            {cache_dir}/runs/{YYYYMMDD}/{HHMMSS}/{run_id}/

        On requeue (checkpoint with ``run_meta.json`` sidecar exists), the
        previous run directory is reused so that the same job continues
        writing to the same location.

        Returns ``None`` when cache_dir is not configured.
        """
        cfg = get_config()
        if cfg.cache_dir is None:
            logging.info(
                "  cache_dir is not configured — falling back to "
                "Trainer.default_root_dir for run_dir."
            )
            return None

        cache_dir = Path(os.path.expanduser(cfg.cache_dir)).resolve()
        log_header("RunDirectory")
        logging.info(f"  cache_dir = {cache_dir}")

        # ----- DDP coordination ------------------------------------------------
        # `_resolve_run_dir` runs once per rank (each rank is its own process at
        # this point — Trainer/Strategy aren't built yet). To avoid every rank
        # generating its own uuid (and writing its own .slurm_index entry,
        # last-writer-wins), rank-0 picks the dir and publishes it to a shared
        # handoff file; non-zero ranks block on that file and adopt it.
        #
        # Resolve rank via ``get_rank()`` — it reads the live process group, or
        # falls back to the launcher env vars (`RANK` / `LOCAL_RANK` /
        # `SLURM_PROCID`) that are set *before* the process group is built,
        # which is exactly the situation here. (Do NOT use
        # ``getattr(rank_zero_only, "rank", 0)``: our in-house ``rank_zero_only``
        # is a plain decorator with no ``.rank`` attribute — unlike Lightning's
        # — so that getattr silently returned 0 on EVERY rank, making all ranks
        # believe they were rank-0. They then skipped the handoff and each
        # created its own run_dir, racing on ``.slurm_index`` and breaking
        # requeue resume. See test_nonzero_rank_does_not_write_slurm_index.)
        launch_key = _ddp_launch_key()
        rank = get_rank()
        is_rank_zero = rank == 0
        logging.info(
            f"  ddp: launch_key={launch_key or '(single-process)'} "
            f"rank={rank} is_rank_zero={is_rank_zero}"
        )

        if launch_key is not None and not is_rank_zero:
            adopted = self._wait_for_rank_zero_handoff(cache_dir, launch_key)
            if adopted is not None:
                self._run_dir = adopted
                self._run_id = adopted.name
                log_header(f"RunDirectory (rank {rank}, adopted from rank-0)")
                logging.info(f"  run_dir: {self._run_dir}")
                logging.info(f"  run_id:  {self._run_id}")
                logging.info(
                    f"  early_preempt_fallback: {self._early_preempt_fallback} "
                    "(rank-0's decision)"
                )
                # Non-rank-0 doesn't write the index (rank-0 owns that); we
                # just record what we adopted.
                return self._run_dir
            # Timeout — fall through. We log loudly inside the helper. Falling
            # back to local resolution is safer than crashing because only
            # rank-0 actually writes via @rank_zero_only loggers; the worst
            # case is an orphaned empty rank-N dir.
            logging.warning(
                f"! Falling back to local run_dir resolution on rank {rank} — "
                "metrics/sidecar/media won't write here (rank-0 handles those) "
                "but ModelCheckpoint paths may diverge."
            )

        # ============================================================
        # SLURM requeue branch — RESTART_COUNT >= 1 means the *same*
        # SLURM_JOB_ID has already had a previous invocation that
        # presumably wrote the index entry. Look it up and reuse the
        # original run_dir; do nothing else (no index rewrite, no
        # ckpt_path handling — load-path resolution will pick
        # ``<run_dir>/checkpoints/last.ckpt`` later).
        # ============================================================
        slurm_key = _slurm_session_key()
        in_requeue = _is_slurm_requeue()
        log_header("RunDirectory: requeue probe")
        logging.info(f"  SLURM session key   = {slurm_key or '(no SLURM)'}")
        logging.info(
            f"  SLURM_RESTART_COUNT = {os.environ.get('SLURM_RESTART_COUNT', '0')}"
        )
        logging.info(f"  in_requeue          = {in_requeue}")

        if in_requeue:
            if slurm_key is None:
                # SLURM said requeue but no JOB_ID — pathological env, fail loud.
                raise RuntimeError(
                    "SLURM_RESTART_COUNT >= 1 but SLURM_JOB_ID is unset. "
                    "Cannot resolve which run to resume — refusing to start "
                    "a fresh run that would lose prior history."
                )
            idx_path = cache_dir / ".slurm_index" / slurm_key
            logging.info(f"  → looking up index file: {idx_path}")
            if not idx_path.is_file():
                # SLURM bumped RESTART_COUNT but no index entry exists. Two
                # possible causes — and they have opposite correct responses:
                #
                #   (a) Early preempt: prior task was killed before reaching
                #       Manager.__init__ (e.g. cluster-wide eviction during
                #       the submitit pickle load). Nothing was written, no
                #       run_dir was created, no state was lost. Correct
                #       response: fall through to fresh-run.
                #
                #   (b) Partial write: a prior attempt under this JOB_ID got
                #       far enough to mkdir+stamp a run_dir but died before
                #       (or during) writing the index. There IS an orphan
                #       run_dir on disk we'd be ignoring. Correct response:
                #       raise — the user needs to know.
                #
                # Distinguish by scanning ``cache_dir/runs/`` for any
                # ``run_meta.json`` that was stamped with our SLURM_JOB_ID.
                # If we find one, it's case (b): orphan. Otherwise case (a):
                # nothing exists, safe to start fresh.
                orphans = self._find_orphans_for_slurm_key(
                    cache_dir, slurm_key=slurm_key
                )
                if orphans:
                    raise RuntimeError(
                        f"SLURM reports requeue (RESTART_COUNT="
                        f"{os.environ.get('SLURM_RESTART_COUNT')}) for key "
                        f"'{slurm_key}', the index file at {idx_path} is "
                        "missing, AND yet there is/are run_dir(s) on disk "
                        f"already stamped with this SLURM_JOB_ID: "
                        f"{[str(p) for p in orphans]}. This is not the "
                        "early-preempt case (that would leave no artefact). "
                        "Most likely the prior attempt died after creating "
                        "its run_dir but before writing the index. Inspect "
                        f"those dirs and either (i) point the index at the "
                        "right one manually, or (ii) delete them if you'd "
                        "rather start fresh."
                    )
                logging.warning(
                    f"! SLURM_RESTART_COUNT="
                    f"{os.environ.get('SLURM_RESTART_COUNT')} but no index "
                    f"entry at {idx_path}, and no run_dir under {cache_dir} "
                    f"is stamped with SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}. "
                    "Diagnosis: prior task was preempted before reaching "
                    "Manager.__init__ (typical: cluster-wide eviction "
                    "during submitit pickle load). Treating this as a "
                    "fresh run — nothing was lost because nothing was "
                    "written. A new index entry will be created below."
                )
                in_requeue = False  # fall through to the fresh-run branch
                self._early_preempt_fallback = True
            else:
                try:
                    recorded = Path(idx_path.read_text().strip())
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed to read SLURM index {idx_path}: {exc}"
                    ) from exc
                if not recorded.is_dir():
                    raise RuntimeError(
                        f"SLURM index for '{slurm_key}' points at {recorded}, "
                        "but that directory no longer exists. Stale index or "
                        f"manual deletion. Either restore the dir or remove {idx_path} "
                        "to start fresh."
                    )

                self._run_dir = recorded
                self._run_id = recorded.name
                log_header("RunDirectory (REQUEUE — restored from index)")
                logging.info(f"  run_dir = {self._run_dir}")
                logging.info(f"  run_id  = {self._run_id}")
                if self.ckpt_path is not None:
                    logging.warning(
                        f"! REQUEUE — ignoring user ckpt_path={self.ckpt_path}. "
                        "On requeue we always resume from "
                        f"<run_dir>/checkpoints/last.ckpt (full state); user "
                        "ckpt_path is only consumed on the FIRST (fresh) "
                        "invocation under a SLURM_JOB_ID."
                    )
                if launch_key is not None and is_rank_zero:
                    self._publish_rank_zero_handoff(cache_dir, launch_key, recorded)
                return self._run_dir

        # ============================================================
        # Fresh-run branch — covers both no-SLURM and
        # SLURM RESTART_COUNT=0 (first invocation under this JOB_ID).
        # Always creates a brand-new run_dir.
        # ============================================================
        log_header("RunDirectory: fresh")
        if self.ckpt_path is not None:
            # Already validated absolute+exists in __init__, but log it.
            logging.info(f"  user ckpt_path = {self.ckpt_path}")
            logging.info(f"  weights_only   = {self.weights_only}")
            logging.info(
                "  → checkpoint will be loaded at step 0 of this fresh run; "
                "training otherwise lives in a brand-new run_dir."
            )
        else:
            logging.info(
                "  no user ckpt_path — training from scratch / pretrained backbone."
            )

        now = datetime.now()
        run_id = _generate_run_id()
        run_dir = (
            cache_dir
            / "runs"
            / now.strftime("%Y%m%d")
            / now.strftime("%H%M%S")
            / run_id
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"  created run_dir = {run_dir}")

        # Hard sanity check: a freshly-created uuid'd dir cannot already
        # contain a last.ckpt. If it does, something is very wrong (uuid
        # collision, stale FS state, caller reusing a path they shouldn't,
        # ...). Fail loud — this is impossible by construction in normal
        # operation.
        stale_last = run_dir / "checkpoints" / "last.ckpt"
        if stale_last.exists():
            raise RuntimeError(
                f"Sanity check failed: just-created fresh run_dir {run_dir} "
                f"already contains {stale_last}. This should be impossible "
                f"(run_id was a fresh uuid). Possible causes: filesystem "
                "weirdness (NFS stale mount, uuid collision in a test), "
                "or a caller reusing a path that should have been unique. "
                "Refusing to start training in a non-empty fresh run_dir."
            )

        # Write sidecar so external tooling (registry scanner, etc.) can
        # discover the run_id from any path under run_dir.
        # We stamp the SLURM_JOB_ID (and array task id, if any) so a future
        # requeue can detect "orphan partial-writes from a prior attempt
        # under this same JOB_ID" — that's how the early-preempt fallback
        # in the requeue branch tells "nothing happened" apart from "a
        # prior attempt did partial work then died" (see that branch).
        meta = {"run_dir": str(run_dir), "run_id": run_id}
        slurm_job_id_env = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id_env:
            meta["slurm_job_id"] = slurm_job_id_env
            slurm_array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
            if slurm_array_task:
                meta["slurm_array_task_id"] = slurm_array_task
        (run_dir / _RUN_META_FILENAME).write_text(json.dumps(meta))
        logging.info(f"  wrote run_meta.json with run_id={run_id}")

        # Record SLURM-key → run_dir so a future preempt-and-requeue cycle
        # finds us. No-op outside SLURM.
        #
        # ONLY rank-0 writes the index. In the happy path the rank-0 handoff
        # makes non-zero ranks adopt rank-0's dir and return early (above), so
        # they never reach here. But if the handoff times out, every non-zero
        # rank falls through to this fresh branch with its OWN uuid'd run_dir
        # and — without this guard — races to overwrite the shared index
        # (last-writer-wins), leaving it pointing at some non-rank-0 dir.
        # Meanwhile Lightning broadcasts rank-0's checkpoint path to all ranks,
        # so the distributed ``last.ckpt`` shards always land in rank-0's dir.
        # If the index then points elsewhere, requeue resolves an empty dir and
        # fails with "no last.ckpt". Gating to rank-0 keeps index + checkpoint
        # on the same (rank-0) dir. Non-rank-0 fresh dirs become harmless
        # orphans.
        if is_rank_zero:
            index_msg = self._write_slurm_index(cache_dir, run_dir)
            logging.info(f"  SLURM index = {index_msg}")
        else:
            logging.warning(
                "  rank-0 handoff missed — this non-zero rank resolved its own "
                f"run_dir ({run_dir}); NOT writing .slurm_index (rank-0 owns it)."
            )

        self._run_dir = run_dir
        self._run_id = run_id

        # Publish for non-zero ranks waiting on us. Done LAST so the published
        # path is fully usable (mkdir done, run_meta.json written, .slurm_index
        # updated) by the time another rank picks it up.
        if launch_key is not None and is_rank_zero:
            self._publish_rank_zero_handoff(cache_dir, launch_key, run_dir)

        if slurm_key is not None:
            logging.info(
                "  → future SLURM requeue (SLURM_RESTART_COUNT ≥ 1) for "
                f"key '{slurm_key}' will resume into this directory via the "
                "index entry written above."
            )
        return self._run_dir

    @staticmethod
    def _find_orphans_for_slurm_key(cache_dir: Path, slurm_key: str) -> list[Path]:
        """Return run_dirs whose ``run_meta.json`` matches the given SLURM key.

        Used by the requeue-with-missing-index branch to distinguish:

        * **early-preempt** (no result) — nothing exists for this key, the
          prior attempt died before stamping a run_dir.
        * **partial write** (≥1 hit) — a prior attempt under this same
          ``SLURM_JOB_ID`` got far enough to mkdir + stamp a run_dir but
          died before writing the index. Caller should raise.

        The scan walks ``cache_dir/runs/**/run_meta.json`` and matches the
        full ``slurm_key`` (job id, optionally ``_<array_task_id>``). A
        malformed or unreadable ``run_meta.json`` is skipped (best-effort
        — we'd rather miss a degenerate case than crash on it).
        """
        runs_root = cache_dir / "runs"
        if not runs_root.is_dir():
            return []
        # slurm_key is "<JOB_ID>" or "<JOB_ID>_<TASK_ID>"; pull them apart so
        # we match exactly what the fresh-run branch stamped.
        if "_" in slurm_key:
            job_id, _, task_id = slurm_key.partition("_")
        else:
            job_id, task_id = slurm_key, None
        hits: list[Path] = []
        for meta_file in runs_root.rglob(_RUN_META_FILENAME):
            try:
                meta = json.loads(meta_file.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict):
                continue
            if str(meta.get("slurm_job_id", "")) != job_id:
                continue
            if str(meta.get("slurm_array_task_id") or "") != (task_id or ""):
                continue
            hits.append(meta_file.parent)
        return hits

    @staticmethod
    def _write_slurm_index(cache_dir: Path, run_dir: Path) -> str:
        """Record ``SLURM_JOB_ID[_TASK_ID] → run_dir`` iff missing.

        Semantics — match SLURM's lifecycle:

        * **First invocation under a SLURM_JOB_ID** (fresh run, or first
          time hitting Strategy 1 under this job ID): index doesn't
          exist yet → atomic-write it.
        * **Subsequent requeues of the same SLURM_JOB_ID**: index already
          exists from the first invocation → leave it alone.
        * **Different SLURM_JOB_ID**: writes to a different filename
          (different ``slurm_key``) so we never touch another session's
          entry.

        Atomic write via sibling temp + ``fsync`` + ``os.replace`` so a
        process killed mid-write never leaves a partial file. Returns a
        human-readable status string for logging.
        """
        slurm_key = _slurm_session_key()
        if slurm_key is None:
            return "(no SLURM, skipped)"
        idx_dir = cache_dir / ".slurm_index"
        idx_path = idx_dir / slurm_key
        if idx_path.is_file():
            # Same SLURM_JOB_ID, requeue cycle — keep the original
            # mapping written by the first invocation.
            return f"{idx_path} (already present, kept)"
        tmp_path = idx_dir / f".{slurm_key}.tmp.{os.getpid()}"
        try:
            idx_dir.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, "w") as f:
                f.write(str(run_dir))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, idx_path)
            return f"{idx_path} → {run_dir}"
        except OSError as exc:
            logging.warning(f"! Could not record SLURM index: {exc}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return f"FAILED to write index: {exc}"

    # -- DDP rank-0 handoff (used by `_resolve_run_dir`) -----------------------

    @staticmethod
    def _handoff_path(cache_dir: Path, launch_key: str) -> Path:
        return cache_dir / ".rank_handoff" / launch_key

    def _publish_rank_zero_handoff(
        self, cache_dir: Path, launch_key: str, run_dir: Path
    ) -> None:
        """Atomically write rank-0's chosen ``run_dir`` for non-zero ranks.

        Atomic via temp+``replace`` so a rank-N reader never observes a
        partially-written file. The target path is naturally idempotent: if a
        previous launch with the same key crashed, this rewrite stomps it.

        The JSON record also carries rank-0's early-preempt decision and the
        ``SLURM_RESTART_COUNT`` it was made under. Non-zero ranks copy that
        decision rather than re-deriving it from what *they* see on disk: a
        rank that decided alone could start fresh while rank-0 resumes, and
        DDP only syncs weights, not optimizer, scheduler or step state.
        """
        handoff = self._handoff_path(cache_dir, launch_key)
        record = {
            "run_dir": str(run_dir),
            "restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
            "early_preempt_fallback": self._early_preempt_fallback,
        }
        try:
            handoff.parent.mkdir(parents=True, exist_ok=True)
            tmp = handoff.with_name(handoff.name + ".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(handoff)
            logging.info(f"  rank-0 published handoff → {handoff}")
        except OSError as exc:
            logging.warning(f"! Could not publish rank-handoff to {handoff}: {exc}")

    def _wait_for_rank_zero_handoff(
        self, cache_dir: Path, launch_key: str
    ) -> Optional[Path]:
        """Block (poll) until rank-0 has published a usable ``run_dir``.

        Returns the published path, or ``None`` on timeout, and adopts
        rank-0's ``_early_preempt_fallback`` with it. The validity check
        (``is_dir()``) means rank-N never adopts a dangling pointer left over
        from a stale prior launch with the same key, and the restart-count
        check that it never adopts the record of an earlier attempt of the
        same SLURM job, which shares the launch key.
        """
        handoff = self._handoff_path(cache_dir, launch_key)
        restart_count = os.environ.get("SLURM_RESTART_COUNT", "0")
        deadline = time.monotonic() + _RANK_HANDOFF_TIMEOUT_S
        logged_waiting = False
        while time.monotonic() < deadline:
            try:
                if handoff.is_file():
                    record = json.loads(handoff.read_text())
                    candidate = (
                        record.get("run_dir") if isinstance(record, dict) else None
                    )
                    if (
                        candidate
                        and record.get("restart_count") == restart_count
                        and Path(candidate).is_dir()
                    ):
                        self._early_preempt_fallback = bool(
                            record.get("early_preempt_fallback")
                        )
                        return Path(candidate)
                    # Record present but unusable (rank-0 still mid-write, stale
                    # crashed launch, or an earlier attempt of this job). Keep
                    # polling — rank-0 rewrites it for this attempt.
            except (OSError, ValueError):
                pass
            if not logged_waiting:
                logging.info(
                    f"  waiting for rank-0 handoff at {handoff} "
                    f"(timeout {_RANK_HANDOFF_TIMEOUT_S:.0f}s)"
                )
                logged_waiting = True
            time.sleep(_RANK_HANDOFF_POLL_S)
        logging.warning(
            f"! rank-0 handoff timed out after {_RANK_HANDOFF_TIMEOUT_S:.0f}s "
            f"({handoff} never appeared with a valid dir)"
        )
        return None

    def _inject_run_dir_into_trainer_config(self, run_dir: Path) -> None:
        """Set ``default_root_dir`` in the trainer config before instantiation.

        This is the public Trainer API — Lightning will propagate this to all
        loggers and callbacks that rely on it (CSVLogger, TensorBoardLogger,
        ModelCheckpoint without explicit ``dirpath``, etc.).

        If the trainer is already a ``pl.Trainer`` instance (pre-built by the
        user), we warn instead of hacking private attributes.
        """
        if isinstance(self.trainer, (DictConfig, dict)):
            if OmegaConf.is_missing(self.trainer, "default_root_dir"):
                pass  # replace the MISSING sentinel
            elif "default_root_dir" in self.trainer:
                logging.warning(
                    f"! Overriding trainer.default_root_dir "
                    f"({self.trainer.default_root_dir}) with cache_dir run_dir: {run_dir}"
                )
            self.trainer.default_root_dir = str(run_dir)
        elif isinstance(self.trainer, pl.Trainer):
            logging.warning(
                "! cache_dir is set but the Trainer was passed as an already-"
                "instantiated object. Cannot override default_root_dir cleanly. "
                "Consider passing the trainer as a config dict instead."
            )

    def _resolve_load_path(self, run_dir: Path) -> tuple[Optional[str], Optional[bool]]:
        """Decide what to load and how, given the resolved ``run_dir``.

        Returns ``(ckpt_path, weights_only)`` to pass to
        ``Trainer.fit(...)``. Both can be ``None`` (train from scratch).

        Behaviour matrix:

        =========================================  ===============================  =================
        State                                       ckpt_path                        weights_only
        =========================================  ===============================  =================
        SLURM requeue (RESTART_COUNT >= 1)         ``<run_dir>/checkpoints/last.ckpt``  ``False`` (forced)
        Fresh run + user ``ckpt_path`` set         user's absolute path             user's flag (default ``True``)
        Fresh run + no user ``ckpt_path``          ``None``                         ``None``
        =========================================  ===============================  =================

        On requeue we *always* full-restore (optimizer, scheduler, RNG)
        from ``last.ckpt`` and ignore any user-given ``ckpt_path`` —
        loading a stale pretrain checkpoint mid-run would discard
        whatever progress was made. We log loudly when this overrides
        the user's ``ckpt_path`` so it's obvious in run logs.

        Raises ``RuntimeError`` on requeue if ``last.ckpt`` is missing
        (preempt before the first save — there's nothing to resume from).
        """
        log_header("LoadPath resolution")
        in_requeue = _is_slurm_requeue()
        # If `_resolve_run_dir` already decided this is an early-preempt
        # fallback (SLURM RESTART_COUNT≥1 but no index entry → fresh
        # run_dir), behave exactly like a fresh run for load-path purposes:
        # there's no `last.ckpt` to resume from, but the user's ckpt_path
        # (if any) is still a legitimate fresh-run starting point.
        if self._early_preempt_fallback:
            logging.info(
                "  early_preempt_fallback=True — SLURM env says requeue but "
                "the index was missing; treating as fresh for load-path."
            )
            in_requeue = False
        logging.info(f"  in_requeue = {in_requeue}")
        logging.info(f"  user ckpt_path = {self.ckpt_path}")
        logging.info(f"  user weights_only = {self.weights_only}")

        if in_requeue:
            last_ckpt = run_dir / "checkpoints" / "last.ckpt"
            if self.ckpt_path is not None:
                logging.warning(
                    f"! REQUEUE — ignoring user ckpt_path={self.ckpt_path}. "
                    "On requeue we always resume from "
                    f"{last_ckpt} (full state restore) so in-flight training "
                    "picks up exactly where it left off. The user ckpt_path "
                    "is only consumed on the FIRST (fresh) invocation."
                )
            # ``exists()`` not ``is_file()``: an FSDP2 *distributed* checkpoint
            # is saved as a DIRECTORY of ``*.distcp`` shards (one per rank),
            # while a plain checkpoint is a single file. Both are valid
            # ``last.ckpt`` forms — gating on ``is_file()`` made every sharded
            # (FSDP2 / save_distributed_checkpoint=True) run refuse to resume
            # on requeue even though the checkpoint was written correctly.
            if not last_ckpt.exists():
                raise RuntimeError(
                    f"REQUEUE but no last.ckpt to resume from at {last_ckpt}. "
                    "The original run was preempted before saving its first "
                    "checkpoint, OR the requeue-checkpoint callback was "
                    "disabled (spt.set(requeue_checkpoint=False)). Either "
                    "way there is no in-flight state to recover. Refusing "
                    "to silently restart from scratch."
                )
            logging.info(
                f"  → loading {last_ckpt} with weights_only=False (full state)"
            )
            return str(last_ckpt), False

        # Fresh run.
        if self.ckpt_path is None:
            logging.info("  → no ckpt_path; training from scratch.")
            return None, None

        # ckpt_path was already validated (absolute + exists) in __init__.
        logging.info(
            f"  → loading user ckpt_path={self.ckpt_path} with "
            f"weights_only={self.weights_only}"
        )
        return str(self.ckpt_path), self.weights_only

    def _configure_cache_dir_checkpointing(self) -> None:
        """Ensure all checkpoints are saved into ``run_dir/checkpoints/``.

        When ``cache_dir`` is active:
        1. Every user ``ModelCheckpoint`` is redirected to
           ``run_dir/checkpoints/`` (preserving filename/monitor/etc.).
        2. A **requeue checkpoint** (``last.ckpt``, saved after the first
           completed training step and every epoch) is
           always added so that SLURM preemption recovery works even if the
           user's callbacks only save "best" models.
        """
        run_dir = self._run_dir
        save_dir = run_dir / "checkpoints"
        save_dir.mkdir(parents=True, exist_ok=True)

        log_header("CacheDirCheckpointing")
        logging.info(f"  Saving checkpoints to: {save_dir}")

        # Redirect every existing ModelCheckpoint to our save_dir
        for cb in self._trainer.callbacks:
            if isinstance(cb, ModelCheckpoint):
                old_dir = cb.dirpath
                if (
                    old_dir is not None
                    and Path(old_dir).resolve() != save_dir.resolve()
                ):
                    logging.warning(
                        f"  Redirecting ModelCheckpoint from '{old_dir}' "
                        f"to '{save_dir}' (cache_dir is active)"
                    )
                cb.dirpath = str(save_dir)

        # Same redirect for HuggingFaceCheckpointCallback. Without this, an
        # absolute ``save_dir`` (e.g. ``/mnt/data/spt_cache/hf_exports``)
        # gets reused by every array task — 1024 jobs ``rmtree``-ing the
        # same ``last/`` subdir produce ``FileNotFoundError`` storms.
        # Per-run redirection puts each export under
        # ``<run_dir>/hf_exports/`` so concurrency on the export path is
        # impossible by construction.
        try:
            from .callbacks.hf_models import HuggingFaceCheckpointCallback
        except Exception:  # pragma: no cover - HF is optional
            HuggingFaceCheckpointCallback = None
        if HuggingFaceCheckpointCallback is not None:
            hf_save_dir = run_dir / "hf_exports"
            for cb in self._trainer.callbacks:
                if isinstance(cb, HuggingFaceCheckpointCallback):
                    old_dir = cb.save_dir
                    if (
                        old_dir is not None
                        and Path(old_dir).resolve() != hf_save_dir.resolve()
                    ):
                        logging.warning(
                            f"  Redirecting HuggingFaceCheckpointCallback "
                            f"from '{old_dir}' to '{hf_save_dir}' "
                            "(cache_dir is active — prevents races on a shared cache)"
                        )
                    cb.save_dir = hf_save_dir

        # Add a requeue checkpoint (last.ckpt) so preemption recovery works
        # regardless of what the user's callbacks save.  Can be disabled via
        # spt.set(requeue_checkpoint=False) to save time/disk.
        cfg = get_config()
        if cfg.requeue_checkpoint:
            # ``every_n_train_steps`` (when > 0) also saves ``last.ckpt``
            # mid-epoch, so a heavily-preempted (spot) run whose epoch never
            # finishes before preemption still has a checkpoint to resume from.
            # 0 keeps just the first-step and epoch-end saves.
            every_n_steps = cfg.requeue_checkpoint_every_n_steps or None
            requeue_saver = _RequeueCheckpoint(
                dirpath=str(save_dir),
                filename="last",
                save_last=False,
                save_on_train_epoch_end=True,
                every_n_train_steps=every_n_steps,
                verbose=True,
                enable_version_counter=False,
            )
            self._trainer.callbacks.append(requeue_saver)
            logging.info(
                "  Added requeue checkpoint (filename='last', first step + epoch end, "
                f"every_n_train_steps={every_n_steps})"
            )
        elif "SLURM_JOB_ID" in os.environ:
            logging.warning(
                "! Requeue checkpoint disabled "
                "(spt.set(requeue_checkpoint=False)) but running under SLURM. "
                "If this run is preempted the next requeue will fail with "
                "'REQUEUE but no last.ckpt to resume from' — Manager looks "
                "for that file to recover in-flight state."
            )
        else:
            logging.info(
                "  Requeue checkpoint disabled (spt.set(requeue_checkpoint=False))"
            )

    @staticmethod
    def _warn_hydra_conflicts() -> None:
        """Emit warnings when Hydra settings may conflict with the run directory."""
        try:
            from hydra.core.hydra_config import HydraConfig

            if not HydraConfig.initialized():
                return
            hcfg = HydraConfig.get()
            if getattr(hcfg.job, "chdir", False):
                logging.warning(
                    "! Hydra job.chdir=True detected. stable_pretraining's "
                    "cache_dir overrides output paths — Hydra's chdir is "
                    "redundant and may cause confusion."
                )
            # run.dir / sweep.dir
            try:
                run_dir_cfg = hcfg.run.dir
                if run_dir_cfg:
                    logging.warning(
                        f"! Hydra run.dir='{run_dir_cfg}' will be ignored for "
                        "trainer outputs (cache_dir takes precedence)."
                    )
            except Exception:
                pass
            try:
                sweep_dir_cfg = hcfg.sweep.dir
                if sweep_dir_cfg:
                    logging.warning(
                        f"! Hydra sweep.dir='{sweep_dir_cfg}' will be ignored for "
                        "trainer outputs (cache_dir takes precedence)."
                    )
            except Exception:
                pass
        except Exception:
            pass  # Hydra not active

    def _inject_registry_logger(self) -> None:
        """Auto-add :class:`RegistryLogger`.

        ``RegistryLogger`` is a :class:`~lightning.pytorch.loggers.CSVLogger`
        subclass — a single logger captures per-step CSV metrics and
        writes a ``sidecar.json`` + ``heartbeat`` file for fast querying
        via ``spt registry …``.  Works with or without ``cache_dir``:

        * **With ``cache_dir``**: run writes under
          ``{cache_dir}/runs/YYYYMMDD/HHMMSS/{run_id}/``.
        * **Without ``cache_dir``**: falls back to the Trainer's
          ``default_root_dir``.

        Can be disabled via ``spt.set(default_loggers={"registry": False})``.
        If a sibling :class:`CSVLogger` is already present, the
        ``RegistryLogger`` replaces it to avoid two writers on the same
        ``metrics.csv``.
        """
        cfg = get_config()
        if not cfg.default_loggers.get("registry", True):
            return

        from .registry.logger import RegistryLogger

        # Resolve run_dir + run_id.  Manager._resolve_run_dir already
        # populated these when cache_dir is set.
        if hasattr(self, "_run_dir") and self._run_dir is not None:
            run_dir = str(self._run_dir)
            run_id = self._run_id
        else:
            run_dir = str(Path(self._trainer.default_root_dir).resolve())
            run_id = _generate_run_id()

        # Drop only ``CSVLogger`` instances that aren't us — RegistryLogger
        # *is* a CSVLogger and the two would otherwise race on the same
        # ``metrics.csv``. Anything else is kept as-is: a user who passes
        # ``TensorBoardLogger`` (or ``logger=True`` which auto-creates one)
        # gets to keep TB writing to its own ``lightning_logs/`` dir;
        # ``WandbLogger``/``TrackioLogger``/etc. are obviously kept.
        self._trainer.loggers = [
            lgr
            for lgr in self._trainer.loggers
            if not (
                isinstance(lgr, lightning.pytorch.loggers.CSVLogger)
                and not isinstance(lgr, RegistryLogger)
            )
        ]

        registry_logger = RegistryLogger(run_dir=run_dir, run_id=run_id)
        # Insert at index 0 so ``trainer.logger`` (the singular alias for
        # ``loggers[0]``) resolves to RegistryLogger. Callbacks gating on
        # ``hasattr(trainer.logger, "log_image")`` then route media through
        # us, not whatever Lightning happens to put first (e.g. an
        # auto-created ``TensorBoardLogger`` when ``logger`` was left unset).
        self._trainer.loggers.insert(0, registry_logger)

        log_header("RegistryLogger")
        logging.info(f"  run_dir: {registry_logger.run_dir}")
        logging.info(f"  run_id:  {registry_logger.run_id}")
        if registry_logger._tags:
            logging.info(f"  tags:    {registry_logger._tags}")

    def _flatten_hydra_config(self) -> dict:
        """Build a flat dot-separated dict from the raw Hydra configs.

        Collects ``trainer``, ``module``, and ``data`` DictConfigs, flattens
        them with ``pd.json_normalize``, and recursively expands lists.
        Returns an empty dict when everything is already instantiated.
        """
        config = {}
        if isinstance(self.trainer, (dict, DictConfig)):
            config["trainer"] = OmegaConf.to_container(self.trainer, resolve=True)
        if isinstance(self.module, (dict, DictConfig)):
            config["module"] = OmegaConf.to_container(self.module, resolve=True)
        if isinstance(self.data, (dict, DictConfig)):
            config["data"] = OmegaConf.to_container(self.data, resolve=True)
        if not config:
            return {}

        config = pd.json_normalize(config, sep=".").to_dict(orient="records")[0]
        while True:
            changed = False
            for k in list(config.keys()):
                if isinstance(config[k], list):
                    changed = True
                    for i, v in enumerate(config[k]):
                        config[f"{k}.{i}"] = v
                    del config[k]
            if changed:
                config = pd.json_normalize(config, sep=".").to_dict(orient="records")[0]
            else:
                break
        return config

    def _maybe_skip_sanity_on_requeue(self) -> None:
        """Disable Lightning's validation sanity-check on SLURM requeue.

        Lightning runs ``num_sanity_val_steps`` validation batches at the
        start of every ``trainer.fit()`` call to surface val-pipeline
        errors early. On a SLURM preempt-resume that's redundant: the
        original launch already validated the pipeline, and re-running
        the sanity check wastes time + pollutes the resume logs.

        We detect requeue via :func:`_is_slurm_requeue` (which reads
        ``SLURM_RESTART_COUNT >= 1`` — set only on actual SLURM-driven
        restarts, never on interactive ``srun --pty`` reruns). When
        detected, we force ``trainer.num_sanity_val_steps = 0`` for
        this fit call. Users who specifically want sanity on resume
        can set the attribute back on the trainer between
        ``Manager(...)`` construction and ``Manager()`` invocation.
        """
        if not _is_slurm_requeue():
            return
        current = getattr(self._trainer, "num_sanity_val_steps", 0)
        if current == 0:
            return  # already disabled, nothing to do
        logging.info(
            f"  SLURM requeue detected (SLURM_RESTART_COUNT>=1); "
            f"forcing num_sanity_val_steps {current} -> 0 for this fit. "
            "Sanity check already ran in the original launch."
        )
        self._trainer.num_sanity_val_steps = 0

    def _prepare_manual_optimization(self) -> None:
        """Let a manual-optimization module accept Trainer-level grad clip / accumulation.

        Lightning's ``_verify_manual_optimization_support`` validator *raises*
        when a manual-optimization module (``automatic_optimization is False``,
        which every :class:`~stable_pretraining.Module` is) is paired with a
        Trainer that has ``gradient_clip_val > 0`` or
        ``accumulate_grad_batches != 1`` — because under manual optimization
        Lightning cannot apply them automatically. ``Module.training_step``
        *does* apply them itself (strategy-aware clipping via
        ``self.clip_gradients`` + frequency-based accumulation), so the
        validation is the only obstacle.

        That validator runs at the very start of ``trainer.fit()`` — before any
        ``LightningModule`` hook (``setup`` / ``configure_model``) — so the only
        clean place to defuse it is here, right before ``fit``. We move the two
        values onto ``*_`` attributes that ``Module.on_train_start`` reads back,
        then reset the originals so Lightning's validator passes. This replaces
        a previous global monkey-patch of Lightning's private validator
        function; doing it here keeps the behavior identical for the supported
        ``Manager`` entry point without reaching into Lightning internals.

        No-op for automatic-optimization modules (Lightning handles clipping /
        accumulation natively for those) and when neither value is set.
        """
        module = self.instantiated_module
        trainer = self._trainer
        # Automatic-optimization modules let Lightning handle clip/accumulation;
        # never strip those (it would silently disable them).
        if getattr(module, "automatic_optimization", True):
            if trainer.gradient_clip_val:
                # Lightning does not clip the gradients of fused optimizers.
                from . import _fast

                _fast.set_enabled(False)
            return

        if trainer.gradient_clip_val is not None and trainer.gradient_clip_val > 0:
            trainer.gradient_clip_val_ = trainer.gradient_clip_val
            trainer.gradient_clip_algorithm_ = trainer.gradient_clip_algorithm
            trainer.gradient_clip_val = None
            logging.info(
                "  manual-opt: moved gradient_clip_val="
                f"{trainer.gradient_clip_val_} (algorithm="
                f"{trainer.gradient_clip_algorithm_}) onto trainer.gradient_clip_val_; "
                "Module.training_step applies it via self.clip_gradients()."
            )

        if trainer.accumulate_grad_batches != 1:
            trainer.accumulate_grad_batches_ = trainer.accumulate_grad_batches
            trainer.accumulate_grad_batches = 1
            logging.info(
                "  manual-opt: moved accumulate_grad_batches="
                f"{trainer.accumulate_grad_batches_} onto "
                "trainer.accumulate_grad_batches_; Module.training_step steps "
                "optimizers on the accumulation boundary."
            )

    def _inject_hydra_hparams(self) -> None:
        """Inject the full flattened Hydra config into the module's hparams.

        Called right before ``trainer.fit()`` so that Lightning's built-in
        ``_log_hyperparams`` sends the config to **all** loggers (wandb,
        CSV, TensorBoard, registry, etc.) automatically — no per-logger
        special-casing required.
        """
        flat = self._flatten_hydra_config()
        if not flat:
            return
        module = self.instantiated_module
        module.save_hyperparameters(flat)
        log_header("HydraHparams")
        logging.info(f"  Injected {len(flat)} config keys into module.hparams")

    @rank_zero_only
    def init_and_sync_wandb(self):
        """Handles some utilities for WandB."""
        wandb_logger = find_wandb_logger(self._trainer)
        if wandb_logger is None:
            return
        log_header("Wandb")

        # Anchor wandb's local files (the ``wandb/`` run tree) to the unique
        # run_dir *before* the experiment is created — accessing
        # ``.experiment`` below triggers ``wandb.init(**_wandb_init)``.
        # Lightning's WandbLogger defaults ``dir``/``save_dir`` to CWD, which
        # is NOT covered by ``default_root_dir`` (unlike CSV/TensorBoard
        # loggers). Without this, parallel jobs sharing a CWD all dump their
        # ``wandb/`` trees into the same place instead of each job's run_dir.
        run_dir = getattr(self, "_run_dir", None)
        already_running = WANDB_AVAILABLE and wandb.run is not None
        if run_dir is not None and not already_running:
            run_dir_str = str(run_dir)
            wandb_logger._wandb_init["dir"] = run_dir_str
            wandb_logger._save_dir = run_dir_str
            logging.info(f"  Anchored wandb dir to {run_dir_str}")

        exp = wandb_logger.experiment

        if exp.offline:
            previous_run = self._wandb_previous_dir(wandb_logger)
            if previous_run is None:
                return
            logging.info(f"  Found a previous run ({previous_run}), reusing config")
            with open(previous_run / "files/wandb-config.json", "r") as f:
                last_config = json.load(f)
            # at most last_config has an extra `ckpt_path`
            exp.config.update(last_config)
            logging.info("  reloaded!")
        elif WANDB_AVAILABLE and wandb.run and len(wandb.config.keys()):
            logging.info("  a Wandb config is provided, not uploading Hydra's:")
        else:
            logging.info("  Wandb's config is empty, trying to use Hydra's")
            config = self._flatten_hydra_config()
            if not config:
                logging.info(
                    "  Everything already instantiated, nothing is added to config!"
                )
                return
            logging.info(f"  Final Hydra's config has {len(config)} items")
            if WANDB_AVAILABLE and wandb.run:
                wandb.config.update(config)

    @property
    def instantiated_module(self):
        """Lazily instantiate and return the ``LightningModule``.

        If ``module`` was supplied as a ``dict`` or ``DictConfig``, it is
        instantiated via ``hydra.utils.instantiate`` on first access and the
        result is cached. If it was supplied as a pre-built ``pl.LightningModule``
        instance it is returned as-is.

        Returns:
            pl.LightningModule: The instantiated module ready for training.
        """
        if hasattr(self, "_instantiated_module"):
            return self._instantiated_module
        if not isinstance(self.module, pl.LightningModule):
            logging.info("  instantiating pl_module...")
            # with self._trainer.init_module():
            self._instantiated_module = hydra.utils.instantiate(
                self.module, _convert_="object"
            )
            logging.success("✓ module instantiated")
        else:
            self._instantiated_module = self.module
        return self._instantiated_module

    @property
    def instantiated_data(self):
        """Lazily instantiate and return the ``LightningDataModule``.

        If ``data`` was supplied as a ``dict`` or ``DictConfig``, it is
        instantiated via ``hydra.utils.instantiate`` on first access and the
        result is cached. If it was supplied as a pre-built
        ``pl.LightningDataModule`` instance it is returned as-is.

        Returns:
            pl.LightningDataModule: The instantiated data module ready for use.
        """
        if hasattr(self, "_instantiated_data"):
            return self._instantiated_data
        if not isinstance(self.data, pl.LightningDataModule):
            self._instantiated_data = hydra.utils.instantiate(
                self.data, _convert_="object", _recursive_=False
            )
            logging.success("✓ data instantiated")
        else:
            self._instantiated_data = self.data
        return self._instantiated_data

    def _cfg_has(self, key: str) -> bool:
        """True if ``self.trainer`` config sets ``key`` to a real value."""
        cfg = self.trainer
        if isinstance(cfg, DictConfig):
            return key in cfg and not OmegaConf.is_missing(cfg, key)
        if isinstance(cfg, dict):
            return key in cfg and cfg[key] is not None
        return False

    def _effective_device_count(self) -> Optional[int]:
        """Best-effort resolution of the Trainer's device count from config.

        Returns ``None`` when it can't be determined or the accelerator is CPU.
        """
        import torch
        from omegaconf import ListConfig

        cfg = self.trainer
        accel = cfg.get("accelerator", "auto") if hasattr(cfg, "get") else "auto"
        if str(accel) in ("cpu", "tpu", "mps"):
            return None
        devices = cfg.get("devices", "auto") if hasattr(cfg, "get") else "auto"
        if isinstance(devices, (list, tuple, ListConfig)):
            return len(devices)
        if isinstance(devices, bool):  # guard: bool is an int subclass
            return None
        if isinstance(devices, int):
            return torch.cuda.device_count() if devices == -1 else devices
        if devices in ("auto", "-1", None):
            return torch.cuda.device_count() if torch.cuda.is_available() else None
        try:
            return int(devices)
        except (TypeError, ValueError):
            return None

    def _apply_fast_trainer_defaults(self) -> None:
        """Fill in throughput-oriented Trainer defaults when fast mode is on.

        Driven by ``spt.make_it_fast()`` (the process-global tag in
        :mod:`stable_pretraining._fast`). Only fills in what the user left
        unset — explicit ``trainer`` config always wins. Precision and the DDP
        strategy are fixed at Trainer construction, so a pre-built
        ``pl.Trainer`` can't be tuned here and we warn instead.
        """
        from . import _fast

        if not _fast.enabled():
            return

        if isinstance(self.trainer, pl.Trainer):
            if self.trainer.world_size > 1:
                logging.info(
                    "  DDP communication is not tuned, as `trainer` is already built; "
                    "pass it as a config dict to tune it"
                )
            return
        if not isinstance(self.trainer, (dict, DictConfig)):
            return

        import torch

        # --- precision: default to bf16-mixed when supported & unset ---
        if not self._cfg_has("precision"):
            if self._wants_tpu() or (
                torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            ):
                self.trainer["precision"] = "bf16-mixed"
                self._auto_precision = True
                logging.info("  make_it_fast: trainer.precision → bf16-mixed")
            else:
                logging.info(
                    "  make_it_fast: bf16 unsupported here; leaving precision default"
                )

        # --- DDP comm tuning (multi-GPU only) ---
        self._maybe_tune_ddp_strategy()

    def _enable_fast_kernels(self) -> None:
        """Turn on what ``make_it_fast()`` does, for a run on CUDA."""
        import torch

        from . import _fast, make_it_fast

        trainer = self.trainer
        if _fast.enabled() or not get_config().auto_speedup:
            return
        if not torch.cuda.is_available():
            return
        passed = set()
        if isinstance(trainer, pl.Trainer):
            if trainer.strategy.root_device.type != "cuda":
                return
            passed = getattr(trainer, "_spt_passed", passed)
        elif self._cfg_has("accelerator") and trainer["accelerator"] == "cpu":
            return
        make_it_fast(
            tf32=False,  # decided in ``_setup_speed``
            matmul_precision=None,
            cudnn_benchmark=not passed & {"benchmark", "deterministic"},
            verbose=False,
        )

    def _choose_precision(self) -> str:
        """Use bf16 if the user chose no precision; describe the result."""
        trainer = self._trainer
        if getattr(self, "_auto_precision", False):
            trainer._spt_auto_bf16 = True
            return "bf16-mixed (automatic)"
        reason = why_not_bf16(trainer)
        if reason is None:
            set_precision(trainer, bf16=True)
            return "bf16-mixed (automatic, pass precision to choose)"
        return f"{trainer.precision} ({reason})"

    def _why_not_compile(self) -> Optional[str]:
        """Reason to leave the model uncompiled, or ``None`` to compile it."""
        trainer, module = self._trainer, self.instantiated_module
        if self.compile is not None:
            whole = "the whole module is compiled instead, " if self.compile else ""
            return f"{whole}as you passed compile={self.compile}"
        if not get_config().auto_speedup:
            return "turned off by auto_speedup=False"
        device = trainer.strategy.root_device.type
        if device != "cuda":
            return f"only automatic on CUDA, not on {device}"
        strategy = type(trainer.strategy).__name__
        if any(name in strategy for name in ("FSDP", "ModelParallel", "DeepSpeed")):
            return f"not supported with {strategy}"
        if any(m._compiled_call_impl is not None for m in module.modules()):
            return "you already compiled some modules"
        # Compiling takes up to a minute: too long for a debugging run.
        steps = trainer.max_steps if trainer.max_steps > 0 else float("inf")
        if isinstance(trainer.limit_train_batches, int) and trainer.max_epochs:
            epochs = trainer.max_epochs if trainer.max_epochs > 0 else float("inf")
            steps = min(steps, trainer.limit_train_batches * epochs)
        if trainer.fast_dev_run or steps < 500:
            return "the run is shorter than 500 steps"
        return None

    def _setup_speed(self) -> None:
        """Compile the model if it is safe, and log what makes the run fast or slow."""
        log_header("Speed")
        module = self.instantiated_module
        reason = self._why_not_compile()
        if reason is None:
            from .backbone.utils import compile_blocks

            if compile_blocks(module):
                compiled = Counter(
                    type(m).__name__
                    for m in module.modules()
                    if m._compiled_call_impl is not None
                )
                names = ", ".join(f"{n} {name}" for name, n in compiled.items())
                logging.info(f"  compile: {names} (the first steps are slow)")
            else:
                logging.info("  compile blocks: off, the model has no repeated blocks")
        else:
            logging.info(f"  compile blocks: off, {reason}")

        import torch

        # Plain float32 products are several times slower than TF32 ones, which
        # convolutions already use by default. "highest" is PyTorch's default.
        on_cuda = self._trainer.strategy.root_device.type == "cuda"
        if get_config().auto_speedup and on_cuda:
            if torch.get_float32_matmul_precision() == "highest":
                torch.set_float32_matmul_precision("high")
                logging.info("  float32 matrix products: TF32 (automatic)")
        logging.info(f"  precision: {self._choose_precision()}")
        logging.info("  debug without automatic speedups: spt.set(auto_speedup=False)")

    def _maybe_tune_ddp_strategy(self) -> None:
        """Replace a plain DDP strategy with a comm-tuned ``DDPStrategy``.

        Conservative: only touches the unset / plain-string DDP cases. A custom
        strategy object, or a non-DDP strategy (fsdp/deepspeed/…), is left
        untouched, as is any single-device run.
        """
        cfg = self.trainer
        strategy = cfg.get("strategy", None) if hasattr(cfg, "get") else None

        _tunable = (
            None,
            "auto",
            "ddp",
            "ddp_spawn",
            "ddp_find_unused_parameters_true",
            "ddp_find_unused_parameters_false",
        )
        if not (strategy is None or isinstance(strategy, str)):
            return  # user configured a strategy object/dict explicitly
        if strategy not in _tunable:
            return  # fsdp / deepspeed / other — don't touch

        n = self._effective_device_count()
        if n is None or n <= 1:
            return  # single-device: DDP tuning is irrelevant

        find_unused = strategy == "ddp_find_unused_parameters_true"
        # A nested ``_target_`` dict so hydra.utils.instantiate builds it; this
        # also slots cleanly into a DictConfig (a built object would not).
        cfg["strategy"] = {
            "_target_": "lightning.pytorch.strategies.DDPStrategy",
            "find_unused_parameters": find_unused,
            "gradient_as_bucket_view": True,
        }
        logging.info(
            f"  make_it_fast: trainer.strategy → tuned DDP "
            f"(find_unused_parameters={find_unused}, gradient_as_bucket_view=True)"
        )

    def _wants_tpu(self) -> bool:
        """True if the trainer config asks for ``accelerator: tpu`` and one is usable."""
        from .utils.tpu import TPU_DEVICE_TYPE, is_tpu_available

        cfg = self.trainer
        if not isinstance(cfg, (dict, DictConfig)):
            return False
        return cfg.get("accelerator", None) == TPU_DEVICE_TYPE and is_tpu_available()

    def _launch_multi_chip_tpu(self) -> None:
        """Start one worker per chip for a multi-chip ``accelerator: tpu`` run."""
        from .utils.tpu import TPU_DEVICE_TYPE, TPUAccelerator, launch_tpu_workers

        cfg = self.trainer
        if not isinstance(cfg, (dict, DictConfig)):
            return
        # only the config and the import are checked: the launching process
        # must not touch a chip
        if cfg.get("accelerator", None) != TPU_DEVICE_TYPE:
            return
        try:
            import torch_tpu  # noqa: F401
        except ImportError:
            return
        launch_tpu_workers(TPUAccelerator.parse_devices(cfg.get("devices", None)))

    def _resolve_tpu_accelerator(self) -> None:
        """Route ``accelerator: tpu`` through ``torch_tpu`` when it is installed.

        Without ``torch_tpu`` the config is left alone, so Lightning's own
        (``torch_xla``) handling and error message still apply.
        """
        from .utils.tpu import resolve_tpu_trainer_config

        if self._wants_tpu():
            resolve_tpu_trainer_config(self.trainer)

    def __call__(self):
        """Run a full training loop — seed, build, checkpoint, fit, teardown.

        This is the primary programmatic entry point. Calling ``manager()``
        performs the following steps in order:

        1. Seeds the global RNG via ``seed_everything``.
        2. Resolves (or creates) a ``run_dir`` under ``cache_dir`` for
           checkpointing and logger output.  No-op when ``cache_dir`` is not
           configured.
        3. Instantiates the ``Trainer`` and its callbacks from config (if not
           pre-built), injecting the ``run_dir`` into ``default_root_dir``
           and wiring any ``Module``-aware callbacks.
        4. Auto-detects ``TeacherStudentWrapper`` in the module and appends
           ``TeacherStudentCallback`` when found.
        5. Restores any wandb / Trackio / SwanLab run IDs from checkpoint
           sidecars so that the resumed logger run continues rather than
           starting fresh.
        6. Configures checkpointing: either ``cache_dir`` mode (save to
           ``run_dir/checkpoints/``, auto-detect ``last.ckpt`` for SLURM
           requeue) or legacy mode (user-supplied ``ckpt_path``).
        7. Calls ``Trainer.fit(module, datamodule=data, ckpt_path=...)``.
        8. Dumps any buffered wandb offline data after fit completes.

        Note:
            Prefer ``manager()`` over calling ``Trainer.fit`` directly.
            ``Manager`` handles SLURM preemption, deterministic run IDs, and
            multi-logger resume logic that ``Trainer`` alone does not provide.
        """
        self._launch_multi_chip_tpu()
        log_header("WorkingDirectory")
        logging.info(f"  cwd: {Path().resolve()}")
        log_header("Seed")
        logging.info(f"  seed: {self.seed}")
        seed_everything(self.seed, workers=True)

        # --- cache_dir: resolve run directory and inject into trainer config ---
        run_dir = self._resolve_run_dir()
        if run_dir is not None:
            self._inject_run_dir_into_trainer_config(run_dir)
            self._warn_hydra_conflicts()

        # make_it_fast(): fill in bf16-mixed precision + tuned DDP comm for any
        # config-dict trainer (only where the user left them unset).
        self._enable_fast_kernels()
        self._apply_fast_trainer_defaults()
        self._resolve_tpu_accelerator()

        if isinstance(self.trainer, pl.Trainer):
            self._trainer = self.trainer
        else:
            if "callbacks" in self.trainer:
                logging.info("  instantiating callbacks...")
                callbacks = hydra.utils.instantiate(
                    self.trainer.callbacks, _convert_="object"
                )
                for i, callback in enumerate(callbacks):
                    if not callable(callback):
                        continue
                    assert ["module"] == get_required_fn_parameters(callback)
                    callbacks[i] = callback(module=self.instantiated_module)
                logging.success("✓ callbacks instantiated")
                del self.trainer.callbacks

            else:
                callbacks = []

            # we use the following partial to give our init callbacks manually since otherwise
            # hydra instantiate throws an error
            self._trainer = hydra.utils.instantiate(
                self.trainer, _convert_="object", _partial_=True
            )
            self._trainer = self._trainer(callbacks=callbacks)
            if not isinstance(self._trainer, pl.Trainer):
                raise ValueError("`trainer` should be a Trainer")
            logging.success("✓ trainer instantiated")

        # Persist run_dir in every checkpoint so requeue can restore it.
        # Also passes cache_dir so the callback can verify (and self-heal)
        # the SLURM index entry on ``on_train_start`` — see
        # :class:`_RunDirCallback` for the rationale.
        if run_dir is not None:
            cfg = get_config()
            cache_dir = cfg.cache_dir
            self._trainer.callbacks.append(
                _RunDirCallback(str(run_dir), cache_dir=cache_dir)
            )

        # Always inject RegistryLogger + CSVLogger (works with or without cache_dir)
        self._inject_registry_logger()

        # Auto-detect TeacherStudentWrapper and add callback if needed
        # This runs AFTER trainer is set up, regardless of how it was created
        from .callbacks.teacher_student import TeacherStudentCallback

        needs_teacher_student = False
        for module in self.instantiated_module.modules():
            if hasattr(module, "update_teacher") and hasattr(module, "teacher"):
                needs_teacher_student = True
                break

        if needs_teacher_student:
            # Check if TeacherStudentCallback is already in the list
            has_ts_callback = any(
                isinstance(cb, TeacherStudentCallback) for cb in self._trainer.callbacks
            )
            if not has_ts_callback:
                logging.success(
                    "✓ Auto-detected TeacherStudentWrapper, adding TeacherStudentCallback"
                )
                self._trainer.callbacks.append(TeacherStudentCallback())

        self._maybe_restore_wandb_run_id()
        self._maybe_restore_trackio_run()
        self._maybe_restore_swanlab_run()
        self.init_and_sync_wandb()
        print_logger_info(self._trainer.logger)
        print_signal_info("after submitit setup (spt SIGTERM installed in __init__)")

        self._setup_speed()

        log_header("Callbacks")
        logging.info(f"  count: {len(self._trainer.callbacks)}")

        # --- Checkpointing setup (load vs save are separate concerns) ---
        if run_dir is not None:
            # cache_dir mode: save always goes to run_dir/checkpoints/,
            # load is resolved separately (user ckpt_path or requeue auto-detect)
            self._configure_cache_dir_checkpointing()
            ckpt_path, weights_only_for_load = self._resolve_load_path(run_dir)
        else:
            # Legacy mode (no cache_dir configured): ckpt_path controls both
            # load and save location. No SLURM-requeue auto-discovery — the
            # user is responsible for resume.
            if "SLURM_JOB_ID" in os.environ and self.ckpt_path is None:
                logging.warning(
                    "Using SLURM but no cache_dir + no ckpt_path: a requeue "
                    "will restart from scratch. Configure cache_dir via "
                    "spt.set(cache_dir=...) for proper preempt/requeue."
                )
            else:
                self._configure_checkpointing()
            ckpt_path = str(self.ckpt_path) if self.ckpt_path else None
            weights_only_for_load = self.weights_only

        if self.compile:
            logging.warning("Compiling module!")
            from .utils.tpu import TPU_DEVICE_TYPE, TPUAccelerator

            if isinstance(self._trainer.accelerator, TPUAccelerator):
                self.instantiated_module.compile(backend=TPU_DEVICE_TYPE, dynamic=False)
            else:
                self.instantiated_module.compile()

        fit_kwargs = {
            "datamodule": self.instantiated_data,
            "ckpt_path": ckpt_path,
        }
        if "weights_only" in inspect.signature(self._trainer.fit).parameters:
            if ckpt_path is not None:
                fit_kwargs["weights_only"] = weights_only_for_load
        elif ckpt_path is not None and weights_only_for_load is not None:
            logging.warning(
                "! Installed Lightning Trainer.fit does not accept "
                "`weights_only`; ignoring requested "
                f"weights_only={weights_only_for_load}. The checkpoint at "
                f"{ckpt_path} will be loaded with Lightning's default policy."
            )

        # Inject the full flattened Hydra config into the module's hparams
        # so Lightning's _log_hyperparams sends it to ALL loggers automatically
        # (wandb, CSV, TensorBoard, registry, etc.)
        self._inject_hydra_hparams()

        # On SLURM requeue (preempt-resume), Lightning would otherwise
        # re-run its validation sanity check at the start of fit. That's
        # wasteful and pollutes the logs — sanity already ran in the
        # original launch, and on resume we know the val pipeline works.
        # Force ``num_sanity_val_steps=0`` for the duration of this fit
        # call; users who explicitly want it can set the attribute back
        # on the trainer after Manager construction.
        self._maybe_skip_sanity_on_requeue()

        # Defuse Lightning's manual-optimization validation (replaces the old
        # global monkey-patch); must run before trainer.fit() since the
        # validator fires before any LightningModule hook.
        self._prepare_manual_optimization()

        log_header("TrainerFit")
        logging.info(f"  ckpt_path:     {ckpt_path}")
        logging.info(f"  weights_only:  {weights_only_for_load}")
        # Handler was installed at the top of Manager.__init__ so it covers
        # the data/DDP setup window. Just confirm the binding is still ours
        # before Lightning's _SignalConnector composes itself in.
        print_signal_info("before Trainer.fit() (handler installed in __init__)")
        logging.info(
            "  → entering Trainer.fit(); lightning's _SignalConnector will now "
            "register its own handlers. SIGTERM will become "
            "_HandlersCompose([_sigterm_notifier_fn, _sigterm_handler_fn, "
            "spt._handler]); USR-sig binding from submitit is preserved "
            "(lightning skips USR registration when one already exists)."
        )
        # Wrap fit() so any callback/model error gets a full, flushed,
        # multi-stream traceback in stdout BEFORE it climbs the
        # Hydra/submitit chain (those layers can swallow tracebacks into
        # result.pkl files that never reach SLURM .out logs). We re-raise
        # so the process still exits with a nonzero status — the goal is
        # visibility, not silent recovery.
        try:
            self._trainer.fit(
                self.instantiated_module,
                **fit_kwargs,
            )
        except BaseException as e:
            import sys as _sys
            import traceback as _tb

            _msg = (
                f"\n!!! TRAINER FIT FAILED — {type(e).__name__}: {e}\n"
                f"    epoch={getattr(self._trainer, 'current_epoch', '?')}/"
                f"{getattr(self._trainer, 'max_epochs', '?')}, "
                f"global_step={getattr(self._trainer, 'global_step', '?')}\n"
            )
            # Print to BOTH streams + flush so log captures see it.
            print(_msg, flush=True)
            print(_tb.format_exc(), flush=True)
            _sys.stderr.write(_msg)
            _sys.stderr.write(_tb.format_exc())
            _sys.stderr.flush()
            try:
                logging.exception("Trainer.fit raised — re-raising after loud log")
                print_signal_info("after Trainer.fit() raised")
            except Exception:
                pass
            raise
        # Lightning's _SignalConnector.teardown restores _original_handlers on
        # exit — log what we ended up with so a downstream handler change is
        # immediately visible in the run log.
        print_signal_info("after Trainer.fit() returned")
        if getattr(self._trainer, "_signal_connector", None) is not None and getattr(
            self._trainer._signal_connector, "received_sigterm", False
        ):
            logging.warning(
                "  ⚠ Trainer reports received_sigterm=True — fit() exited "
                "because of SIGTERM. If our forwarder ran, submitit should "
                "have already requeued before this line."
            )
        self._dump_wandb_data()

    def validate(self):
        """Run one validation pass using the configured module and data.

        Calls ``Trainer.validate`` with the lazily-instantiated module and
        data module, then flushes any buffered wandb offline data.  Use this
        after ``__call__`` has already set up the trainer, or standalone when
        only evaluation is needed.
        """
        log_header("TrainerValidate")

        self._trainer.validate(
            self.instantiated_module, datamodule=self.instantiated_data
        )
        self._dump_wandb_data()

    def predict(self):
        """Run inference using the configured module and data.

        Calls ``Trainer.predict`` with the lazily-instantiated module and
        data module, then flushes any buffered wandb offline data.
        """
        log_header("TrainerPredict")

        self._trainer.predict(
            self.instantiated_module, datamodule=self.instantiated_data
        )
        self._dump_wandb_data()

    def test(self):
        """Run the test split using the configured module and data.

        Calls ``Trainer.test`` with the lazily-instantiated module and
        data module, then flushes any buffered wandb offline data.
        """
        log_header("TrainerTest")

        self._trainer.test(self.instantiated_module, datamodule=self.instantiated_data)
        self._dump_wandb_data()
        # wandb.finish()
        # logging.info(f"closing wandb 🗑️")
        # cfg = wandb.run.config.as_dict()
        # return cfg, module.info

    @rank_zero_only
    def _dump_wandb_data(self):
        if not WANDB_AVAILABLE or wandb.run is None or not wandb.run.offline:
            return

        # Print the summary
        logging.info("Summary:")
        summary_dict = wandb.run.summary._as_dict()
        logging.info(json.dumps(summary_dict, indent=2))
        fname = Path(wandb.run.dir) / "wandb-summary.json"
        if fname.is_file():
            raise RuntimeError(f"Summary file already exists {fname}")
        with open(fname, "w") as f:
            json.dump(summary_dict, f)
        logging.success(f"✓ Saved summary at {fname}")
        fname = Path(wandb.run.dir) / "wandb-config.json"
        if fname.is_file():
            raise RuntimeError(f"Config file already exists {fname}")
        with open(fname, "w") as f:
            json.dump(wandb.run.config.as_dict(), f)
        logging.success(f"✓ Saved config at {fname}")

    def _wandb_previous_dir(self, wandb_logger=None):
        if not WANDB_AVAILABLE or not wandb.run:
            return None
        # to remove the /files
        path = Path(wandb.run.dir).parent
        logging.info(f"  fetching previous Wandb runs from {path.parent}")
        # this will be of the form
        # offline-run-20250413_025716-p8117tgi
        runs = list(path.parent.glob(f"offline-run-*-{wandb.run.id}"))
        logging.info(f"  found {len(runs)} run(s):")
        runs = sorted(runs)
        for run in runs:
            logging.info(f"  {run.name}")
        assert runs[-1] == path
        if len(runs) == 1:
            return None
        return runs[-2]

    def save_checkpoint(
        self, path: str = None, upload_wandb: bool = False, verbose=True
    ):
        # TODO: figure out how to flush logging in subprocess
        if verbose:
            print("Entering checkpoint method", flush=True)
        if path is None:
            if hasattr(self, "_run_dir"):
                path = (self._run_dir / "checkpoints" / "checkpoint.ckpt").resolve()
            else:
                path = (Path() / "checkpoint.ckpt").resolve()
            if verbose:
                print(f"  saving checkpoint to local path {path} ...", flush=True)
        else:
            path = Path(os.path.expanduser(path))
            if not path.parent.is_dir():
                path.parent.mkdir(parents=True)
            if verbose:
                print(f"  saving checkpoint to user's path {path} ...", flush=True)
        self._trainer.save_checkpoint(str(path))
        if verbose:
            print("  checkpoint saved", flush=True)
        if upload_wandb:
            self._upload_checkpoint_for_requeue(path)

    @rank_zero_only
    def _upload_checkpoint_for_requeue(self, ckpt_path):
        # if "ckpt_path" in wandb.run.config:
        #     ckpt_path = Path(wandb.run.config["ckpt_path"])
        #     print(f"\t● `ckpt_path` already in config, updating it!", flush=True)

        # else:
        #     ckpt_path = Path(wandb.run.dir) / "checkpoint.ckpt"
        #     print(f"\t● `ckpt_path` set to {ckpt_path}!", flush=True)

        if WANDB_AVAILABLE and wandb.run and not wandb.run.offline:
            print("  Wandb used and online:", flush=True)
            artifact = wandb.Artifact("requeue_checkpoint", "model")
            artifact.add_file(str(ckpt_path))
            artifact.ttl = timedelta(days=30)
            print("  artifact created", flush=True)
            wandb.run.log_artifact(artifact)
            print("  artifact logged", flush=True)
            ckpt_path.unlink()
            print("  local checkpoint deleted", flush=True)
        else:
            print("  Wandb used and offline:", flush=True)
            if WANDB_AVAILABLE and wandb.run:
                wandb.run.config.update({"ckpt_path": str(ckpt_path.resolve())})
            print("  `ckpt_path` added to Wandb config", flush=True)
        # for offline case
        self._dump_wandb_data()

    @staticmethod
    def _matches_template(ckpt_name: str, callback: ModelCheckpoint) -> bool:
        """Checks if a concrete checkpoint filename could have been generated by a callback's template.

        This is a heuristic that handles two cases:
        1.  Guaranteed Match: Checks if the name is 'last.ckpt' and the callback has `save_last=True`.
        2.  Template Match: Checks if all metric keys from the filename template (e.g., "epoch", "step")
            are present in the concrete checkpoint name (e.g., "epoch=10-step=5000.ckpt").

        Args:
            ckpt_name: The concrete filename (e.g., "last.ckpt", "epoch=1-step=100.ckpt").
            callback: The ModelCheckpoint callback instance.

        Returns:
            True if the name is a plausible match, False otherwise.
        """
        import re

        # Case 1: guaranteed `last.pt` case
        ckpt_stem = Path(ckpt_name).stem

        # the user can customize the name for the last checkpoint, so use the callback's property
        if ckpt_stem == callback.CHECKPOINT_NAME_LAST:
            # If the user's path is 'last.ckpt', the callback MUST have `save_last` enabled.
            return bool(callback.save_last)

        # Case 2: versioned `last.pt` case
        if (
            ckpt_stem.startswith(f"{callback.CHECKPOINT_NAME_LAST}-v")
            and callback.save_last
        ):
            return True

        # Case 3: templated filename case
        # Get the template from the callback, using the default if not set.
        template = (
            callback.filename or "{epoch}" + callback.CHECKPOINT_JOIN_CHAR + "{step}"
        )

        # Find all unique metric keys within the template string (e.g., from "{epoch}-{val_loss:.2f}")
        # This regex finds the name inside the curly braces, ignoring any formatting specs.
        template_keys = set(re.findall(r"\{([a-zA-Z0-9_/-]+)", template))

        # If the template has no keys, we can't perform a match, so we assume it's valid if the dir matches.
        if not template_keys:
            return True

        # Check if all keys from the template appear in the concrete filename in the format "key=...".
        # This is how PyTorch Lightning formats them by default.
        filename_keys = set()
        for part in ckpt_stem.split(callback.CHECKPOINT_JOIN_CHAR):
            if callback.CHECKPOINT_EQUALS_CHAR in part:
                filename_keys.add(part.split(callback.CHECKPOINT_EQUALS_CHAR)[0])

        return template_keys == filename_keys

    def _configure_checkpointing(self) -> None:
        """Analyzes user configuration for checkpointing and ensures it's set up correctly.

        This function is designed to handle four primary user scenarios by inspecting
        the state of the Trainer's callbacks and the `ckpt_path` provided to the Manager.
        It provides informative logs for each case and can add a `ModelCheckpoint`
        callback as a safety net if needed.

        Args:
            trainer: The PyTorch Lightning Trainer instance whose callbacks will be checked and
                    potentially modified.
            ckpt_path: The checkpoint path provided to the Manager, which indicates the user's
                    intent to resume from or save to a specific file.
        """
        log_header("CheckpointingSetup")
        trainer = self._trainer
        ckpt_path = self.ckpt_path

        # This flag checks if the user *explicitly* added any ModelCheckpoint
        # instance in their configuration. It runs before Lightning's potential
        # default callback is added.
        is_mc_explicitly_configured = any(
            isinstance(cb, pl.pytorch.callbacks.ModelCheckpoint)
            for cb in trainer.callbacks
        )

        # This flag checks if any of the *explicitly added* callbacks are configured
        # to save to the directory containing the specific path the Manager cares about.
        is_manager_path_handled_by_callback = False
        is_slurm_job = "SLURM_JOB_ID" in os.environ

        if is_mc_explicitly_configured and ckpt_path:
            for callback in trainer.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    # manually resolve the directory path the callback will use.
                    resolved_dirpath = Path(
                        callback._ModelCheckpoint__resolve_ckpt_dir(trainer)
                    ).resolve()

                    if ckpt_path.parent == resolved_dirpath and self._matches_template(
                        ckpt_path.name, callback
                    ):
                        is_manager_path_handled_by_callback = True
                        break

        # Case 1: Intentional ckpt_path, correct callback passed in - do nothing
        if ckpt_path is not None and is_manager_path_handled_by_callback:
            logging.info(
                f"  Checkpoint: `manager.ckpt_path` ({ckpt_path}) is set and a matching `ModelCheckpoint` callback was found to be saving to the same directory."
            )
            if is_slurm_job:
                logging.info(
                    "  This setup is ready for SLURM preemption and requeueing."
                )

        # Case 2: Intentional ckpt_path, but no callback found - assume the user forgot and add a callback
        elif ckpt_path is not None and not is_manager_path_handled_by_callback:
            logging.warning(
                f"! Checkpoint mismatch: `manager.ckpt_path` ({ckpt_path}) was provided, but no matching `ModelCheckpoint` callback was found."
            )
            logging.warning(
                "! Automatically creating a `ModelCheckpoint` to save to the specified path to prevent data loss."
            )

            saver = ModelCheckpoint(
                dirpath=str(ckpt_path.parent),
                filename=ckpt_path.with_suffix("").name,
                save_last=False,  # be explicit, last.ckpt is a special case
                save_on_train_epoch_end=True,
                verbose=True,
                enable_version_counter=False,
            )
            trainer.callbacks.append(saver)
            logging.warning(
                "! Automatic `ModelCheckpoint` callback has been added to the trainer."
            )

        # Case 3: No checkpoint, but with ModelCheckpoint callback - assume we are training from scratch.
        elif ckpt_path is None and is_mc_explicitly_configured:
            logging.info(
                "  Checkpointing: A user-defined `ModelCheckpoint` callback was found. It will be used for saving checkpoints."
            )
            logging.info(
                "  The `Manager` will not manage resuming from a specific path as `manager.ckpt_path` was not provided."
            )
            if is_slurm_job:
                logging.warning(
                    "! SLURM WARNING: Since `manager.ckpt_path` is not set, this job will restart from scratch if requeued, even though checkpoints are being saved elsewhere."
                )

        # Case 4: No checkpoint and no ModelCheckpoint callback - assume we are training without saving checkpoints
        elif ckpt_path is None and not is_mc_explicitly_configured:
            logging.info(
                "  No Checkpointing: No `manager.ckpt_path` was provided and no `ModelCheckpoint` callback was found."
            )
            logging.info("  The model will not be saved during this run.")
            if is_slurm_job:
                logging.error(
                    "  CRITICAL SLURM WARNING: This job will lose all progress if it is preempted or requeued. It is highly recommended to configure checkpointing."
                )

    def _register_trainer(self, trainer):
        if type(trainer) is dict:
            trainer = OmegaConf.create(trainer)
        if type(trainer) is DictConfig:
            self.trainer: DictConfig = copy.deepcopy(trainer)
            # Hydra configs are in struct mode, and keys get added later on
            OmegaConf.set_struct(self.trainer, False)
            logging.debug("  trainer config saved")
        elif isinstance(trainer, pl.Trainer):
            self.trainer = trainer
            logging.debug("  trainer already instantiated")
        else:
            raise ValueError(
                f"`trainer` must be a dict, DictConfig or pl.Trainer, not {type(trainer)}"
            )

    def _register_module(self, module):
        if type(module) is dict:
            module = OmegaConf.create(module)
        if type(module) is DictConfig:
            self.module: DictConfig = copy.deepcopy(module)
            logging.debug("  module config saved")
        elif isinstance(module, pl.LightningModule):
            self.module = module
            logging.debug("  module already instantiated")
        else:
            raise ValueError(
                f"`module` must be a dict, DictConfig or pl.LightningModule, not {type(module)}"
            )
        self.__dict__.pop("_instantiated_module", None)

    def _register_data(self, data):
        if type(data) is dict:
            data = OmegaConf.create(data)
        if type(data) is DictConfig:
            self.data: DictConfig = copy.deepcopy(data)
            logging.debug("  data config saved")
        elif isinstance(data, pl.LightningDataModule):
            self.data = data
            logging.debug("  data already instantiated")
        else:
            raise ValueError(
                f"`data` must be a dict, DictConfig or pl.LightningDataModule, not {type(data)}"
            )
        self.__dict__.pop("_instantiated_data", None)
