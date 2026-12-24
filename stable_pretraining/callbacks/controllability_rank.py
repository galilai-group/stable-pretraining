"""ControllabilityRank callback for action-conditioned world-model monitoring."""

from typing import Iterable, Optional, Union

import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as logging

from ..losses.gramreg import infer_controllable_subspace
from .queue import find_or_create_queue_callback
from .registry import log as _spt_log


def _flatten_shape(shape: Union[int, Iterable[int]]) -> int:
    if isinstance(shape, (list, tuple)):
        if len(shape) == 1:
            return int(shape[0])
        return int(torch.prod(torch.tensor(shape)).item())
    return int(shape)


class ControllabilityRank(Callback):
    """Monitor controllable latent rank, distractor leakage, and slow-feature collapse.

    Complements :class:`~stable_pretraining.callbacks.RankMe` for action-conditioned
    world models (such as ``LeWM`` and ``stable-worldmodel``). While ``RankMe`` measures
    unconditional spectral entropy (which reaches full rank even when 90% of latent
    variance encodes uncontrollable background noise), ``ControllabilityRank`` discovers
    three synchronized queues ``(target, action, next_target)`` and logs the
    ``O(D)``-invariant Marchenko-Pastur controllable rank of ``W_SNR``, the fraction of
    variance leaking into ``ker(W_SNR)``, conditional action excitation, and the
    intra-step temporal variance ratio.

    Args:
        name: Unique name used as the primary logged metric key.
        target: Batch/output key containing current latent embeddings ``z_t [B, D]``.
        action: Batch/output key containing applied actions ``a_t [B, M]``.
        next_target: Batch/output key containing next-step embeddings ``z_{t+1} [B, D]``.
        queue_length: Number of transition samples cached across steps.
        target_shape: Embedding dimension ``D`` (or tuple whose product is ``D``).
        action_shape: Action dimension ``M`` (or tuple whose product is ``M``).
        horizon: Finite-horizon controllability rollout depth ``H >= 1``.
        mp_safety: Calibrated Wishart/permutation SNR threshold multiplier.
        num_permutations: Number of deterministic orthogonalized-action permutations
            used to calibrate the multi-step horizon null threshold.
        verbose: When ``True``, also logs ``effective_rank``, ``nullspace_variance_ratio``,
            ``dynamics_r2``, ``action_excitation_ratio``, and ``temporal_variance_fraction``
            to the callback registry. ``None`` inherits global ``spt`` verbosity.
    """

    def __init__(
        self,
        name: str,
        target: str,
        action: str,
        next_target: str,
        queue_length: int,
        target_shape: Union[int, Iterable[int]],
        action_shape: Union[int, Iterable[int]],
        horizon: int = 5,
        mp_safety: float = 3.2,
        verbose: Optional[bool] = None,
        num_permutations: int = 4,
    ) -> None:
        super().__init__()
        self.name = name
        self.target = target
        self.action = action
        self.next_target = next_target
        self.queue_length = int(queue_length)
        self.target_shape = _flatten_shape(target_shape)
        self.action_shape = _flatten_shape(action_shape)
        self.horizon = int(horizon)
        self.mp_safety = float(mp_safety)
        self.num_permutations = int(num_permutations)

        from .utils import resolve_verbose

        self.verbose = resolve_verbose(verbose)
        self._z_queue = None
        self._a_queue = None
        self._z_next_queue = None

    @property
    def state_key(self) -> str:
        """Unique identifier for checkpointing."""
        return f"ControllabilityRank[name={self.name}]"

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Discover or attach synchronized OnlineQueue buffers for (z_t, action, z_next)."""
        if self._z_queue is None:
            self._z_queue = find_or_create_queue_callback(
                trainer,
                self.target,
                self.queue_length,
                self.target_shape,
                torch.float32,
                gather_distributed=True,
                create_if_missing=True,
            )
            self._a_queue = find_or_create_queue_callback(
                trainer,
                self.action,
                self.queue_length,
                self.action_shape,
                torch.float32,
                gather_distributed=True,
                create_if_missing=True,
            )
            self._z_next_queue = find_or_create_queue_callback(
                trainer,
                self.next_target,
                self.queue_length,
                self.target_shape,
                torch.float32,
                gather_distributed=True,
                create_if_missing=True,
            )
            logging.info(
                f"  ControllabilityRank queues: ({self.target}, {self.action}, {self.next_target})"
            )

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: dict,
        batch: dict,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Compute controllable rank and distractor diagnostics on the first validation batch."""
        if batch_idx > 0:
            return

        z_t = self._z_queue.data if self._z_queue is not None else None
        act = self._a_queue.data if self._a_queue is not None else None
        z_next = self._z_next_queue.data if self._z_next_queue is not None else None

        if z_t is None or act is None or z_next is None:
            logging.warning(
                f"! {self.name}: transition queue snapshot unavailable during validation"
            )
            return

        lengths = (int(z_t.shape[0]), int(act.shape[0]), int(z_next.shape[0]))
        if not (lengths[0] == lengths[1] == lengths[2]):
            logging.warning(
                f"! {self.name}: mismatched transition queue lengths {lengths}, skipping unaligned snapshot"
            )
            return

        n_aligned = lengths[0]
        if n_aligned < 8:
            logging.warning(
                f"! {self.name}: insufficient queued transitions ({n_aligned} < 8), skipping"
            )
            return

        if trainer.global_rank == 0:
            with torch.no_grad():
                _, _, diag = infer_controllable_subspace(
                    z_t[-n_aligned:].reshape(n_aligned, -1),
                    act[-n_aligned:].reshape(n_aligned, -1),
                    z_next[-n_aligned:].reshape(n_aligned, -1),
                    horizon=self.horizon,
                    mp_safety=self.mp_safety,
                    num_permutations=self.num_permutations,
                )
                pl_module.log(self.name, float(diag["controllable_rank"]))
                if self.verbose:
                    _spt_log(f"{self.name}/effective_rank", diag["effective_rank"])
                    _spt_log(
                        f"{self.name}/nullspace_variance_ratio",
                        diag["nullspace_variance_ratio"],
                    )
                    _spt_log(f"{self.name}/dynamics_r2", diag["dynamics_r2"])
                    _spt_log(
                        f"{self.name}/action_excitation_ratio",
                        diag["action_excitation_ratio"],
                    )
                    _spt_log(
                        f"{self.name}/temporal_variance_fraction",
                        diag["temporal_variance_fraction"],
                    )
