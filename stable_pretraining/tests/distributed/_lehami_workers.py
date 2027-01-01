"""Worker bodies for the LeHami DDP tests (importable so spawn can pickle them).

Each worker runs inside an initialized gloo process group (see
:func:`._dist_harness.run_distributed`). Every rank builds the same global
batch, takes its own equal slice, and compares its SIGReg value and gradient
with a single-process reference on the global batch.
"""

from unittest import mock

import torch

B, F, D = 4, 3, 5


def _loss(before_init: bool):
    from stable_pretraining.losses import LeHamiLoss

    if not before_init:
        return LeHamiLoss(n_slices=8)
    # Lightning and Manager build the model before the process group exists.
    with mock.patch("torch.distributed.is_initialized", return_value=False):
        return LeHamiLoss(n_slices=8)


def _sigreg(loss_fn, q_reg: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros(q_reg.shape[0], 1, D)
    return loss_fn(zeros, zeros, zeros, zeros, q_reg)[3]


def _single_process_sigreg(q_reg: torch.Tensor) -> torch.Tensor:
    """SIGReg as a single process would compute it, with no collectives."""
    with mock.patch(
        "stable_pretraining.utils.distributed.is_dist_avail_and_initialized",
        return_value=False,
    ):
        return _sigreg(_loss(before_init=True), q_reg)


def _check_global(rank: int, world_size: int, before_init: bool):
    torch.manual_seed(0)  # identical global batch on every rank
    q_global = torch.randn(B * world_size, F, D, requires_grad=True)
    rows = slice(rank * B, (rank + 1) * B)
    q_local = q_global.detach()[rows].clone().requires_grad_(True)

    value = _sigreg(_loss(before_init=before_init), q_local)
    global_ref = _single_process_sigreg(q_global)
    local_ref = _single_process_sigreg(q_local.detach())
    assert torch.allclose(value, global_ref, rtol=1e-5, atol=1e-6), (value, global_ref)
    assert not torch.allclose(value, local_ref, rtol=1e-3), (value, local_ref)

    # DDP averages parameter gradients over ranks, so each rank's local
    # gradient must be world_size times the global gradient of its samples.
    value.backward()
    global_ref.backward()
    expected = world_size * q_global.grad[rows]
    assert torch.allclose(q_local.grad, expected, rtol=1e-4, atol=1e-6)


def w_sigreg_is_global_when_built_before_init(rank, world_size):
    """The Lightning / Manager order: the loss exists before the process group."""
    _check_global(rank, world_size, before_init=True)


def w_sigreg_is_global_when_built_after_init(rank, world_size):
    """Built inside the process group: same global statistic."""
    _check_global(rank, world_size, before_init=False)
