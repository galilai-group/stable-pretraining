"""Reusable harness + worker bodies for distributed tests.

Worker functions live in this importable module (not in the ``test_*.py`` file)
so that ``torch.multiprocessing``'s *spawn* start method can pickle them by
qualified name in the child processes. Each worker takes ``(rank, world_size)``
and runs inside an initialized process group; assertions failing in any rank are
captured and re-raised on the parent by :func:`run_distributed`.

Both CPU (``gloo``) and GPU (``nccl``) backends are supported; the GPU workers
are only invoked by tests gated on ``>=2`` visible CUDA devices.
"""

import os
import socket
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


# ---------------------------------------------------------------------------
# Spawn harness
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank, world_size, backend, port, fn, error_queue):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        fn(rank, world_size)
        dist.barrier()
    except Exception:  # noqa: BLE001 - propagate full traceback to parent
        error_queue.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_distributed(fn, world_size: int = 2, backend: str = "gloo", timeout: int = 120):
    """Spawn ``world_size`` procs, run ``fn(rank, world_size)`` in each, re-raise failures.

    Args:
        fn: A picklable module-level callable ``(rank, world_size) -> None``.
        world_size: Number of processes to spawn.
        backend: ``"gloo"`` (CPU) or ``"nccl"`` (GPU).
        timeout: Per-process join timeout in seconds.

    Raises:
        AssertionError: If any rank raised, with the rank-sorted tracebacks.
    """
    ctx = mp.get_context("spawn")
    error_queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(
            target=_worker,
            args=(rank, world_size, backend, port, fn, error_queue),
        )
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout)

    errors = []
    while not error_queue.empty():
        errors.append(error_queue.get())
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join()

    if errors:
        errors.sort(key=lambda rt: rt[0])
        report = "\n\n".join(f"--- rank {r} ---\n{tb}" for r, tb in errors)
        raise AssertionError(f"distributed worker(s) failed:\n{report}")


# ---------------------------------------------------------------------------
# Tiny model factories (block-structured so block detection has something to do)
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class TinyBackbone(nn.Module):
    """A minimal transformer-ish backbone: a ``ModuleList`` of residual blocks."""

    def __init__(self, dim: int = 8, depth: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(depth)])
        self.embed_dim = dim

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _PlainBackbone(nn.Module):
    """No ModuleList/Sequential — block detection finds nothing, only root shards."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.embed_dim = dim

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _NestedBackbone(nn.Module):
    """A ModuleList of stages, each itself a ModuleList of blocks (nested units)."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.stages = nn.ModuleList(
            [nn.ModuleList([_Block(dim) for _ in range(2)]) for _ in range(2)]
        )
        self.embed_dim = dim

    def forward(self, x):
        for stage in self.stages:
            for blk in stage:
                x = blk(x)
        return x


def _mesh(device_type: str, world_size: int):
    from torch.distributed.device_mesh import init_device_mesh

    # 1-D data-parallel mesh, matching the dim name our parallelize_fn slices.
    return init_device_mesh(
        device_type, (world_size,), mesh_dim_names=("data_parallel",)
    )


def _is_dtensor(t) -> bool:
    from torch.distributed.tensor import DTensor

    return isinstance(t, DTensor)


# ---------------------------------------------------------------------------
# CPU / gloo workers
# ---------------------------------------------------------------------------


def w_shard_subtree_blocks(rank, world_size):
    """`_shard_subtree` converts every block + the root to DTensor params."""
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    backbone = TinyBackbone(dim=8, depth=3)
    mesh = _mesh("cpu", world_size)
    _shard_subtree(backbone, mesh, None)

    assert all(_is_dtensor(p) for p in backbone.parameters()), (
        "all backbone params should be DTensor after _shard_subtree"
    )
    # forward + backward + a manual SGD step must run on the sharded module
    x = torch.randn(4, 8)
    out = backbone(x)
    out.mean().backward()
    opt = torch.optim.SGD(backbone.parameters(), lr=0.1)
    opt.step()


def w_parallelize_trainable_children_only(rank, world_size):
    """default_parallelize_fn shards backbone/projector but NOT callback containers."""
    import stable_pretraining as spt
    from stable_pretraining.utils.fsdp2 import default_parallelize_fn

    module = spt.Module(
        forward=lambda self, batch, stage: batch,
        backbone=TinyBackbone(dim=8, depth=2),
        projector=nn.Linear(8, 4),
    )
    # A callback-owned module with plain params that must stay untouched.
    module.callbacks_modules["probe"] = nn.Linear(4, 3)

    mesh = _mesh("cpu", world_size)
    default_parallelize_fn(module, mesh)

    # backbone + projector params are sharded...
    assert all(_is_dtensor(p) for p in module.backbone.parameters())
    assert all(_is_dtensor(p) for p in module.projector.parameters())
    # ...but the probe (callback) params are left as plain tensors.
    assert all(
        not _is_dtensor(p) for p in module.callbacks_modules["probe"].parameters()
    ), "callback container params must NOT be sharded"


def w_teacher_student_ema(rank, world_size):
    """TeacherStudentWrapper shards both halves alignedly; EMA runs on DTensors."""
    from stable_pretraining.backbone.utils import TeacherStudentWrapper

    student = TinyBackbone(dim=8, depth=2)
    wrapper = TeacherStudentWrapper(student, base_ema_coefficient=0.5)

    mesh = _mesh("cpu", world_size)
    wrapper.fsdp_setup(mesh, None)  # also asserts aligned wrapping internally

    assert all(_is_dtensor(p) for p in wrapper.student.parameters())
    assert all(_is_dtensor(p) for p in wrapper.teacher.parameters())

    # Make the student differ from the teacher, then EMA-update toward it.
    with torch.no_grad():
        for p in wrapper.student.parameters():
            p.add_(1.0)
    t_before = [p.to_local().clone() for p in wrapper.teacher.parameters()]
    wrapper.train()
    wrapper.update_teacher()
    t_after = [p.to_local() for p in wrapper.teacher.parameters()]

    moved = any(not torch.allclose(a, b) for a, b in zip(t_before, t_after))
    assert moved, "teacher params should move toward student after EMA update"


def w_collectives_roundtrip(rank, world_size):
    """Document the deferred all_gather/all_reduce bug (currently FAILS).

    Used by an ``xfail`` test: when the collectives are fixed this will pass,
    flipping the xfail to xpass so the marker can be removed.
    """
    from stable_pretraining.utils import all_gather, all_reduce

    reduced = all_reduce(torch.tensor([float(rank)]))
    expected_sum = float(sum(range(world_size)))
    assert reduced.item() == expected_sum, (
        f"all_reduce should SUM to {expected_sum}, got {reduced.item()}"
    )

    gathered = torch.cat(all_gather(torch.tensor([float(rank)])), 0)
    assert gathered.tolist() == [float(r) for r in range(world_size)], (
        f"all_gather should concatenate all ranks, got {gathered.tolist()}"
    )


def w_assert_aligned_rejects_dtensor_mismatch(rank, world_size):
    """assert_aligned_wrapping raises when DTensor placements differ."""
    from torch.distributed.tensor import Shard, distribute_tensor

    from stable_pretraining.utils.fsdp2 import assert_aligned_wrapping

    mesh = _mesh("cpu", world_size)

    class _One(nn.Module):
        def __init__(self, placement):
            super().__init__()
            p = nn.Parameter(torch.randn(world_size * 2, world_size * 2))
            # replace with a DTensor sharded along the given dim
            self._p = distribute_tensor(p.detach(), mesh, [placement])

        def parameters(self, recurse=True):
            yield self._p

        def buffers(self, recurse=True):
            return iter(())

    student = _One(Shard(0))
    teacher_ok = _One(Shard(0))
    teacher_bad = _One(Shard(1))

    assert_aligned_wrapping(student, teacher_ok)  # matching → no raise

    raised = False
    try:
        assert_aligned_wrapping(student, teacher_bad)
    except RuntimeError:
        raised = True
    assert raised, "mismatched DTensor placements should raise"


def w_non_block_backbone(rank, world_size):
    """Edge case: backbone with no ModuleList/Sequential → only the root shards."""
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    bb = _PlainBackbone(dim=8)
    _shard_subtree(bb, _mesh("cpu", world_size), None)
    assert all(_is_dtensor(p) for p in bb.parameters())
    bb(torch.randn(4, 8)).mean().backward()  # still trainable


def w_nested_modulelist(rank, world_size):
    """Edge case: nested ModuleLists shard deepest-first without double-wrapping."""
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    bb = _NestedBackbone(dim=8)
    _shard_subtree(bb, _mesh("cpu", world_size), None)
    assert all(_is_dtensor(p) for p in bb.parameters())
    bb(torch.randn(4, 8)).mean().backward()


def w_zero_coeff_teacher_student(rank, world_size):
    """Edge case: ema_coefficient==0 → teacher IS student → shard once, no error."""
    from stable_pretraining.backbone.utils import TeacherStudentWrapper

    student = TinyBackbone(dim=8, depth=2)
    wrapper = TeacherStudentWrapper(
        student, base_ema_coefficient=0.0, final_ema_coefficient=0.0
    )
    assert wrapper.teacher is wrapper.student, "teacher should be the student object"
    wrapper.fsdp_setup(_mesh("cpu", world_size), None)  # must not double-shard/raise
    assert all(_is_dtensor(p) for p in wrapper.student.parameters())
    wrapper.forward_student(torch.randn(4, 8))


def w_ema_numerical_correctness(rank, world_size):
    """Edge case: teacher EMA value is exactly ema*teacher+(1-ema)*student on DTensors."""
    from stable_pretraining.backbone.utils import TeacherStudentWrapper

    torch.manual_seed(0)
    ema = 0.9
    wrapper = TeacherStudentWrapper(
        TinyBackbone(dim=8, depth=1), base_ema_coefficient=ema, warm_init=True
    )
    wrapper.fsdp_setup(_mesh("cpu", world_size), None)
    # After warm-init teacher==student; perturb student so the EMA is non-trivial.
    with torch.no_grad():
        for p in wrapper.student.parameters():
            p.add_(1.0)
    t0 = [p.to_local().clone() for p in wrapper.teacher.parameters()]
    s = [p.to_local().clone() for p in wrapper.student.parameters()]
    wrapper.train()
    wrapper.update_teacher()
    for before, sv, after in zip(t0, s, wrapper.teacher.parameters()):
        expected = ema * before + (1 - ema) * sv
        assert torch.allclose(after.to_local(), expected, atol=1e-5), "EMA value wrong"


def w_multiple_trainable_children(rank, world_size):
    """Edge case: backbone+projector+predictor all shard; callbacks stay plain."""
    import stable_pretraining as spt
    from stable_pretraining.utils.fsdp2 import default_parallelize_fn

    module = spt.Module(
        forward=lambda self, b, s: b,
        backbone=TinyBackbone(dim=8, depth=2),
        projector=nn.Linear(8, 8),
        predictor=nn.Linear(8, 8),
    )
    module.callbacks_modules["probe"] = nn.Linear(8, 3)
    default_parallelize_fn(module, _mesh("cpu", world_size))
    for name in ("backbone", "projector", "predictor"):
        assert all(_is_dtensor(p) for p in getattr(module, name).parameters()), name
    assert all(not _is_dtensor(p) for p in module.callbacks_modules.parameters())


def w_custom_parallelize_fn(rank, world_size):
    """Edge case: Module(parallelize_fn=...) is dispatched instead of the default."""
    import stable_pretraining as spt
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    calls = {}

    def custom(module, device_mesh):
        calls["used"] = True
        _shard_subtree(module.backbone, device_mesh["data_parallel"], None)

    module = spt.Module(
        forward=lambda self, b, s: b,
        backbone=TinyBackbone(dim=8, depth=2),
        parallelize_fn=custom,
    )
    module._device_mesh = _mesh("cpu", world_size)
    module.configure_model()
    assert calls.get("used") is True, "custom parallelize_fn was not called"
    assert all(_is_dtensor(p) for p in module.backbone.parameters())


def w_no_shardable_children_warns(rank, world_size):
    """Edge case: a param-less module → warn + no-op, never raise."""
    import stable_pretraining as spt
    from stable_pretraining.utils.fsdp2 import default_parallelize_fn

    module = spt.Module(forward=lambda self, b, s: b, backbone=nn.Identity())
    default_parallelize_fn(module, _mesh("cpu", world_size))  # must not raise


def w_data_parallel_mesh_2d(rank, world_size):
    """Edge case: a 2-D (data_parallel × tensor_parallel=1) mesh shards over DP only."""
    from torch.distributed.device_mesh import init_device_mesh

    from stable_pretraining.utils.fsdp2 import _data_parallel_mesh, _shard_subtree

    mesh2d = init_device_mesh(
        "cpu", (world_size, 1), mesh_dim_names=("data_parallel", "tensor_parallel")
    )
    dp = _data_parallel_mesh(mesh2d)
    assert dp.size() == world_size, "should slice the data_parallel dim"
    bb = TinyBackbone(dim=8, depth=2)
    _shard_subtree(bb, dp, None)
    assert all(_is_dtensor(p) for p in bb.parameters())
    bb(torch.randn(4, 8)).mean().backward()


# ---------------------------------------------------------------------------
# GPU / nccl workers (only run when >=2 CUDA devices are available)
# ---------------------------------------------------------------------------


def w_fsdp2_gpu_training_step(rank, world_size):
    """End-to-end FSDP2 sharding + a real optimizer step on GPU."""
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    torch.manual_seed(0)
    backbone = TinyBackbone(dim=64, depth=4).cuda()
    mesh = _mesh("cuda", world_size)
    _shard_subtree(backbone, mesh, None)

    assert all(_is_dtensor(p) for p in backbone.parameters())

    opt = torch.optim.AdamW(backbone.parameters(), lr=1e-2)
    x = torch.randn(16, 64, device="cuda")
    before = backbone.blocks[0].fc1.weight.full_tensor().clone()
    loss = backbone(x).pow(2).mean()
    loss.backward()
    opt.step()
    after = backbone.blocks[0].fc1.weight.full_tensor()

    assert torch.isfinite(loss), "loss must be finite under FSDP2"
    assert not torch.allclose(before, after), "params must update after step"


def w_ddp_vs_fsdp2_equivalence(rank, world_size):
    """One SGD step under FSDP2 (split batch) == single-process full-batch step.

    With a mean-reduced loss, FSDP averages per-rank gradients, so sharding the
    model and splitting the global batch across ranks must reproduce the exact
    update a single process would get on the full batch. Verified to tight
    tolerance on the gathered (full) parameters.
    """
    from stable_pretraining.utils.fsdp2 import _shard_subtree

    dim, total_batch, lr = 32, 8 * world_size, 0.1

    # Deterministic global batch identical on every rank.
    gen = torch.Generator(device="cuda").manual_seed(1234)
    full_x = torch.randn(total_batch, dim, device="cuda", generator=gen)

    # --- reference: unsharded model, full batch, one SGD step ---
    torch.manual_seed(7)
    ref = TinyBackbone(dim=dim, depth=2).cuda()
    ref_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    opt_ref = torch.optim.SGD(ref.parameters(), lr=lr)
    ref(full_x).pow(2).mean().backward()
    opt_ref.step()
    ref_after = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    # --- FSDP2: same init, each rank takes its slice of the global batch ---
    torch.manual_seed(7)
    model = TinyBackbone(dim=dim, depth=2).cuda()
    model.load_state_dict(ref_sd)  # identical init to the reference
    mesh = _mesh("cuda", world_size)
    _shard_subtree(model, mesh, None)
    opt = torch.optim.SGD(model.parameters(), lr=lr)

    per = total_batch // world_size
    local_x = full_x[rank * per : (rank + 1) * per]
    # divide by world_size so the SUM of per-rank mean-losses == full-batch mean
    (model(local_x).pow(2).mean() / world_size).backward()
    opt.step()

    if rank == 0:
        for name, p in model.named_parameters():
            full = p.full_tensor()
            expected = ref_after[name]
            assert torch.allclose(full, expected, atol=1e-4, rtol=1e-4), (
                f"FSDP2 param '{name}' diverged from full-batch reference: "
                f"max|Δ|={(full - expected).abs().max().item():.3e}"
            )


# ---------------------------------------------------------------------------
# Collective-op workers (utils.all_gather / all_reduce correctness)
#
# Regression for the bug where ``utils.all_gather`` / ``utils.all_reduce``
# discarded the functional collective's return value and just echoed the local
# input — a silent no-op under DDP that single-GPU CI never caught.
# ---------------------------------------------------------------------------


def w_all_gather_values(rank, world_size):
    """``all_gather`` returns one tensor per rank, in rank order."""
    from stable_pretraining.utils import all_gather

    out = all_gather(torch.tensor([float(rank)]))
    assert len(out) == world_size, (len(out), world_size)
    cat = torch.cat(out, 0)
    expected = torch.arange(world_size, dtype=torch.float)
    assert torch.allclose(cat, expected), (cat, expected)


def w_all_gather_grad(rank, world_size):
    """``all_gather`` is autograd-aware (gradients flow back to the source).

    Every rank computes the same ``sum(gathered**2)`` loss, so the local input
    appears in all ``world_size`` per-rank losses. The functional collective's
    backward reduce-scatters (sums) those gradients across ranks, giving
    ``d/dx_local == 2 * world_size * x_local``. The old no-op implementation
    didn't gather, so it produced ``2 * x_local`` — this assertion catches that.
    """
    from stable_pretraining.utils import all_gather

    x = torch.tensor([float(rank) + 1.0], requires_grad=True)
    out = torch.cat(all_gather(x), 0)
    out.pow(2).sum().backward()
    assert x.grad is not None
    expected = 2.0 * world_size * x.detach()
    assert torch.allclose(x.grad, expected), (x.grad, expected)


def w_all_reduce_sum(rank, world_size):
    """``all_reduce`` returns the SUM across ranks (default op)."""
    from stable_pretraining.utils import all_reduce

    out = all_reduce(torch.tensor([float(rank)]))
    assert out is not None
    expected = float(sum(range(world_size)))
    assert torch.allclose(out, torch.tensor([expected])), (out, expected)


def w_barlow_matches_single_proc(rank, world_size):
    """With identical data on every rank, Barlow loss == single-process loss.

    Validates the global-batch normalization: each rank divides by
    ``local_batch * world_size`` and the partial cross-correlation matrices are
    summed, recovering exactly the single-process result.
    """
    from stable_pretraining.losses import BarlowTwinsLoss
    from stable_pretraining.losses.utils import off_diagonal

    torch.manual_seed(0)  # identical data on every rank
    z_i = torch.randn(8, 16)
    z_j = torch.randn(8, 16)
    loss = BarlowTwinsLoss(lambd=5e-3)(z_i, z_j)

    def _norm(z):
        return (z - z.mean(0)) / (z.std(0) + 1e-5)

    c = _norm(z_i).T @ _norm(z_j) / z_i.size(0)
    ref = (torch.diagonal(c) - 1).pow(2).sum() + 5e-3 * off_diagonal(c).pow(2).sum()
    assert torch.allclose(loss, ref, atol=1e-5), (loss.item(), ref.item())


def w_twist_diversity_uses_global_batch(rank, world_size):
    """TWIST's diversity term is the entropy of the GLOBAL mean distribution.

    Every rank holds different data. The per-sample terms (consistency,
    sharpness) stay local, but the diversity term must equal the entropy of the
    class distribution averaged over all ranks' samples. Its local gradient is
    ``world_size`` times the single-process one, because the functional
    collective sums the (identical) per-rank gradients; DDP's gradient
    averaging then recovers exactly the single-process update.
    """
    import torch.nn.functional as F

    from stable_pretraining.losses import TWISTLoss

    def _data(r):
        g = torch.Generator().manual_seed(100 + r)
        return torch.randn(8, 16, generator=g), torch.randn(8, 16, generator=g)

    def _entropy_of_mean(z):
        mean = F.softmax(z, dim=-1).mean(dim=0)
        return -(mean * mean.log()).sum()

    z_i, z_j = _data(rank)
    z_i.requires_grad_(True)
    terms = TWISTLoss().terms(z_i, z_j)

    all_i, all_j = zip(*[_data(r) for r in range(world_size)])
    all_i = [z_i if r == rank else z for r, z in enumerate(all_i)]
    ref = 0.5 * (
        _entropy_of_mean(torch.cat(all_i)) + _entropy_of_mean(torch.cat(all_j))
    )
    assert torch.allclose(terms["diversity"], ref, atol=1e-5), (terms["diversity"], ref)

    local_only = 0.5 * (_entropy_of_mean(z_i) + _entropy_of_mean(z_j))
    assert not torch.allclose(terms["diversity"], local_only, atol=1e-4)

    # The per-sample terms are local-batch quantities.
    p_i, p_j = F.softmax(z_i, dim=-1), F.softmax(z_j, dim=-1)
    kl = 0.5 * (
        (p_i * (p_i.log() - p_j.log())).sum(-1).mean()
        + (p_j * (p_j.log() - p_i.log())).sum(-1).mean()
    )
    assert torch.allclose(terms["consistency"], kl, atol=1e-5)
    assert torch.allclose(
        terms["loss"],
        terms["consistency"] + terms["sharpness"] - terms["diversity"],
        atol=1e-6,
    )

    (grad,) = torch.autograd.grad(terms["diversity"], z_i, retain_graph=True)
    (ref_grad,) = torch.autograd.grad(ref, z_i)
    assert torch.allclose(grad, world_size * ref_grad, atol=1e-6), (grad, ref_grad)


def w_ssley_matches_global_batch(rank, world_size):
    """Per-rank SSL-EY loss and gradients match the single-process global batch.

    Each rank holds a disjoint, equal-sized slice of a shared global batch.
    ``SSLEYLoss`` gathers both views' projections with autograd, so every rank
    computes the global-batch loss. The gather's backward sums the identical
    per-rank losses' gradients, giving ``world_size`` times the global gradient
    on each local slice; DDP's gradient averaging then recovers the
    single-process parameter gradients.
    """
    from stable_pretraining.losses import SSLEYLoss

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    n, d = 4, 6
    x_global = torch.randn(n * world_size, d, dtype=torch.float64)
    y_global = torch.randn(n * world_size, d, dtype=torch.float64)
    rows = slice(rank * n, (rank + 1) * n)
    x = x_global[rows].clone().requires_grad_(True)
    y = y_global[rows].clone().requires_grad_(True)

    loss = SSLEYLoss()(x, y)
    loss.backward()

    x_ref = x_global.clone().requires_grad_(True)
    y_ref = y_global.clone().requires_grad_(True)
    # Reference: same objective on the whole batch, with no process group use.
    xc, yc = x_ref - x_ref.mean(0), y_ref - y_ref.mean(0)
    m = x_ref.shape[0] - 1
    cov = (xc.T @ xc + yc.T @ yc) / m
    ref = -2 * torch.trace(2 * xc.T @ yc / m) + torch.trace(cov @ cov)
    ref.backward()

    torch.testing.assert_close(loss.detach(), ref.detach())
    torch.testing.assert_close(x.grad, world_size * x_ref.grad[rows])
    torch.testing.assert_close(y.grad, world_size * y_ref.grad[rows])


def w_vibcreg_matches_single_proc(rank, world_size):
    """Sharded VIbCReg loss and gradients == single-process on the global batch.

    Each rank holds one shard of a global batch. The variance and decorrelation
    terms are computed on the all-gathered batch, so they are identical on every
    rank, while the invariance term is local. Averaged over ranks (as DDP does),
    loss and gradients must therefore match one process seeing the whole batch.
    """
    from stable_pretraining.losses import VIbCRegLoss

    torch.manual_seed(0)  # identical global batch on every rank
    global_i = torch.randn(8 * world_size, 16)
    global_j = global_i + 0.5 * torch.randn(8 * world_size, 16)
    shard = slice(rank * 8, (rank + 1) * 8)
    loss_fn = VIbCRegLoss()

    z_i = global_i[shard].clone().requires_grad_()
    z_j = global_j[shard].clone().requires_grad_()
    loss = loss_fn(z_i, z_j)
    loss.backward()
    # all_gather's backward sums every rank's contribution into the local shard;
    # DDP then averages over ranks.
    grad_i = z_i.grad / world_size
    mean_loss = loss.detach().clone()
    dist.all_reduce(mean_loss)
    mean_loss /= world_size

    ref_i = global_i.clone().requires_grad_()
    ref_j = global_j.clone().requires_grad_()
    # Spelled out term by term: inside a process group, calling loss_fn would
    # gather the full batch again.
    ref_loss = (
        loss_fn.sim_coeff * torch.nn.functional.mse_loss(ref_i, ref_j)
        + loss_fn.std_coeff * (loss_fn._variance(ref_i) + loss_fn._variance(ref_j))
        + loss_fn.cov_coeff
        * (loss_fn._decorrelation(ref_i) + loss_fn._decorrelation(ref_j))
    )
    ref_loss.backward()

    assert torch.allclose(mean_loss, ref_loss.detach(), atol=1e-5), (
        mean_loss.item(),
        ref_loss.item(),
    )
    assert torch.allclose(grad_i, ref_i.grad[shard], atol=1e-6)


def w_contrastive_runs_under_ddp(rank, world_size):
    """NTXEnt (masked) and CLIP (unmasked) contrastive losses run under DDP.

    Regression: ``InfoNCELoss._compute`` builds no targets/mask itself — the
    callers size them to the LOCAL batch. If ``_compute`` all-gathered
    anchors/candidates, ``logits`` would grow by ``world_size`` and mismatch the
    local targets/mask, crashing ``masked_fill`` / ``cross_entropy``. These
    losses are intentionally local-batch objectives; each rank computes its own.
    """
    from stable_pretraining.losses import CLIPLoss, NTXEntLoss

    torch.manual_seed(rank)  # different data per rank, like real DDP
    z_i = torch.randn(4, 8)
    z_j = torch.randn(4, 8)
    ntx = NTXEntLoss(temperature=0.5)(z_i, z_j)
    clip = CLIPLoss(temperature=0.07)(z_i, z_j)
    assert ntx.ndim == 0 and torch.isfinite(ntx), ntx
    assert clip.ndim == 0 and torch.isfinite(clip), clip


def w_frossl_ddp_step(rank, world_size):
    """FroSSL trains on rank-local views with synchronized DDP parameters."""
    import stable_pretraining as spt

    torch.manual_seed(17)
    model = spt.FroSSL(
        encoder_name=nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        ),
        projector_dims=(3,),
        invariance_weight=1.4,
    )
    # Lightning logging requires a Trainer; this worker exercises PyTorch DDP.
    model.log = lambda *args, **kwargs: None
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.1)

    for step in range(2):
        generator = torch.Generator().manual_seed(31 + 10 * rank + step)
        images = torch.randn(4, 3, 4, 4, generator=generator)
        batch = {
            "views": [
                {"image": images + 0.1 * torch.randn(4, 3, 4, 4, generator=generator)},
                {"image": images + 0.1 * torch.randn(4, 3, 4, 4, generator=generator)},
            ]
        }
        optimizer.zero_grad()
        output = ddp(batch, "fit")
        assert output["embedding"].shape == (8, 4)
        assert output["loss"].ndim == 0 and torch.isfinite(output["loss"])
        output["loss"].backward()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        optimizer.step()

    for parameter, before in zip(model.parameters(), initial, strict=True):
        assert not torch.equal(parameter.detach(), before)
        gathered = [torch.empty_like(parameter) for _ in range(world_size)]
        dist.all_gather(gathered, parameter.detach())
        for other in gathered[1:]:
            torch.testing.assert_close(other, gathered[0])


def _ref_ntxent_global(z_i, z_j, temperature):
    """Single-process NT-Xent over a (global) batch — no gather, classic form."""
    import torch.nn.functional as F

    a = F.normalize(torch.cat([z_i, z_j], 0), dim=-1)
    logits = a @ a.T / temperature
    two_n = a.size(0)
    n = z_i.size(0)
    targets = torch.cat([torch.arange(n, two_n), torch.arange(n)])
    logits = logits.masked_fill(torch.eye(two_n, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(logits, targets)


def w_ntxent_crossgpu_matches_global(rank, world_size):
    """Mean of per-rank DDP NT-Xent == single-process NT-Xent on the global batch.

    Each rank holds a disjoint, equal-sized slice of a shared global batch and
    contrasts its local anchors against the candidates gathered from all ranks.
    Because the slices are equal-sized, the mean of the per-rank cross-entropies
    equals the single-process cross-entropy over the whole batch — proving the
    gathered negatives + rank-offset targets/mask are wired correctly.
    """
    from stable_pretraining.losses import NTXEntLoss
    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    n, d = 4, 16
    z_i_global = torch.randn(n * world_size, d)
    z_j_global = torch.randn(n * world_size, d)
    z_i = z_i_global[rank * n : (rank + 1) * n]
    z_j = z_j_global[rank * n : (rank + 1) * n]

    local = NTXEntLoss(temperature=0.5)(z_i, z_j)
    avg = all_reduce(local.detach().clone()) / world_size  # SUM / W == mean

    ref = _ref_ntxent_global(z_i_global, z_j_global, 0.5)
    assert torch.allclose(avg, ref, atol=1e-5), (avg, ref)


def w_rince_matches_global(rank, world_size):
    """Compare the distributed objective and backward to the global equation."""
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.losses import RINCELoss

    generator = torch.Generator().manual_seed(42)
    n, d = 3, 5
    temperature, q, lam = 0.4, 0.3, 0.7
    first, second = torch.randn(
        2, world_size * n, d, generator=generator, dtype=torch.float32
    )
    samples = slice(rank * n, (rank + 1) * n)
    i, j = (x[samples].clone().requires_grad_() for x in (first, second))
    encoder = nn.Linear(d, d, bias=False, dtype=torch.float32)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(d))
    ddp = DistributedDataParallel(encoder)
    z_i, z_j = ddp(torch.cat((i, j))).chunk(2)
    actual = RINCELoss(temperature, q, lam)(z_i, z_j)
    actual.backward()

    first, second = (x.requires_grad_() for x in (first, second))
    weight = torch.eye(d, dtype=torch.float32, requires_grad=True)
    embeddings = F.normalize(F.linear(torch.cat((first, second)), weight), dim=1)
    logits = embeddings @ embeddings.T / temperature
    rows = torch.arange(len(logits))
    pos = logits[rows, (rows + len(first)) % len(logits)]
    logits = logits.masked_fill(torch.eye(len(logits), dtype=torch.bool), -torch.inf)
    reference = ((lam * logits.exp().sum(dim=1)).pow(q) - (q * pos).exp()) / q
    reference.mean().backward()

    local_rows = torch.cat((rows[samples], rows[samples] + len(first)))
    torch.testing.assert_close(actual.detach(), reference[local_rows].mean())
    global_loss = actual.detach().clone()
    dist.all_reduce(global_loss)
    torch.testing.assert_close(global_loss / world_size, reference.mean())
    torch.testing.assert_close(encoder.weight.grad, weight.grad)
    for actual_grad, expected in ((i.grad, first.grad), (j.grad, second.grad)):
        assert torch.isfinite(actual_grad).all() and torch.count_nonzero(actual_grad)
        # DDP averages parameter gradients, while the gathered input gradients
        # accumulate the backward contributions from every rank's local mean.
        torch.testing.assert_close(actual_grad / world_size, expected[samples])


def w_flatnce_gradients_match_global(rank, world_size):
    """DDP parameter gradients equal an independent global negative-only objective."""
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.losses import FlatNCELoss

    for local_batch in (1, 3):
        torch.manual_seed(19)
        total = local_batch * world_size
        x1 = torch.randn(total, 5, dtype=torch.float64)
        x2 = torch.randn(total, 5, dtype=torch.float64)
        model = nn.Linear(5, 4, bias=False, dtype=torch.float64)
        reference = nn.Linear(5, 4, bias=False, dtype=torch.float64)
        reference.load_state_dict(model.state_dict())
        ddp = DistributedDataParallel(model)
        start = rank * local_batch
        end = start + local_batch
        z1, z2 = ddp(torch.cat([x1[start:end], x2[start:end]])).chunk(2)
        loss = FlatNCELoss(temperature=0.2)(z1, z2)
        loss.backward()

        features = F.normalize(reference(torch.cat([x1, x2])), dim=-1)
        contrasts = []
        for i, anchor in enumerate(features):
            positive = (i + total) % (2 * total)
            negatives = [j for j in range(2 * total) if j not in (i, positive)]
            scores = features[negatives] @ anchor / 0.2
            contrasts.append(scores.logsumexp(0) - features[positive] @ anchor / 0.2)
        torch.stack(contrasts).mean().backward()
        assert loss.item() == 1.0
        assert model.weight.grad.norm() > 0
        torch.testing.assert_close(
            model.weight.grad, reference.weight.grad, rtol=1e-10, atol=1e-10
        )


def _ref_clip_global(feats_i, feats_j, temperature):
    """Single-process symmetric CLIP loss over a (global) batch — no gather."""
    import torch.nn.functional as F

    fi = F.normalize(feats_i, dim=-1)
    fj = F.normalize(feats_j, dim=-1)
    targets = torch.arange(fi.size(0))
    loss_i = F.cross_entropy(fi @ fj.T / temperature, targets)
    loss_j = F.cross_entropy(fj @ fi.T / temperature, targets)
    return 0.5 * (loss_i + loss_j)


def w_clip_crossgpu_matches_global(rank, world_size):
    """Mean of per-rank DDP CLIP loss == single-process CLIP on the global batch."""
    from stable_pretraining.losses import CLIPLoss
    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    b, d = 4, 16
    feats_i_global = torch.randn(b * world_size, d)
    feats_j_global = torch.randn(b * world_size, d)
    feats_i = feats_i_global[rank * b : (rank + 1) * b]
    feats_j = feats_j_global[rank * b : (rank + 1) * b]

    local = CLIPLoss(temperature=0.07)(feats_i, feats_j)
    avg = all_reduce(local.detach().clone()) / world_size

    ref = _ref_clip_global(feats_i_global, feats_j_global, 0.07)
    assert torch.allclose(avg, ref, atol=1e-5), (avg, ref)


def _ref_siglip_global(img, txt, logit_scale, logit_bias):
    """Single-process SigLIP loss over a (global) batch — no gather."""
    import torch.nn.functional as F

    img = F.normalize(img, dim=-1)
    txt = F.normalize(txt, dim=-1)
    logits = logit_scale.exp() * img @ txt.T + logit_bias
    labels = 2 * torch.eye(img.size(0)) - 1
    return -F.logsigmoid(labels * logits).sum() / img.size(0)


def w_siglip_crossgpu_matches_global(rank, world_size):
    """Mean of per-rank DDP SigLIP loss == single-process SigLIP on the global batch."""
    from stable_pretraining.losses import SigLIPLoss
    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    b, d = 4, 16
    img_global = torch.randn(b * world_size, d)
    txt_global = torch.randn(b * world_size, d)
    img = img_global[rank * b : (rank + 1) * b]
    txt = txt_global[rank * b : (rank + 1) * b]

    loss_fn = SigLIPLoss(init_logit_scale=1.0, init_logit_bias=-2.0)
    local = loss_fn(img, txt)
    avg = all_reduce(local.detach().clone()) / world_size

    ref = _ref_siglip_global(
        img_global,
        txt_global,
        loss_fn.logit_scale.detach(),
        loss_fn.logit_bias.detach(),
    )
    assert torch.allclose(avg, ref, atol=1e-5), (avg, ref)


class _SigLIPTinyText(nn.Module):
    def __init__(self, vocab: int = 50, dim: int = 16):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab, dim)

    def forward(self, input_ids, attention_mask=None):
        return self.emb(input_ids)


def w_siglip_ddp_grads_match_single_process(rank, world_size):
    """DDP-wrapped SigLIP gradients == single-process gradients on the global batch.

    Every rank builds the same model (same seed) and a reference copy. The DDP
    copy trains on this rank's slice of the global batch; the reference runs
    the whole global batch in one process. After backward, DDP's averaged
    gradients must equal the reference gradients for every parameter —
    including the logit scale/bias — which checks the gathered negatives, the
    rank-offset positives, and the gradient flow back through ``all_gather``.
    """
    import copy

    from torch.nn.parallel import DistributedDataParallel as DDP

    from stable_pretraining.methods import SigLIP

    torch.manual_seed(0)  # identical init and GLOBAL batch on every rank
    b, img_size = 4, 8
    model = SigLIP(
        vision_encoder=nn.Sequential(nn.Flatten(), nn.Linear(3 * img_size**2, 16)),
        text_encoder=_SigLIPTinyText(),
        init_logit_scale=1.0,
        init_logit_bias=-2.0,
    )
    reference = copy.deepcopy(model)
    images = torch.randn(b * world_size, 3, img_size, img_size)
    input_ids = torch.randint(0, 50, (b * world_size, 6))

    ddp = DDP(model)
    sl = slice(rank * b, (rank + 1) * b)
    ddp(images=images[sl], input_ids=input_ids[sl]).loss.backward()

    # Single process: distributed is initialized, so disable the gather for
    # the reference and run it on the full global batch.
    reference.siglip_loss.gather_distributed = False
    reference(images=images, input_ids=input_ids).loss.backward()

    for (name, p), (_, p_ref) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        assert p.grad is not None, name
        assert torch.allclose(p.grad, p_ref.grad, atol=1e-5, rtol=1e-4), (
            name,
            (p.grad - p_ref.grad).abs().max(),
        )


def _ref_spectral_global(z_i, z_j, mu):
    """Single-process spectral contrastive loss over a (global) batch — no gather."""
    import torch.nn.functional as F

    if mu is not None:
        radius = mu**0.5

        def ball(z):
            inside = z.norm(dim=-1, keepdim=True) < radius
            return torch.where(inside, z, F.normalize(z, dim=-1) * radius)

        z_i, z_j = ball(z_i), ball(z_j)
    n = z_i.size(0)
    positive = (z_i * z_j).sum(-1).mean()
    squared = (z_i @ z_j.T).pow(2)
    negative = (squared.sum() - squared.diagonal().sum()) / (n * (n - 1))
    loss = -2 * positive + negative
    return loss if mu is None else loss / mu


class _TwoViewLinear(nn.Module):
    """One shared linear encoder applied to both views in a single forward."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 6)

    def forward(self, x_i, x_j):
        return self.fc(x_i), self.fc(x_j)


def w_spectral_loss_grads_match_single_process(rank, world_size):
    """DDP gradients of the spectral loss == single-process gradients, global batch.

    Each rank feeds a disjoint slice of a shared global batch through a
    ``DistributedDataParallel`` encoder and contrasts its local anchors against
    the ``z'`` gathered from every rank. DDP averages the per-rank gradients,
    which must equal the gradient of the single-process loss over the whole
    batch: that exercises the real gather, its backward, and the rank offset
    that masks each sample's own positive. ``mu=2`` puts some embeddings inside
    the ball and some outside, so both branches of the projection are covered.
    """
    import copy

    from torch.nn.parallel import DistributedDataParallel as DDP

    from stable_pretraining.methods.spectral_cl import SpectralContrastiveLoss
    from stable_pretraining.utils import all_reduce

    n = 4
    for mu in (None, 2.0):
        torch.manual_seed(0)  # identical GLOBAL batch and init on every rank
        scale = torch.linspace(0.2, 3.0, n * world_size).unsqueeze(1)
        x_i = scale * torch.randn(n * world_size, 10)
        x_j = scale.flip(0) * torch.randn(n * world_size, 10)
        model = _TwoViewLinear()
        reference = copy.deepcopy(model)

        ref_i, ref_j = reference(x_i, x_j)
        if mu is not None:
            norms = torch.cat([ref_i, ref_j]).detach().norm(dim=-1)
            assert (norms < mu**0.5).any() and (norms >= mu**0.5).any(), norms
        ref_loss = _ref_spectral_global(ref_i, ref_j, mu)
        ref_loss.backward()

        shard = slice(rank * n, (rank + 1) * n)
        # The gradient-averaging hooks live on the wrapper, which must stay
        # referenced until after backward.
        ddp = DDP(model)
        z_i, z_j = ddp(x_i[shard], x_j[shard])
        loss = SpectralContrastiveLoss(mu=mu)(z_i, z_j)
        loss.backward()

        avg = all_reduce(loss.detach().clone()) / world_size
        assert torch.allclose(avg, ref_loss.detach(), atol=1e-5), (mu, avg, ref_loss)
        for (name, p), q in zip(model.named_parameters(), reference.parameters()):
            assert p.grad is not None, (mu, name)
            assert torch.allclose(p.grad, q.grad, atol=1e-5, rtol=1e-4), (
                mu,
                name,
                p.grad,
                q.grad,
            )


def _ref_rdmreg_global(regularizer, z1, z2, step):
    """Compute full-batch RDMReg without invoking distributed collectives."""
    generator = torch.Generator(device=z1.device).manual_seed(step)
    directions = regularizer._sample_directions(z1, generator)
    targets1 = regularizer._sample_targets(z1, generator)
    targets2 = regularizer._sample_targets(z2, generator)
    distances = [
        ((z @ directions).sort(dim=0).values - (target @ directions).sort(dim=0).values)
        .square()
        .mean()
        for z, target in ((z1, targets1), (z2, targets2))
    ]
    return (distances[0] + distances[1]) / 2


def w_rdmreg_matches_global(rank: int, world_size: int, p: float) -> None:
    """Check distributed RDMReg loss, gradients, and synchronized sampling.

    Args:
        rank: Current process rank.
        world_size: Number of processes in the initialized group.
        p: Shape parameter of the target distribution.
    """
    from stable_pretraining.losses import RDMReg

    torch.set_num_threads(1)
    torch.manual_seed(100 + rank)
    device = (
        torch.device("cuda", rank)
        if dist.get_backend() == "nccl"
        else torch.device("cpu")
    )
    generator = torch.Generator(device=device).manual_seed(42)
    batch_size, dim = 4, 5
    global_views = tuple(
        torch.rand(
            batch_size * world_size,
            dim,
            generator=generator,
            device=device,
            dtype=torch.float64,
        ).requires_grad_()
        for _ in range(2)
    )
    start, stop = rank * batch_size, (rank + 1) * batch_size
    local_views = tuple(
        view[start:stop].detach().clone().requires_grad_() for view in global_views
    )
    regularizer = RDMReg(num_slices=16, p=p).to(device)
    # Different counters must converge to rank 0's counter before sampling.
    regularizer.global_step.fill_(7 + rank)
    rng_state = torch.random.get_rng_state().clone()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    for step in (7, 8):
        expected = _ref_rdmreg_global(regularizer, *global_views, step)
        expected_grads = torch.autograd.grad(expected, global_views)
        actual = regularizer(*local_views)
        grads = torch.autograd.grad(actual, local_views)

        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)
        assert regularizer.global_step.item() == step + 1
        assert torch.equal(torch.random.get_rng_state(), rng_state)
        if cuda_rng_state is not None:
            assert torch.equal(torch.cuda.get_rng_state(device), cuda_rng_state)
        for grad, expected_grad in zip(grads, expected_grads):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
            # Each rank consumes the global loss, so gather backward sums
            # world_size copies of its gradient before DDP would average them.
            torch.testing.assert_close(
                grad,
                world_size * expected_grad[start:stop],
                rtol=1e-9,
                atol=1e-12,
            )


def w_cplearn_gather_matches_global(rank, world_size):
    """CPLearn with ``gather_distributed=True`` == single process on the global batch.

    Each rank holds an equal-sized slice of a shared global batch. The prior
    term uses the batch mean gathered from all ranks, so the mean of the
    per-rank losses equals the single-process loss. For the gradients, every
    rank's loss depends on every slice through the gather, and the gather's
    backward sums those contributions: each local slice receives
    ``world_size`` times its share of the global gradient, which DDP's
    gradient averaging divides back out. Without the gather the losses differ.
    """
    from stable_pretraining.losses import CPLearnLoss
    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    n, c = 4, 32
    l1_global = torch.randn(n * world_size, c) * 3
    l2_global = torch.randn(n * world_size, c) * 3
    rows = slice(rank * n, (rank + 1) * n)

    for prior in ("reverse_kl", "ce"):
        ref_l1 = l1_global.clone().requires_grad_()
        ref_l2 = l2_global.clone().requires_grad_()
        ref = CPLearnLoss(beta=0.5, prior=prior)(ref_l1, ref_l2)
        ref.backward()

        l1 = l1_global[rows].clone().requires_grad_()
        l2 = l2_global[rows].clone().requires_grad_()
        local = CPLearnLoss(beta=0.5, prior=prior, gather_distributed=True)(l1, l2)
        local.backward()
        avg = all_reduce(local.detach().clone()) / world_size
        assert torch.allclose(avg, ref.detach(), atol=1e-5), (prior, avg, ref)
        for grad, ref_grad in ((l1.grad, ref_l1.grad), (l2.grad, ref_l2.grad)):
            expected = world_size * ref_grad[rows]
            assert torch.allclose(grad, expected, atol=1e-5), (prior, grad, expected)

        no_gather = CPLearnLoss(beta=0.5, prior=prior)(l1.detach(), l2.detach())
        avg_no_gather = all_reduce(no_gather.clone()) / world_size
        assert not torch.allclose(avg_no_gather, ref.detach(), atol=1e-3), prior


def w_lewm_ddp_training(rank, world_size):
    """Verify LeWM trains and synchronizes weights under CPU DDP."""
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.tests.methods.lewm.test_lewm_training import make_method

    torch.set_num_threads(1)
    torch.manual_seed(42)

    method = make_method()
    method.log_dict = lambda *args, **kwargs: None

    ddp = DistributedDataParallel(method, find_unused_parameters=True)
    optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-3)

    before = next(ddp.parameters()).detach().clone()

    generator = torch.Generator().manual_seed(100 + rank)
    batch = {
        "pixels": torch.randn(2, 4, 3, 32, 32, generator=generator),
        "action": torch.randn(2, 4, 3, generator=generator),
    }

    optimizer.zero_grad()
    output = ddp(batch, "train")
    loss = output["loss"]

    assert torch.isfinite(loss), "LeWM loss is not finite"

    loss.backward()
    grad = next(ddp.parameters()).grad
    assert grad is not None

    gathered_grads = [torch.empty_like(grad) for _ in range(world_size)]
    dist.all_gather(gathered_grads, grad)

    max_grad_diff = (gathered_grads[0] - gathered_grads[1]).abs().max().item()

    print(f"Rank {rank}: gradient difference = {max_grad_diff}", flush=True)
    optimizer.step()

    after = next(ddp.parameters()).detach().clone()
    assert not torch.allclose(before, after), "Weights did not update"

    gathered = [torch.empty_like(after) for _ in range(world_size)]
    dist.all_gather(gathered, after)

    for weights in gathered[1:]:
        max_diff = (gathered[0] - weights).abs().max().item()
        print(f"Rank {rank}: maximum weight difference = {max_diff}", flush=True)

        assert torch.allclose(gathered[0], weights, atol=1e-6), (
            f"DDP weights diverged: max_diff={max_diff}"
        )


def w_sce_two_process_training(rank, world_size):
    """Run SCE forward, backward, and optimizer steps under real CPU DDP."""
    from stable_pretraining.methods.sce import SCE

    torch.manual_seed(42)

    backbone = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 64),
    )

    model = SCE(
        encoder_name=backbone,
        projector_dims=(64, 32),
        queue_length=16,
    )

    ddp_model = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

    expected_batches = []

    for step in range(2):
        # Each rank receives different training images.
        torch.manual_seed(1000 + rank * 100 + step)

        batch = {
            "view1": torch.randn(2, 3, 32, 32),
            "view2": torch.randn(2, 3, 32, 32),
        }

        optimizer.zero_grad()
        output = ddp_model(batch, stage="fit")

        # Gather the expected teacher keys from both ranks.
        gathered = [torch.empty_like(output["keys"]) for _ in range(world_size)]

        torch.distributed.all_gather(gathered, output["keys"].detach())
        expected_batches.append(torch.cat(gathered, dim=0))

        # Check that the queue contains all keys from both ranks.
        expected_queue = torch.cat(expected_batches, dim=0)

        torch.testing.assert_close(
            model.queue.get(),
            expected_queue,
            rtol=1e-5,
            atol=1e-6,
        )

        assert torch.isfinite(output["loss"])
        assert output["queries"].shape == (2, 32)
        assert model.queue.get().shape == (
            2 * world_size * (step + 1),
            32,
        )

        output["loss"].backward()

        # Gradients should update the student, not the EMA teacher.
        assert all(p.grad is None for p in model.backbone.teacher.parameters())
        assert all(p.grad is None for p in model.projector.teacher.parameters())

        optimizer.step()


def w_sce_ddp_matches_single_process(rank, world_size):
    """Two-process DDP SCE == single-process SCE on the global batch.

    SCE gathers the teacher keys from every rank into its queue. After each
    step, the mean per-rank loss, the DDP-averaged gradients and the queue must
    match one process training on the concatenated global batch.
    """
    import copy
    from unittest import mock

    import stable_pretraining.methods.sce.forward as sce_forward
    from stable_pretraining.methods.sce import SCE

    torch.manual_seed(0)  # identical initial weights on every rank
    backbone = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 64),
    )
    model = SCE(encoder_name=backbone, projector_dims=(64, 32), queue_length=64)
    reference = copy.deepcopy(model)
    ddp_model = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.1)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)

    b = 3
    # Identical global batches on every rank; each rank trains on its slice.
    generator = torch.Generator().manual_seed(1)
    for step in range(3):
        global_batch = {
            "view1": torch.randn(b * world_size, 3, 16, 16, generator=generator),
            "view2": torch.randn(b * world_size, 3, 16, 16, generator=generator),
        }
        local_batch = {k: v[rank * b : (rank + 1) * b] for k, v in global_batch.items()}

        optimizer.zero_grad()
        out = ddp_model(local_batch, stage="fit")
        out["loss"].backward()  # DDP averages the gradients over ranks
        mean_loss = out["loss"].detach().clone()
        dist.all_reduce(mean_loss)
        mean_loss /= world_size

        # Reference: one process on the global batch, with no communication.
        ref_optimizer.zero_grad()
        with mock.patch.object(sce_forward, "all_gather", lambda t, *a, **k: [t]):
            ref = reference(global_batch, stage="fit")
        ref["loss"].backward()

        torch.testing.assert_close(
            mean_loss, ref["loss"].detach(), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(model.queue.get(), reference.queue.get())
        ref_params = dict(reference.named_parameters())
        compared = 0
        for name, p in model.named_parameters():
            ref_grad = ref_params[name].grad
            if p.grad is None:
                assert ref_grad is None, name
                continue
            torch.testing.assert_close(
                p.grad, ref_grad, rtol=1e-5, atol=1e-6, msg=f"step {step}: {name}"
            )
            compared += 1
        assert compared > 0

        optimizer.step()
        ref_optimizer.step()


def w_cmc_forward_runs_under_ddp(rank, world_size):
    """CMC's full forward (backbones + memory-bank loss) runs under 2-rank DDP.

    Mirrors ``w_contrastive_runs_under_ddp`` but exercises the whole
    :class:`~stable_pretraining.methods.CMC` path (not just the loss), with a
    non-empty memory bank, on different per-rank data.
    """
    import stable_pretraining.methods as M

    torch.manual_seed(rank)  # different data per rank, like real DDP
    model = M.CMC(
        encoder_name="resnet18",
        low_resolution=True,
        projector_dims=(32,),
        queue_length=16,
    )
    model.train()
    b = 2
    batch = {
        "views": [
            {"image": torch.randn(b, 1, 32, 32)},
            {"image": torch.randn(b, 2, 32, 32)},
        ]
    }
    out = model(batch, stage="fit")
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"]), out["loss"]
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads), "no gradient flowed"


def w_cmc_bank_matches_reference(rank, world_size):
    """CMC's bank-augmented bidirectional loss matches an independent reference.

    Uses a **different** memory bank per rank (seeded by ``rank``) so that a
    bug which accidentally gathered/synchronized the bank across ranks (it
    must stay local — see ``forward.cmc``'s docstring) would make ``actual``
    diverge from this reference, which only ever uses *this* rank's own bank.
    The in-batch candidates, by contrast, are the real gathered GLOBAL batch
    (computed independently here via plain indexing, not via ``all_gather``),
    so the test also exercises the real cross-GPU gather inside
    ``_cmc_bidirectional_loss``.
    """
    import torch.nn.functional as F

    from stable_pretraining.methods.cmc.forward import _cmc_bidirectional_loss
    from stable_pretraining.losses import CLIPLoss

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    b, d, k, temperature = 4, 8, 5, 0.07
    l_global = torch.randn(b * world_size, d)
    ab_global = torch.randn(b * world_size, d)
    l_local = l_global[rank * b : (rank + 1) * b]
    ab_local = ab_global[rank * b : (rank + 1) * b]

    torch.manual_seed(100 + rank)  # DIFFERENT bank per rank
    bank_l = torch.randn(k, d)
    bank_ab = torch.randn(k, d)

    actual = _cmc_bidirectional_loss(
        CLIPLoss(temperature=temperature), l_local, ab_local, bank_l, bank_ab
    )

    l_n = F.normalize(l_local, dim=-1)
    ab_n = F.normalize(ab_local, dim=-1)
    cand_ab = torch.cat(
        [F.normalize(ab_global, dim=-1), F.normalize(bank_ab, dim=-1)], dim=0
    )
    cand_l = torch.cat(
        [F.normalize(l_global, dim=-1), F.normalize(bank_l, dim=-1)], dim=0
    )
    targets = rank * b + torch.arange(b)
    loss_l = F.cross_entropy(l_n @ cand_ab.T / temperature, targets)
    loss_ab = F.cross_entropy(ab_n @ cand_l.T / temperature, targets)
    expected = 0.5 * (loss_l + loss_ab)

    assert torch.allclose(actual, expected, atol=1e-5), (actual.item(), expected.item())


# ---------------------------------------------------------------------------
# Local DIM workers (negatives come from the per-rank batch only)
# ---------------------------------------------------------------------------

_DIM_PER_RANK_BATCH = 4


def _tiny_local_dim(prior_weight: float = 0.0):
    from collections import OrderedDict
    from unittest.mock import Mock

    from stable_pretraining.methods import LocalDIM

    encoder = nn.Sequential(
        OrderedDict(
            layer0=nn.Sequential(
                nn.Conv2d(3, 8, 4, 2, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU()
            ),
            layer1=nn.Sequential(
                nn.Conv2d(8, 16, 4, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()
            ),
            flatten=nn.Flatten(),
            layer2=nn.Linear(16 * 4 * 4, 6),
        )
    )
    model = LocalDIM(
        encoder,
        local_layer="layer1",
        local_channels=16,
        global_dim=6,
        critic_dim=32,
        prior_weight=prior_weight,
        prior_hidden_dims=(16, 8),
    ).train()
    model.log = Mock()
    return model


def _dim_loss_and_grads(model, images):
    model.zero_grad(set_to_none=True)
    loss = model({"image": images}, stage="fit")["loss"]
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    return loss.detach(), grads


def w_dim_ddp_uses_local_negatives(rank, world_size):
    """Under DDP each rank's loss only uses its own images as negatives.

    Every rank builds the same model and the same global batch, and holds a
    disjoint ``_DIM_PER_RANK_BATCH`` slice of it. The DDP loss on a rank must
    equal the single-process loss on that rank's slice alone (no cross-device
    negatives), and the all-reduced DDP gradients must equal the mean of the
    single-process gradients of the slices. As a contrast, the mean per-rank
    loss differs from the single-process loss on the whole global batch.
    """
    import copy

    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical model and GLOBAL batch on every rank
    model = _tiny_local_dim()
    images = torch.randn(_DIM_PER_RANK_BATCH * world_size, 3, 16, 16)
    shards = images.split(_DIM_PER_RANK_BATCH)

    reference = copy.deepcopy(model)
    shard_results = [_dim_loss_and_grads(reference, shard) for shard in shards]
    global_loss, _ = _dim_loss_and_grads(copy.deepcopy(model), images)

    ddp = DistributedDataParallel(model)
    loss = ddp({"image": shards[rank]}, stage="fit")["loss"]
    loss.backward()

    expected_loss, _ = shard_results[rank]
    assert torch.allclose(loss.detach(), expected_loss, atol=1e-5), (
        loss,
        expected_loss,
    )
    for name, param in model.named_parameters():
        expected = torch.stack([grads[name] for _, grads in shard_results]).mean(0)
        assert torch.allclose(param.grad, expected, atol=1e-5), name

    mean_loss = all_reduce(loss.detach().clone()) / world_size
    assert not torch.allclose(mean_loss, global_loss, atol=1e-4), (
        mean_loss,
        global_loss,
    )


def w_dim_ddp_trains_with_prior(rank, world_size):
    """With the prior term, DDP steps keep gradients finite and replicas identical."""
    from torch.nn.parallel import DistributedDataParallel

    torch.manual_seed(0)
    model = _tiny_local_dim(prior_weight=0.1)
    torch.manual_seed(1 + rank)  # different data and prior samples per rank
    ddp = DistributedDataParallel(model)
    optimizer = torch.optim.Adam(ddp.parameters(), lr=1e-3)

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        images = torch.randn(_DIM_PER_RANK_BATCH, 3, 16, 16)
        loss = ddp({"image": images}, stage="fit")["loss"]
        loss.backward()
        assert torch.isfinite(loss)
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
        optimizer.step()

    for name, param in model.named_parameters():
        gathered = [torch.empty_like(param) for _ in range(world_size)]
        dist.all_gather(gathered, param.detach())
        assert all(torch.equal(gathered[0], other) for other in gathered[1:]), name


# ---------------------------------------------------------------------------
# MSF
# ---------------------------------------------------------------------------


def _tiny_msf(seed: int = 0):
    """Small MSF with identical initialisation on every rank."""
    from stable_pretraining.methods import MSF

    torch.manual_seed(seed)
    encoder = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2),
        nn.BatchNorm2d(8),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return MSF(
        encoder_name=encoder,
        projector_dims=(16, 8),
        predictor_hidden_dim=16,
        queue_length=32,
        topk=2,
    )


def w_msf_ddp_step_keeps_ranks_in_sync(rank, world_size):
    """A DDP-wrapped MSF step leaves identical parameters on every rank."""
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_gather

    model = _tiny_msf(seed=0).train()
    ddp = DistributedDataParallel(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    g = torch.Generator().manual_seed(rank + 1)
    v1, v2 = (torch.randn(4, 3, 32, 32, generator=g) for _ in range(2))
    out = ddp(v1, v2)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss), out.loss
    out.loss.backward()
    missing = [
        n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing, missing
    opt.step()

    flat = torch.cat([p.detach().flatten() for p in model.parameters()])
    for other in all_gather(flat.clone()):
        assert torch.allclose(other, flat, atol=1e-6)

    # The bank holds the targets of every rank and is the same on every rank
    bank = model.queue.get()
    assert bank.shape[0] == 4 * world_size, bank.shape
    for other in all_gather(bank.clone()):
        assert torch.equal(other, bank)


def _check_queue_gets_keys_of_every_rank(package, projections):
    """After a DDP step, the queue starts with the keys of rank 0, then rank 1, ..."""
    from importlib import import_module

    from torch.nn.functional import normalize
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_gather

    model = import_module(f"stable_pretraining.tests.methods.{package}.smoke").build()
    model.train()
    ddp = DistributedDataParallel(model)
    for step in range(2):
        g = torch.Generator().manual_seed(10 * step + dist.get_rank())
        images = [torch.randn(4, 3, 16, 16, generator=g) for _ in range(2)]
        with torch.no_grad():
            before = model.queue.get().clone()
        pointer = int(model.queue.pointer)
        keys = []
        handle = projections(model).register_forward_hook(
            lambda module, args, out: keys.append(normalize(out.detach(), dim=-1))
        )
        ddp(*images).loss.backward()
        handle.remove()
        expected = torch.cat(all_gather(keys[0]))
        assert not torch.allclose(expected[:4], expected[4:8])
        rows = (pointer + torch.arange(len(expected))) % len(before)
        before[rows] = expected
        for other in all_gather(before):
            torch.testing.assert_close(model.queue.get(), other)


def w_mocov2_queue_gets_keys_of_every_rank(rank, world_size):
    """MoCo v2 enqueues the momentum-encoder keys of all ranks."""
    _check_queue_gets_keys_of_every_rank("mocov2", lambda m: m.projector.teacher)


def w_pirl_queue_gets_keys_of_every_rank(rank, world_size):
    """PIRL enqueues the image projections of all ranks."""
    _check_queue_gets_keys_of_every_rank("pirl", lambda m: m.proj_image)


def w_jem_global_regularizer_matches_global(rank, world_size):
    """JEM's global regularizer under DDP equals the one of the whole batch.

    The ranks sum their probabilities for the batch-mean distribution, so the
    mean of the per-rank losses is the single-process loss, and a rank's
    gradients, once DDP averages them over the ranks, are those of its rows.
    """
    from stable_pretraining.losses import JEMLoss
    from stable_pretraining.utils import all_reduce

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    b = 4
    logits_global = torch.randn(b * world_size, 5, 7, requires_grad=True)
    ref = JEMLoss().global_regularizer(JEMLoss().log_probabilities(logits_global))
    (ref_grad,) = torch.autograd.grad(ref, logits_global)

    rows = slice(rank * b, (rank + 1) * b)
    logits = logits_global.detach()[rows].requires_grad_()
    local = JEMLoss().global_regularizer(JEMLoss().log_probabilities(logits))
    local.backward()
    avg = all_reduce(local.detach().clone()) / world_size

    assert torch.allclose(avg, ref, atol=1e-5), (avg, ref)
    assert torch.allclose(logits.grad / world_size, ref_grad[rows], atol=1e-6)


# ---------------------------------------------------------------------------
# EquiMod
# ---------------------------------------------------------------------------


def _tiny_equimod(seed: int = 0):
    """Small EquiMod with identical initialisation on every rank."""
    from stable_pretraining.methods import EquiMod

    torch.manual_seed(seed)
    encoder = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2),
        nn.BatchNorm2d(8),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return EquiMod(
        encoder_name=encoder,
        projector_dims=(16, 8),
        equi_projector_dims=(16, 8),
        param_projector_dims=(8,),
    )


def _equimod_batch(seed: int, n: int) -> dict:
    """Collated three-view batch ``[un-augmented, augmented, augmented]``.

    The augmented views carry the parameter records the transforms write.
    """
    g = torch.Generator().manual_seed(seed)

    def view(augmented: bool) -> dict:
        out = {"image": torch.randn(n, 3, 32, 32, generator=g)}
        if augmented:
            order = torch.stack([torch.randperm(4, generator=g) for _ in range(n)])
            factors = 0.6 + 0.8 * torch.rand(n, 4, generator=g)
            out["RandomResizedCrop"] = torch.randint(0, 32, (n, 4), generator=g).float()
            out["RandomHorizontalFlip"] = torch.rand(n, generator=g) < 0.5
            out["ColorJitter"] = torch.cat([factors, order.float()], dim=1)
            out["RandomGrayscale"] = torch.rand(n, generator=g) < 0.2
        return out

    return {"views": [view(False), view(True), view(True)]}


def _equimod_rows(batch: dict, rows: slice) -> dict:
    """The same batch restricted to ``rows``: one rank's share of it."""
    return {"views": [{k: v[rows] for k, v in view.items()} for view in batch["views"]]}


def w_equimod_ddp_step_keeps_ranks_in_sync(rank, world_size):
    """A DDP-wrapped EquiMod step leaves identical parameters on every rank.

    Each rank sees different data; after backward + optimizer step the
    gradient all-reduce must have kept the replicas in lockstep, and every
    trainable parameter (backbone and all three equivariance heads) must have
    received a gradient so DDP's reducer never waits on an unused one.
    """
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_gather

    model = _tiny_equimod(seed=0).train()
    model.log = lambda *args, **kwargs: None  # no Trainer to log to
    ddp = DistributedDataParallel(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = ddp(_equimod_batch(seed=rank + 1, n=4), "fit")["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss), loss
    loss.backward()
    missing = [
        n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing, missing
    opt.step()

    flat = torch.cat([p.detach().flatten() for p in model.parameters()])
    gathered = all_gather(flat.clone())
    for other in gathered:
        assert torch.allclose(other, flat, atol=1e-6)


def w_equimod_losses_crossgpu_match_global(rank, world_size):
    """Mean of per-rank EquiMod losses == single-process losses on the global batch.

    Both NT-Xent terms of ``forward.equimod`` (the two views against each
    other, and each view's embedding against its prediction) use negatives
    gathered from all ranks. With identical weights on every rank and batch
    norm frozen on its running statistics (so the outputs of a slice equal the
    slice of the outputs), the mean of the per-rank losses must recover the
    single-process losses over the whole batch, for the invariance and the
    equivariance term alike.
    """
    from stable_pretraining.utils import all_reduce

    model = _tiny_equimod(seed=0).train()  # training forward: losses are computed
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    logged = {}
    model.log = lambda name, value, **kwargs: logged.update({name: value})

    n = 4
    batch = _equimod_batch(seed=0, n=n * world_size)
    with torch.no_grad():
        model(_equimod_rows(batch, slice(rank * n, (rank + 1) * n)), "fit")
        avg_inv = all_reduce(logged["fit/inv"].clone()) / world_size
        avg_equi = all_reduce(logged["fit/equi"].clone()) / world_size

        original, view1, view2 = batch["views"]
        B = n * world_size
        h = model.backbone(
            torch.cat([original["image"], view1["image"], view2["image"]])
        )
        z = model.projector(h[B:])
        params = torch.cat(
            [model.equi.params_from_view(view1), model.equi.params_from_view(view2)]
        )
        y_views, y_hat, _ = model.equi(h[:B], h[B:], params)
        ref_inv = _ref_ntxent_global(z[:B], z[B:], model.simclr_loss.temperature)
        ref_equi = _ref_ntxent_global(y_views, y_hat, model.equi_loss.temperature)
    assert torch.allclose(avg_inv, ref_inv, atol=1e-5), (avg_inv, ref_inv)
    assert torch.allclose(avg_equi, ref_equi, atol=1e-5), (avg_equi, ref_equi)


def w_equimod_param_norm_uses_local_batch_statistics(rank, world_size):
    """The batch-norm standardisation of the parameters is per rank, not global.

    Each rank holds a different share of one batch. Without ``param_stats``
    the augmentation parameters go through a plain ``BatchNorm1d``, so under
    DDP every rank standardises them with the mean and variance of its own
    local batch, as the EquiMod docstrings state.
    """
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_gather

    model = _tiny_equimod(seed=0).train()
    model.log = lambda *args, **kwargs: None  # no Trainer to log to
    seen = {}
    model.equi.param_norm.register_forward_hook(
        lambda module, inputs, output: seen.update(raw=inputs[0], out=output)
    )

    n = 4
    batch = _equimod_batch(seed=0, n=n * world_size)
    with torch.no_grad():
        DistributedDataParallel(model)(
            _equimod_rows(batch, slice(rank * n, (rank + 1) * n)), "fit"
        )
    raw, out = seen["raw"], seen["out"]
    eps = model.equi.param_norm.eps

    def standardise(reference):
        return (raw - reference.mean(0)) / (
            reference.var(0, unbiased=False) + eps
        ).sqrt()

    everyone = torch.cat(all_gather(raw.clone()), dim=0)
    assert torch.allclose(out, standardise(raw), atol=1e-5)
    assert not torch.allclose(out, standardise(everyone), atol=1e-3)


# ---------------------------------------------------------------------------
# RotNet
# ---------------------------------------------------------------------------


def _tiny_rotnet(seed: int):
    """A 3-block NIN RotNet with weights fixed by ``seed``."""
    from stable_pretraining.methods import RotNet

    torch.manual_seed(seed)
    return RotNet(encoder_name="nin", num_blocks=3, feature_block=2)


def _rotnet_images(seed: int, n: int) -> torch.Tensor:
    """``n`` random 16x16 RGB images drawn from ``seed``."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 16, 16, generator=g)


def w_rotnet_ddp_step_keeps_ranks_in_sync(rank, world_size):
    """A DDP-wrapped RotNet step leaves identical parameters on every rank.

    Each rank rotates a different local batch; after backward + optimizer step
    the gradient all-reduce must have kept the replicas in lockstep, and every
    parameter (backbone and rotation head) must have received a gradient so
    DDP's reducer never waits on an unused one.
    """
    from torch.nn.parallel import DistributedDataParallel

    from stable_pretraining.utils import all_gather

    model = _tiny_rotnet(seed=0).train()
    ddp = DistributedDataParallel(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    out = ddp(_rotnet_images(seed=rank + 1, n=4))  # different data per rank
    assert out.loss.ndim == 0 and torch.isfinite(out.loss), out.loss
    out.loss.backward()
    missing = [
        n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing, missing
    opt.step()

    flat = torch.cat([p.detach().flatten() for p in model.parameters()])
    gathered = all_gather(flat.clone())
    for other in gathered:
        assert torch.allclose(other, flat, atol=1e-6)


def w_poly_view_crossgpu_matches_global(rank, world_size):
    """Per-rank DDP poly-view losses and gradients match the global-batch reference.

    Same argument as :func:`w_ntxent_crossgpu_matches_global`, with ``M = 3``
    views per sample. The single-process path is checked against the paper's
    algorithms and equations by the unit tests, so it serves as the reference.

    Checks the loss and the gradients. The loss alone would also match if the
    gathered negatives were detached; the gradients only match if they flow
    back through ``all_gather`` to the rank that produced them. Its backward
    sums every rank's contribution onto the source, so this rank's gradient is
    ``world_size`` times the gradient of the mean loss w.r.t. its slice.
    """
    from unittest.mock import patch

    from stable_pretraining.losses import PVCLoss, SufficientStatisticsLoss
    from stable_pretraining.utils import all_reduce

    target = "stable_pretraining.methods.poly_view.loss"

    torch.manual_seed(0)  # identical GLOBAL batch on every rank
    m, k, d = 3, 4, 16
    views_global = [torch.randn(k * world_size, d) for _ in range(m)]
    rows = slice(rank * k, (rank + 1) * k)

    for loss_fn in (
        PVCLoss(temperature=0.5, aggregation="geometric"),
        PVCLoss(temperature=0.5, aggregation="arithmetic"),
        SufficientStatisticsLoss(temperature=0.5),
    ):
        name = type(loss_fn).__name__
        # Fresh leaves per loss, so gradients do not accumulate across losses.
        views = [v[rows].clone().requires_grad_() for v in views_global]
        global_leaves = [v.clone().requires_grad_() for v in views_global]

        local = loss_fn(views)
        avg = all_reduce(local.detach().clone()) / world_size
        # all_gather's backward is a collective, so every rank must reach it.
        local.backward()

        # Inside a process group the loss would gather again; the reference
        # must see only the global batch it is given.
        with (
            patch(f"{target}.all_gather", lambda x: [x]),
            patch(f"{target}.get_rank", lambda: 0),
        ):
            ref = loss_fn(global_leaves)
        ref.backward()

        assert torch.allclose(avg, ref, atol=1e-5), (name, avg, ref)
        for i, (v, g) in enumerate(zip(views, global_leaves)):
            got = v.grad / world_size
            expected = g.grad[rows]
            assert torch.allclose(got, expected, atol=1e-6), (name, i, got, expected)
