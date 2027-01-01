"""Unit tests verifying MPS compatibility and CPU parity across losses and utilities."""

import pytest
import torch

from stable_pretraining.backbone.direct_predictor import DirectPredictor
from stable_pretraining.backbone.utils import TeacherStudentWrapper
from stable_pretraining.callbacks.queues import OrderedQueue, UnsortedQueue
from stable_pretraining.methods.align_uniform.loss import AlignUniformLoss
from stable_pretraining.methods.corinfomax.loss import (
    CorInfoMaxLoss,
    _device_supports_logdet_backward,
)
from stable_pretraining.methods.lambda_jepa.loss import SACRegLoss
from stable_pretraining.methods.lfr.method import (
    random_image_projector,
    select_diverse_projectors,
)
from stable_pretraining.methods.lpjepa.loss import RDMReg
from stable_pretraining.methods.mmcr.loss import MMCRLoss
from stable_pretraining.methods.wmse.forward import _eigen_whiten

HAS_MPS = torch.backends.mps.is_available()
pytestmark = pytest.mark.unit


def _require_mps():
    if not HAS_MPS:
        pytest.skip("MPS device unavailable")


def test_host_state_mixin_on_mps():
    _require_mps()
    q_unsorted = UnsortedQueue(max_length=16).to("mps")
    q_unsorted.append(torch.randn(4, 8, device="mps"))
    assert q_unsorted.get().shape == (4, 8)

    q_ordered = OrderedQueue(max_length=16).to("mps")
    q_ordered.append(torch.randn(4, 8, device="mps"))
    assert q_ordered.get().shape == (4, 8)

    net = torch.nn.Linear(8, 8)
    ts = TeacherStudentWrapper(net, warm_init=True).to("mps")
    x = torch.randn(4, 8, device="mps")
    assert ts.forward_student(x).shape == (4, 8)
    assert ts.forward_teacher(x).shape == (4, 8)
    ts.update_teacher()


@pytest.mark.parametrize("use_autocast", [False, True])
def test_align_uniform_mps_matches_cpu(use_autocast):
    _require_mps()
    torch.manual_seed(20)
    zi_cpu = torch.randn(32, 16, requires_grad=True)
    zj_cpu = torch.randn(32, 16, requires_grad=True)
    zi_mps = zi_cpu.detach().to("mps").requires_grad_(True)
    zj_mps = zj_cpu.detach().to("mps").requires_grad_(True)

    loss_fn = AlignUniformLoss(alpha=2.0, t=2.0)
    loss_cpu = loss_fn(zi_cpu, zj_cpu)
    gi_cpu, gj_cpu = torch.autograd.grad(loss_cpu, (zi_cpu, zj_cpu))

    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_autocast):
        loss_mps = loss_fn(zi_mps, zj_mps)
    gi_mps, gj_mps = torch.autograd.grad(loss_mps, (zi_mps, zj_mps))

    torch.testing.assert_close(loss_mps.cpu(), loss_cpu, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gi_mps.cpu(), gi_cpu, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gj_mps.cpu(), gj_cpu, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("scale", "t"),
    [(0.0, 2.0), (1e-14, 2.0), (1e15, 2.0), (1.0, 1000.0)],
)
def test_align_uniform_mps_extreme_inputs_finite(scale, t):
    _require_mps()
    base = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        device="mps",
    )
    zi = (base * scale).requires_grad_(True)
    zj = (base * scale).requires_grad_(True)
    loss = AlignUniformLoss(t=t)(zi, zj)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(zi.grad).all()
    assert torch.isfinite(zj.grad).all()


@pytest.mark.parametrize("use_autocast", [False, True])
def test_sacreg_mps_matches_cpu(use_autocast):
    _require_mps()
    torch.manual_seed(21)
    x_cpu = torch.randn(32, 16, requires_grad=True)
    x_mps = x_cpu.detach().to("mps").requires_grad_(True)

    loss_mps = SACRegLoss(slice_dim=8, eps=1e-4, queue_length=16).to("mps")
    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_autocast):
        out_mps = loss_mps(x_mps)
    out_mps.backward()
    assert torch.isfinite(out_mps)
    assert x_mps.grad is not None and torch.isfinite(x_mps.grad).all()

    orig_randn = torch.randn
    fixed_gauss = orig_randn(16, 8, generator=torch.Generator().manual_seed(99))

    def fake_randn(*args, **kwargs):
        return fixed_gauss.to(device=kwargs.get("device", "cpu"))

    loss_cpu_noq = SACRegLoss(slice_dim=8, eps=1e-4, queue_length=0)
    loss_mps_noq = SACRegLoss(slice_dim=8, eps=1e-4, queue_length=0).to("mps")
    mp = pytest.MonkeyPatch()
    mp.setattr(torch, "randn", fake_randn)
    try:
        xc = x_cpu.detach().clone().requires_grad_(True)
        xm = x_cpu.detach().to("mps").requires_grad_(True)
        vc = loss_cpu_noq(xc)
        vm = loss_mps_noq(xm)
        gc = torch.autograd.grad(vc, xc)[0]
        gm = torch.autograd.grad(vm, xm)[0]
    finally:
        mp.undo()
    torch.testing.assert_close(vm.cpu(), vc, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gm.cpu(), gc, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("lmbda", [0.0, 0.5])
@pytest.mark.parametrize("use_autocast", [False, True])
def test_mmcr_mps_matches_cpu(lmbda, use_autocast):
    _require_mps()
    torch.manual_seed(22)
    z_cpu = torch.randn(12, 4, 16, requires_grad=True)
    z_mps = z_cpu.detach().to("mps").requires_grad_(True)

    loss_fn = MMCRLoss(lmbda=lmbda)
    out_cpu = loss_fn(z_cpu)
    g_cpu = torch.autograd.grad(out_cpu, z_cpu)[0]

    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_autocast):
        out_mps = loss_fn(z_mps)
    g_mps = torch.autograd.grad(out_mps, z_mps)[0]

    torch.testing.assert_close(out_mps.cpu(), out_cpu, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g_mps.cpu(), g_cpu, rtol=1e-4, atol=1e-5)


def test_direct_predictor_mps_matches_cpu():
    _require_mps()
    torch.manual_seed(23)
    pred_cpu = DirectPredictor(dim=16, rho=0.3, eps=0.1)
    pred_mps = DirectPredictor(dim=16, rho=0.3, eps=0.1).to("mps")

    for _ in range(3):
        z_cpu = torch.randn(24, 16)
        pred_cpu.update(z_cpu)
        pred_mps.update(z_cpu.to("mps"))
        torch.testing.assert_close(
            pred_mps.weight.cpu(), pred_cpu.weight, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            pred_mps(z_cpu.to("mps")).cpu(), pred_cpu(z_cpu), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("use_autocast", [False, True])
def test_corinfomax_mps_matches_cpu(use_autocast):
    _require_mps()
    torch.manual_seed(24)
    loss_cpu = CorInfoMaxLoss(projection_dim=16, statistics_dtype=torch.float32)
    loss_mps = CorInfoMaxLoss(projection_dim=16, statistics_dtype=torch.float32).to(
        "mps"
    )

    z1_cpu = torch.randn(24, 16, requires_grad=True)
    z2_cpu = torch.randn(24, 16, requires_grad=True)
    z1_mps = z1_cpu.detach().to("mps").requires_grad_(True)
    z2_mps = z2_cpu.detach().to("mps").requires_grad_(True)

    out_cpu = loss_cpu(z1_cpu, z2_cpu)
    g1_cpu, g2_cpu = torch.autograd.grad(out_cpu, (z1_cpu, z2_cpu))

    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_autocast):
        out_mps = loss_mps(z1_mps, z2_mps)
    g1_mps, g2_mps = torch.autograd.grad(out_mps, (z1_mps, z2_mps))

    torch.testing.assert_close(out_mps.cpu(), out_cpu, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g1_mps.cpu(), g1_cpu, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g2_mps.cpu(), g2_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("p", [0.5, 1.5, 3.0])
def test_rdmreg_non_laplace_gaussian_mps(p):
    _require_mps()
    torch.manual_seed(25)
    reg = RDMReg(num_slices=16, p=p).to("mps")
    z1 = torch.randn(16, 8, device="mps").relu().requires_grad_(True)
    z2 = torch.randn(16, 8, device="mps").relu().requires_grad_(True)
    loss = reg(z1, z2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(z1.grad).all()
    assert torch.isfinite(z2.grad).all()

    reg_a = RDMReg(num_slices=16, p=p).to("mps")
    reg_b = RDMReg(num_slices=16, p=p).to("mps")
    torch.testing.assert_close(
        reg_a(z1.detach(), z2.detach()), reg_b(z1.detach(), z2.detach())
    )


def test_lfr_select_diverse_projectors_mps_matches_cpu():
    _require_mps()
    torch.manual_seed(26)
    projectors_cpu = [random_image_projector(dim=16) for _ in range(6)]
    projectors_mps = [random_image_projector(dim=16) for _ in range(6)]
    for pc, pm in zip(projectors_cpu, projectors_mps):
        pm.load_state_dict(pc.state_dict())
    sample = torch.randn(8, 3, 32, 32)
    idx_cpu = select_diverse_projectors(projectors_cpu, sample, count=3)
    idx_mps = select_diverse_projectors(projectors_mps, sample.to("mps"), count=3)
    assert idx_mps == idx_cpu


def test_wmse_eigen_whiten_mps_matches_cpu():
    _require_mps()
    torch.manual_seed(27)
    z_cpu = torch.randn(32, 16, requires_grad=True)
    out_cpu = _eigen_whiten(z_cpu, eps=1e-3)
    out_cpu.square().mean().backward()

    z_mps = z_cpu.detach().to("mps").requires_grad_(True)
    out_mps = _eigen_whiten(z_mps, eps=1e-3)
    out_mps.square().mean().backward()

    torch.testing.assert_close(out_mps.cpu(), out_cpu, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(z_mps.grad.cpu(), z_cpu.grad, rtol=1e-4, atol=1e-4)


def _fail_first(monkeypatch, owner, name, error=NotImplementedError):
    """Make ``owner.name`` fail on every other call: the native call, not the CPU one."""
    original, calls = getattr(owner, name), []

    def patched(*args, **kwargs):
        calls.append(name)
        if len(calls) % 2:
            raise error(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, patched)
    return calls


def _value_and_grad(fn, *inputs, autocast=False):
    inputs = [x.clone().requires_grad_() for x in inputs]
    torch.manual_seed(0)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = fn(*inputs)
    # Not a plain sum (of squares): whitening makes those constant.
    return out, torch.autograd.grad(out.cos().sum(), inputs)


@pytest.mark.parametrize(
    ("make_fn", "name"),
    [
        (lambda: SACRegLoss(slice_dim=8, queue_length=0), "qr"),
        (lambda: lambda z: MMCRLoss(0.5)(z.view(8, 4, 16)), "svdvals"),
        (lambda: _eigen_whiten, "eigh"),
    ],
    ids=["sacreg", "mmcr", "wmse"],
)
def test_cpu_fallback_matches_native(monkeypatch, make_fn, name):
    """Runs without a Mac: the fallback gives the native value and gradient."""
    z = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))
    native = _value_and_grad(make_fn(), z)
    calls = _fail_first(monkeypatch, torch.linalg, name)
    fallback = _value_and_grad(make_fn(), z)
    assert len(calls) >= 2
    torch.testing.assert_close(fallback, native)


@pytest.mark.parametrize("duplicates", [False, True])
def test_align_uniform_without_pdist_matches_native(monkeypatch, duplicates):
    z = torch.randn(2, 32, 16, generator=torch.Generator().manual_seed(1))
    if duplicates:
        z[:, 1] = z[:, 0]
    native = _value_and_grad(AlignUniformLoss(), *z)

    def no_pdist(*args, **kwargs):
        raise NotImplementedError

    monkeypatch.setattr(torch, "pdist", no_pdist)
    # Autocast must not lower the precision of the matrix product.
    fallback = _value_and_grad(AlignUniformLoss(), *z, autocast=True)
    torch.testing.assert_close(fallback, native, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("error", [TypeError, NotImplementedError])
def test_direct_predictor_fallback_matches_native(monkeypatch, error):
    z = torch.randn(24, 16, generator=torch.Generator().manual_seed(1))
    native, fallback = DirectPredictor(dim=16), DirectPredictor(dim=16)
    native.update(z)
    calls = _fail_first(monkeypatch, torch.linalg, "eigh", error)
    fallback.update(z)
    assert len(calls) == 2
    torch.testing.assert_close(fallback.weight, native.weight, rtol=0, atol=0)


def test_host_state_without_float64_matches_native(monkeypatch):
    wrapper = TeacherStudentWrapper(torch.nn.Linear(4, 4), base_ema_coefficient=0.99)
    queue = OrderedQueue(max_length=8)
    queue.append(torch.randn(5, 4))
    native = []
    for module in (wrapper, queue):
        module._state_seen = None
        native.append(module._read_state())

    def no_double(self):
        raise TypeError("float64 is not supported")

    monkeypatch.setattr(torch.Tensor, "double", no_double)
    for module, expected in zip((wrapper, queue), native):
        module._state_seen = None
        state = module._read_state()
        assert state == expected
        assert [type(v) for v in state.values()] == [type(v) for v in expected.values()]


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if HAS_MPS else []))
def test_rdmreg_gamma_fallback_draws_new_samples(monkeypatch, device):
    """Each draw differs, and has the variance that ``sigma`` normalizes to 1."""
    reg = RDMReg(p=1.5, mu=20.0)  # far from 0, so that the relu changes nothing
    x = torch.empty(200, 200, device=device)
    _fail_first(monkeypatch, torch, "_standard_gamma")
    draws = []
    for step in range(2):
        generator = torch.Generator(device=device).manual_seed(step)
        draws += [reg._sample_targets(x, generator).cpu() - 20 for _ in range(2)]
    for i, draw in enumerate(draws):
        assert abs(draw.mean()) < 0.03 and abs(draw.std() - 1) < 0.03
        for other in draws[:i]:
            # Compare magnitudes: the signs come from another random draw.
            assert not torch.allclose(draw.abs(), other.abs(), atol=1e-3)


def test_logdet_probe(monkeypatch):
    _device_supports_logdet_backward.cache_clear()
    with torch.no_grad():
        assert _device_supports_logdet_backward(torch.device("cpu"))
    _device_supports_logdet_backward.cache_clear()
    _fail_first(monkeypatch, torch, "logdet")
    assert not _device_supports_logdet_backward(torch.device("cpu"))
    _device_supports_logdet_backward.cache_clear()
