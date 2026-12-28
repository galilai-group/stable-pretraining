"""TrainingFlopCounter gives textbook FLOPs, whatever the kernel and the precision.

Every expected number is computed by hand from the shapes.
"""

import sys
import types

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from stable_pretraining.utils.flops import TrainingFlopCounter

pytestmark = pytest.mark.unit


def mm(rows, inner, cols):
    """FLOPs of one matrix product."""
    return 2 * rows * inner * cols


class Block(torch.nn.Module):
    """A transformer block without norms."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.up = torch.nn.Linear(dim, 4 * dim)
        self.down = torch.nn.Linear(4 * dim, dim)

    def forward(self, x):
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.proj(
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        )
        return x + self.down(self.up(x).relu())


BATCH, TOKENS, DIM, HEADS = 2, 6, 8, 2
# The PaLM formula: 6 x parameters x tokens, and 12 x tokens^2 x width for attention.
BLOCK_MODEL = BATCH * (6 * 12 * DIM**2 * TOKENS + 12 * TOKENS**2 * DIM)
ATTENTION_SCORES = BATCH * 2 * TOKENS**2 * DIM


@pytest.fixture
def block():
    torch.manual_seed(0)
    return Block(DIM, HEADS)


@pytest.fixture
def x():
    return torch.randn(BATCH, TOKENS, DIM, requires_grad=True)


def test_transformer_block_matches_the_palm_formula(block, x):
    with TrainingFlopCounter() as counter:
        block(x).sum().backward()
    assert counter.flops == {
        ("model", "fp32"): BLOCK_MODEL,
        # The backward pass of the fused kernel computes the scores again.
        ("recomputed", "fp32"): ATTENTION_SCORES,
    }


def test_unfused_attention_has_the_same_model_flops(block, x):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH), TrainingFlopCounter() as counter:
        block(x).sum().backward()
    assert counter.flops == {("model", "fp32"): BLOCK_MODEL}


@pytest.mark.parametrize("reentrant", [False, True])
def test_activation_checkpointing_does_not_change_the_model_flops(block, x, reentrant):
    with TrainingFlopCounter() as counter:
        checkpoint(block, x, use_reentrant=reentrant).sum().backward()
    assert counter.total("model") == BLOCK_MODEL
    # At least the attention, and at most the whole forward pass, runs again.
    forward = BLOCK_MODEL // 3
    assert ATTENTION_SCORES < counter.total("recomputed") <= forward + ATTENTION_SCORES
    assert counter.total() == counter.total("model") + counter.total("recomputed")


@pytest.mark.parametrize("detached", [True, False])
def test_probe_is_counted_apart(detached):
    model, probe = (
        torch.nn.Linear(8, 16),
        torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4)
        ),
    )
    with TrainingFlopCounter(probes=[probe]) as counter:
        features = model(torch.randn(4, 8))
        out = probe(features.detach() if detached else features)
        (features.square().mean() + out.square().mean()).backward()
    assert counter.total("model") == 2 * mm(4, 8, 16)
    # Forward and weight gradients of both layers, input gradient of the second one,
    # and of the first one only if the probe trains the model too.
    first, second = mm(4, 16, 32), mm(4, 32, 4)
    expected = (2 if detached else 3) * first + 3 * second
    assert counter.total("probe") == expected
    assert counter.total("model", "probe") == counter.total()


def test_compiled_modules_are_counted(block, x):
    block.compile(backend="eager")
    block(x).sum().backward()
    with TrainingFlopCounter() as counter:
        block(x).sum().backward()
    assert counter.total("model") == BLOCK_MODEL


def test_loss_that_calls_autograd_grad():
    """PyTorch's own counter raises for a gradient penalty."""
    model, x = torch.nn.Linear(8, 16), torch.randn(4, 8, requires_grad=True)
    with TrainingFlopCounter() as counter:
        (grad,) = torch.autograd.grad(model(x).square().sum(), x, create_graph=True)
        grad.square().sum().backward()
    # It runs under grad mode, but it is no recomputation.
    assert counter.total("model") == counter.total() > 0


def test_precisions_are_told_apart():
    a = torch.randn(4, 8)
    with TrainingFlopCounter() as counter:
        a.bfloat16() @ a.bfloat16().T
        a.double() @ a.double().T
        with torch.autocast("cpu", torch.bfloat16):
            a @ a.T
    assert counter.flops == {
        ("model", "bf16"): 2 * mm(4, 8, 4),
        ("model", "fp64"): mm(4, 8, 4),
    }
    assert counter.share("bf16") == pytest.approx(2 / 3)
    assert counter.share("fp8") == 0


class _Fp8Tensor(torch.Tensor):
    """Like torchao's: reports the dtype that it replaces, and computes in FP8."""

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_wrapper_subclass(cls, data.shape, dtype=torch.float32)

    def __init__(self, data):
        self._data = data

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        args = [a._data.float() if isinstance(a, cls) else a for a in args]
        return func(*args, **(kwargs or {}))


def test_fp8_counts_against_a_peak_twice_as_high():
    a = _Fp8Tensor(torch.randn(4, 8).to(torch.float8_e4m3fn))
    b = _Fp8Tensor(torch.randn(8, 4).to(torch.float8_e4m3fn))
    with TrainingFlopCounter() as counter:
        torch.mm(a, b)
        torch.randn(4, 8) @ torch.randn(8, 4)
    assert counter.flops == {
        ("model", "fp8"): mm(4, 8, 4),
        ("model", "fp32"): mm(4, 8, 4),
    }
    assert counter.total("model") == 2 * mm(4, 8, 4)
    assert counter.total("model", bf16_equivalent=True) == 1.5 * mm(4, 8, 4)


@pytest.fixture
def flash_attn(monkeypatch):
    """Operators with the names and argument order of the flash-attn package."""
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    library = torch.library.Library("flash_attn", "DEF")
    qkv = "Tensor q, Tensor k, Tensor v"
    grads = "Tensor out, Tensor softmax_lse, Tensor? dq, Tensor? dk, Tensor? dv"
    lens = "Tensor cu_seqlens_q, Tensor cu_seqlens_k"
    for name, args, result in (
        ("forward", f"{qkv}, float dropout_p", lambda q, *_: q * 1),
        (
            "backward",
            f"Tensor grad_out, {qkv}, {grads}",
            lambda grad_out, *_: grad_out * 1,
        ),
        ("varlen_forward", f"{qkv}, {lens}", lambda q, *_: q * 1),
        (
            "varlen_backward",
            f"Tensor grad_out, {qkv}, {grads}, {lens}",
            lambda d, *_: d * 1,
        ),
    ):
        library.define(f"_flash_attn_{name}({args}) -> Tensor")
        library.impl(f"_flash_attn_{name}", result, "CompositeExplicitAutograd")
    yield torch.ops.flash_attn
    library._destroy()


def test_flash_attn_package(flash_attn):
    q = torch.randn(2, 10, 4, 8)  # batch, tokens, heads, dim: not the order of SDPA
    scores = 2 * 4 * mm(10, 8, 10)
    with TrainingFlopCounter() as counter:
        flash_attn._flash_attn_forward(q, q, q, 0.0)
        flash_attn._flash_attn_backward(q, q, q, q, q, q, None, None, None)
    assert counter.total("model") == 6 * scores
    assert counter.total("recomputed") == scores
    assert not counter.uncounted


@pytest.mark.parametrize("by_name", [False, True])
def test_flash_attn_packed_sequences_only_attend_to_themselves(flash_attn, by_name):
    q, ends = torch.randn(10, 4, 8), torch.tensor([0, 3, 10])
    scores = 4 * (mm(3, 8, 3) + mm(7, 8, 7))
    lens = {"cu_seqlens_q": ends, "cu_seqlens_k": ends}
    args, kwargs = ((), lens) if by_name else ((ends, ends), {})
    with TrainingFlopCounter() as counter:
        flash_attn._flash_attn_varlen_forward(q, q, q, ends, ends)
        flash_attn._flash_attn_varlen_backward(
            q, q, q, q, q, q, None, None, None, *args, **kwargs
        )
    assert counter.total("model") == 6 * scores
    assert counter.total("recomputed") == scores


def test_unknown_attention_kernel_is_reported():
    library = torch.library.Library("spt_test_kernels", "DEF")
    library.define("fancy_attention(Tensor q) -> Tensor")
    library.impl("fancy_attention", lambda q: q * 1, "CompositeExplicitAutograd")
    with TrainingFlopCounter() as counter:
        torch.ops.spt_test_kernels.fancy_attention(torch.randn(4))
    library._destroy()
    assert counter.uncounted == {"spt_test_kernels.fancy_attention.default"}


@pytest.mark.parametrize("packed", [False, True])
def test_flex_attention_counts_the_blocks_that_the_mask_keeps(packed):
    """PyTorch's own counter raises for FlexAttention."""
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    n, code = 512, flex.flex_attention.__code__
    mask = flex.create_block_mask(
        lambda b, h, i, j: (i // 128 == j // 128) if packed else (i >= 0),
        *(1, 1, n, n),
        device="cpu",
    )
    q = torch.randn(1, 2, n, 16)
    with torch.no_grad(), TrainingFlopCounter() as counter:
        out = flex.flex_attention(q, q, q, block_mask=mask)
    dense = 2 * 2 * mm(n, 16, n)
    assert counter.flops == {("model", "fp32"): dense // 4 if packed else dense}
    assert flex.flex_attention.__code__ is code, "flex_attention was not restored"
    allowed = (torch.arange(n) // 128).unsqueeze(0) == (torch.arange(n) // 128)[:, None]
    expected = F.scaled_dot_product_attention(
        q, q, q, attn_mask=allowed if packed else None
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("compiled", [False, True])
def test_flex_attention_backward_on_gpu(compiled):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    n, q = 512, torch.randn(1, 2, 512, 16, device="cuda", requires_grad=True)
    mask = flex.create_block_mask(
        lambda b, h, i, j: i // 128 == j // 128, 1, 1, n, n, device="cuda"
    )

    def attend(q):
        return flex.flex_attention(q, q, q, block_mask=mask)

    attend = torch.compile(attend) if compiled else attend
    attend(q).sum().backward()  # as in training: compiled code exists already
    expected, q.grad = q.grad, None
    with TrainingFlopCounter() as counter:
        attend(q).sum().backward()
    scores = 2 * mm(n, 16, n) // 4
    assert counter.total("model") == 6 * scores
    assert counter.total("recomputed") == scores
    torch.testing.assert_close(q.grad, expected, rtol=1e-3, atol=1e-4)


def test_everything_is_restored_after_an_error(block, x):
    hooks = torch.nn.modules.module
    before = len(hooks._global_forward_pre_hooks), len(hooks._global_forward_hooks)
    with pytest.raises(RuntimeError, match="boom"):
        with TrainingFlopCounter():
            block(x)
            raise RuntimeError("boom")
    assert torch.utils._python_dispatch._get_current_dispatch_mode() is None
    after = len(hooks._global_forward_pre_hooks), len(hooks._global_forward_hooks)
    assert after == before


def test_counting_does_not_change_the_result(block, x):
    block(x).square().sum().backward()
    expected = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()
    with TrainingFlopCounter(probes=[block.down]):
        block(x).square().sum().backward()
    for param, grad in zip(block.parameters(), expected, strict=True):
        torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
