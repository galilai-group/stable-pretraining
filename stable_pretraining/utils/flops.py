"""Count FLOPs: a budget for a block of code, and what a training step is made of."""

import contextlib
import re
import sys
import types
from collections import Counter
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils.flop_counter import FlopCounterMode, flop_registry


class FLOPBudgetExceeded(Exception):
    """Exception raised when FLOP budget is exceeded."""

    def __init__(self, budget: int, current: int, operation: str = ""):
        self.budget = budget
        self.current = current
        self.operation = operation
        super().__init__(
            f"FLOP budget exceeded: {current:,} FLOPs used (budget: {budget:,})"
            + (f" at operation: {operation}" if operation else "")
        )


class BudgetedFlopCounterMode(TorchDispatchMode):
    """FLOP counter with budget enforcement using composition.

    Wraps FlopCounterMode for counting, adds budget checking.
    """

    def __init__(self, flop_counter: FlopCounterMode, budget: int):
        self._flop_counter = flop_counter
        self.budget = budget
        self._last_op = ""

    @property
    def total_flops(self) -> int:
        return self._flop_counter.get_total_flops()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self._last_op = getattr(func, "__name__", str(func))

        # Call the function (FlopCounterMode will intercept and count)
        result = func(*args, **(kwargs or {}))

        # Check budget after FlopCounterMode has counted
        current = self.total_flops
        if current > self.budget:
            raise FLOPBudgetExceeded(self.budget, current, self._last_op)

        return result


@contextmanager
def flop_budget(budget: int, display: bool = False):
    """Context manager that counts FLOPs and raises when budget is exceeded.

    :param budget: Maximum number of FLOPs allowed
    :param display: Whether to print FLOP breakdown on exit
    :yields: Counter object with .total_flops property

    Example:
        try:
            with flop_budget(1e9) as counter:
                for i in range(1000):
                    out = model(x)
                    print(f"FLOPs so far: {counter.total_flops:,}")
        except FLOPBudgetExceeded as e:
            print(f"Stopped at {e.current:,} FLOPs")
    """
    budget = int(budget)

    # FlopCounterMode does the counting
    flop_counter = FlopCounterMode(display=display)

    # Our mode checks the budget after each op
    budget_checker = BudgetedFlopCounterMode(flop_counter, budget)

    # Stack: budget_checker (top) -> flop_counter (bottom) -> actual ops
    # When op is called: budget_checker intercepts -> calls func ->
    # flop_counter intercepts and counts -> actual op runs ->
    # returns to budget_checker which checks budget
    with flop_counter:
        with budget_checker:
            yield budget_checker


# Matrix products in these types run faster than in FP16/BF16 on the GPUs that
# support them, by this factor.
PRECISION_SPEEDUP = {"fp8": 2.0}

# One of the five matrix products in the backward pass of a fused attention kernel
# computes the attention scores again: they are too large to be stored.
_ATTENTION_BACKWARD_RECOMPUTED = 1 / 5


def _attention_flops(heads_and_batch, q_len, k_len, dim, backward):
    """FLOPs of one fused attention kernel: 2 matrix products, or 5 backward."""
    return (5 if backward else 2) * 2 * heads_and_batch * q_len * k_len * dim


def _sdpa(query, key, value, *args, out_shape=None, **kwargs):
    batch, heads, q_len, dim = query
    return _attention_flops(batch * heads, q_len, key[-2], dim, backward=False)


def _sdpa_backward(grad_out, query, key, value, *args, out_shape=None, **kwargs):
    batch, heads, q_len, dim = query
    return _attention_flops(batch * heads, q_len, key[-2], dim, backward=True)


def _flash_attn(q, k, v, *args, out_shape=None, **kwargs):
    batch, q_len, heads, dim = q
    return _attention_flops(batch * heads, q_len, k[1], dim, backward=False)


def _flash_attn_backward(grad_out, q, k, v, *args, out_shape=None, **kwargs):
    batch, q_len, heads, dim = q
    return _attention_flops(batch * heads, q_len, k[1], dim, backward=True)


def _packed_flops(q, cu_seqlens_q, cu_seqlens_k, backward):
    """Packed sequences: each one only attends to itself."""
    pairs = (cu_seqlens_q.long().diff() * cu_seqlens_k.long().diff()).sum().item()
    return _attention_flops(q.shape[1], 1, pairs, q.shape[2], backward)


def _flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, *args, **kwargs):
    return _packed_flops(q, cu_seqlens_q, cu_seqlens_k, backward=False)


def _flash_attn_varlen_backward(
    grad_out, q, k, v, out, lse, dq, dk, dv, *args, **kwargs
):
    seqlens = [kwargs.get("cu_seqlens_q"), kwargs.get("cu_seqlens_k")]
    if seqlens[0] is None:
        seqlens = args[:2]
    return _packed_flops(q, *seqlens, backward=True)


for _formula in (_flash_attn_varlen, _flash_attn_varlen_backward):
    _formula._get_raw = True  # receive tensors, not only their shapes


def _visited_fraction(block_mask, k_len: int) -> float:
    """Share of the attention matrix that FlexAttention computes with this mask."""
    if block_mask is None:
        return 1.0
    visited = block_mask.kv_num_blocks.float().mean().item()
    if block_mask.full_kv_num_blocks is not None:
        visited += block_mask.full_kv_num_blocks.float().mean().item()
    return min(1.0, visited * block_mask.BLOCK_SIZE[1] / k_len)


def _attention_formulas():
    """Attention kernels that PyTorch's counter misses.

    Returns:
        The formulas, and which of all attention kernels are backward passes.
    """
    formulas, backward = {}, set()

    def add(namespace, name, formula):
        op = getattr(namespace, name, None)
        if op is not None:
            formulas[op] = formula

    aten = torch.ops.aten
    for name in ("flash_attention_for_cpu", "fused_attention_overrideable"):
        add(aten, f"_scaled_dot_product_{name}", _sdpa)
        add(aten, f"_scaled_dot_product_{name}_backward", _sdpa_backward)
    # The flash-attn package registers these when it is imported.
    if "flash_attn" in sys.modules:
        ops = torch.ops.flash_attn
        add(ops, "_flash_attn_forward", _flash_attn)
        add(ops, "_flash_attn_backward", _flash_attn_backward)
        add(ops, "_flash_attn_varlen_forward", _flash_attn_varlen)
        add(ops, "_flash_attn_varlen_backward", _flash_attn_varlen_backward)
    for op in (*flop_registry, *formulas):
        name = str(op)
        if "attention" in name or "attn" in name:
            if name.endswith("backward"):
                backward.add(op)
    return formulas, backward


def _precision(args) -> str:
    """Return the number format in which an operation computes: ``"bf16"``, ``"fp8"``..."""
    first = None
    for leaf in torch.utils._pytree.tree_leaves(args):
        if not isinstance(leaf, torch.Tensor) or not leaf.is_floating_point():
            continue
        # torchao's FP8 tensors keep the dtype that they replace; the data tells.
        data = getattr(leaf, "_data", None)
        dtype = str(data.dtype if isinstance(data, torch.Tensor) else leaf.dtype)
        if "float8" in dtype:
            return "fp8"
        first = first or dtype
    return (
        (first or "?")
        .replace("torch.", "")
        .replace("bfloat", "bf")
        .replace("float", "fp")
    )


class TrainingFlopCounter:
    """Count the FLOPs of one training step, split by purpose and by precision.

    A context manager for a forward and backward pass, in which compiled modules run
    uncompiled. Extends
    :class:`torch.utils.flop_counter.FlopCounterMode`, which gives one total:

    - ``"model"``: what the forward and backward passes need. Attention counts as
      the usual 6 matrix products (2 forward, 4 backward), whatever the kernel.
    - ``"recomputed"``: work done again to save memory, by activation checkpointing
      and by the backward pass of FlashAttention.
    - ``"probe"``: forward and backward passes of ``probes``.

    It also counts attention kernels that PyTorch's counter misses (on CPU, or from the
    ``flash-attn`` package), and leaves out the blocks that FlexAttention skips.

    Args:
        probes: Modules to report apart from the model, e.g. online probes.

    Attributes:
        flops: FLOPs by ``(purpose, precision)``, e.g. ``("model", "bf16")``.
        uncounted: Names of custom operations that look like matrix products or
            attention, and for which no formula is known.
    """

    def __init__(self, probes=()):
        self.flops: Counter = Counter()
        self.uncounted: set = set()
        self._probes = {id(module) for module in probes}
        self._probe_depth = 0
        self._recompute_depth = 0
        self._probe_inputs: list = []

    def total(self, *purposes: str, bf16_equivalent: bool = False) -> float:
        """Return the FLOPs for ``purposes`` (default: all of them).

        Args:
            *purposes: Any of ``"model"``, ``"probe"`` and ``"recomputed"``.
            bf16_equivalent: Count operations in a faster precision for the time that
                they need at peak speed: one FP8 FLOP is half a BF16 FLOP.
        """
        return sum(
            flops / (PRECISION_SPEEDUP.get(precision, 1.0) if bf16_equivalent else 1)
            for (purpose, precision), flops in self.flops.items()
            if not purposes or purpose in purposes
        )

    def share(self, precision: str) -> float:
        """Return the share of all FLOPs computed in ``precision``, from 0 to 1."""
        total = sum(self.flops.values())
        return (
            sum(f for (_, p), f in self.flops.items() if p == precision) / total
            if total
            else 0.0
        )

    def __enter__(self):
        formulas, self._attention_backward = _attention_formulas()
        self._stack = contextlib.ExitStack()
        with contextlib.ExitStack() as stack:
            # The counter sees single operations, not compiled graphs.
            stack.enter_context(torch.compiler.set_stance("force_eager"))
            hooks = torch.nn.modules.module
            handle = hooks.register_module_forward_pre_hook(self._enter_module)
            stack.callback(handle.remove)
            # Checkpointing stops a recomputed forward pass with an exception.
            handle = hooks.register_module_forward_hook(
                self._exit_module, always_call=True
            )
            stack.callback(handle.remove)
            self._counter = FlopCounterMode(display=False, custom_mapping=formulas)
            self._counter.mod_tracker = _NoModuleTracker()
            stack.enter_context(self._counter)
            stack.enter_context(_SplitMode(self))
            stack.enter_context(_count_flex_attention(self))
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self._stack.close()
        self._probe_inputs.clear()

    def _enter_module(self, module, args):
        if torch._C._current_autograd_node() is not None:
            # A module that runs during the backward pass: checkpointing.
            self._recompute_depth += 1
        elif id(module) in self._probes:
            self._probe_depth += 1
            self._probe_inputs.append(_grad_nodes(args))

    def _exit_module(self, module, args, output):
        if torch._C._current_autograd_node() is not None:
            self._recompute_depth = max(0, self._recompute_depth - 1)
        elif id(module) in self._probes and self._probe_depth:
            self._probe_depth -= 1
            # Mark the graph of the probe, to recognize its backward pass.
            seen = set(self._probe_inputs.pop())
            todo = [node for node in _grad_nodes(output) if node not in seen]
            while todo:
                node = todo.pop()
                if node in seen:
                    continue
                seen.add(node)
                node.metadata["spt_probe"] = True
                todo += [n for n, _ in node.next_functions if n is not None]

    def _add(self, flops, precision, attention_backward=False):
        node = torch._C._current_autograd_node()
        if self._recompute_depth:
            purpose = "recomputed"
        elif self._probe_depth or (node and node.metadata.get("spt_probe")):
            purpose = "probe"
        else:
            purpose = "model"
        if attention_backward:
            recomputed = int(flops * _ATTENTION_BACKWARD_RECOMPUTED)
            self.flops["recomputed", precision] += recomputed
            flops -= recomputed
        self.flops[purpose, precision] += flops


def _grad_nodes(values):
    return [
        leaf.grad_fn
        for leaf in torch.utils._pytree.tree_leaves(values)
        if isinstance(leaf, torch.Tensor) and leaf.grad_fn is not None
    ]


class _NoModuleTracker(contextlib.nullcontext):
    """Replace PyTorch's, which fails if the training step calls ``autograd.grad``."""

    parents = {"Global"}


class _SplitMode(TorchDispatchMode):
    """See each operation first, and ask ``FlopCounterMode`` what it cost."""

    supports_higher_order_operators = True

    def __init__(self, owner: TrainingFlopCounter):
        super().__init__()
        self.owner = owner

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        counter = self.owner._counter
        before = counter.get_total_flops()
        out = func(*args, **(kwargs or {}))
        flops = counter.get_total_flops() - before
        if flops:
            packet = getattr(func, "_overloadpacket", func)
            self.owner._add(
                flops, _precision(args), packet in self.owner._attention_backward
            )
        elif getattr(func, "namespace", "aten") not in ("aten", "prim", "prims"):
            if re.search(r"att(entio)?n|gemm|matmul|linear", str(func)):
                self.owner.uncounted.add(str(func))
        return out


@contextlib.contextmanager
def _count_flex_attention(owner: TrainingFlopCounter):
    """Count FlexAttention from its mask, and run it outside of the counter.

    Its operator fails under ``FlopCounterMode``, compiled or not. Models import the
    function under any name, so its code is replaced, not a reference to it.
    """
    try:
        from torch.nn.attention.flex_attention import flex_attention
    except ImportError:  # torch < 2.5
        flex_attention = None
    if flex_attention is None or flex_attention.__closure__:
        yield
        return

    code, scope = flex_attention.__code__, flex_attention.__globals__
    original = types.FunctionType(
        code, scope, flex_attention.__name__, flex_attention.__defaults__
    )
    original.__kwdefaults__ = flex_attention.__kwdefaults__

    def counted(query, key, value, score_mod=None, block_mask=None, *args, **kwargs):
        batch, heads, q_len, dim = query.shape
        k_len, precision = key.shape[-2], _precision(query)
        # Every matrix product shrinks with the blocks that the mask leaves out.
        pairs = q_len * k_len * _visited_fraction(block_mask, k_len)
        forward, backward = (
            int(_attention_flops(batch * heads, 1, pairs, dim, b))
            for b in (False, True)
        )
        owner._add(forward, precision)
        # Compiled, as in training: the uncompiled version stores all the scores.
        with _disable_current_modes(), torch.compiler.set_stance("default"):
            out = torch.compile(original)(
                query, key, value, score_mod, block_mask, *args, **kwargs
            )
        for node in _grad_nodes(out):
            node.register_prehook(lambda grads: owner._add(backward, precision, True))
        return out

    def forward_call(*args, **kwargs):
        return _spt_counted_flex_attention(*args, **kwargs)  # noqa: F821

    scope["_spt_counted_flex_attention"] = counted
    flex_attention.__code__ = forward_call.__code__
    try:
        yield
    finally:
        flex_attention.__code__ = code
        del scope["_spt_counted_flex_attention"]
