Huawei Ascend NPU (experimental)
================================

``stable-pretraining`` can be pointed at Huawei Ascend NPUs through
`torch_npu <https://github.com/Ascend/pytorch>`_. Support is **experimental and
not yet validated**: the library itself has not been trained on an NPU. What is
known so far comes from an operator-level check (plain PyTorch, not this library)
on an Ascend 910B3 with CANN 9.0.0 and ``torch_npu`` 2.10.0.post4, listed under
`Known issues`_.

Install
-------

Install CANN and the ``torch_npu`` build that matches your PyTorch version,
following the `Ascend PyTorch instructions <https://github.com/Ascend/pytorch>`_,
then install ``stable-pretraining`` in the same environment (Python 3.11 or
later). ``torch_npu`` is not an extra of this package.

Quick start
-----------

.. code-block:: yaml

    trainer:
      accelerator: npu
      devices: 1
      precision: bf16-mixed

With an already-built ``pl.Trainer`` the Manager cannot rewrite the config, so
pass the pieces explicitly:

.. code-block:: python

    from stable_pretraining.utils.npu import (
        NPUAccelerator,
        make_npu_precision,
        make_npu_strategy,
    )

    trainer = pl.Trainer(
        accelerator=NPUAccelerator(),
        devices=1,
        strategy=make_npu_strategy(),
        plugins=[make_npu_precision()],
    )

Multiple devices
----------------

Set ``devices`` to a count to train with DDP over HCCL, one process per NPU.
``auto`` uses every visible NPU; restrict them with ``ASCEND_RT_VISIBLE_DEVICES``.
Only DDP is supported (``strategy`` unset, ``auto`` or ``ddp*``).

Notes
-----

- **Operator compile mode:** the accelerator calls
  ``torch.npu.set_compile_mode(jit_compile=True)`` before the first NPU
  operator (see below). Set ``SPT_NPU_JIT_COMPILE=0`` to keep the stack's
  default. Each new shape is compiled on first use, so keep batch shapes fixed
  (``drop_last=True``) and expect slow first steps.
- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, because fp16 loss scaling has not been tried on an NPU.

Known issues
------------

Found with ``torch_npu`` 2.10.0.post4 and CANN 9.0.0 on a 910B3:

- **With ``jit_compile=False``, ``GroupNorm`` backward is wrong and
  ``torch.linalg.vector_norm`` fails.** ``GroupNorm``'s forward matched CPU but
  its input gradient was 158% off, and ``vector_norm`` (so ``clip_grad_norm_``)
  failed with error 561000 (operator ``LpNormV2`` not found). With
  ``jit_compile=True`` both matched CPU. The accelerator sets it for this reason.
- **``scaled_dot_product_attention`` without a mask raised a device error**
  (507057/507015), and with a float mask ``ERR01007``, independent of the
  compile mode. timm ViTs call it by default; ``TIMM_FUSED_ATTN=0`` makes timm
  use its explicit attention instead, which has not been tried on an NPU yet.
- **``channels_last`` convolution is not supported** (``ERR01007``).
- **AdamW and ``clip_grad_norm_`` differ from CPU by about 1e-4 (relative).**
  Whether that matters for training has not been checked.

Not tested yet: training any method end to end, DDP, ``torch.compile``,
random-number generation, BatchNorm running statistics, checkpoint and resume,
throughput.
