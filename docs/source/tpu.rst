Google TPUs (experimental)
==========================

``stable-pretraining`` can train on Google TPUs through
`torch_tpu <https://github.com/google-pytorch/torch_tpu>`_, the PyTorch backend
that replaces PyTorch/XLA. Support is **experimental**: ``torch_tpu`` itself is
in beta.

Validated on TPU v5e (one chip and a 4-chip host) with ``torch_tpu`` 0.3.0,
``torch`` 2.13 and ``lightning`` 2.6: training, online probes, ``bf16-mixed``
autocast and checkpointing, plus resuming on one chip.

Requirements: a Cloud TPU VM or GKE node (TPU v5e or newer), Linux x86_64,
Python 3.11+ and ``torch>=2.11``.

Install
-------

On the TPU machine, install the ``tpu`` extra with the CPU build of PyTorch::

    pip install -e ".[tpu]" --extra-index-url https://download.pytorch.org/whl/cpu

Quick start
-----------

Asking for a TPU is exactly like asking for a GPU — a single trainer-config
switch:

.. code-block:: yaml

    trainer:
      accelerator: tpu
      devices: 1
      precision: bf16-mixed

No changes to your :class:`~stable_pretraining.Module`, forward function, or
callbacks are required. :class:`~stable_pretraining.Manager` detects
``accelerator: tpu`` and routes it through ``torch_tpu``; released Lightning
versions would otherwise look for the deprecated ``torch_xla``.

With an already-built ``pl.Trainer`` the Manager cannot rewrite the config, so
pass the pieces explicitly:

.. code-block:: python

    from stable_pretraining.utils.tpu import (
        TPUAccelerator,
        make_tpu_precision,
        make_tpu_strategy,
    )

    trainer = pl.Trainer(
        accelerator=TPUAccelerator(),
        strategy=make_tpu_strategy(),
        plugins=[make_tpu_precision()],
    )

Multiple chips
--------------

Set ``devices`` to the number of chips on the host to train with DDP, one
process per chip:

.. code-block:: yaml

    trainer:
      accelerator: tpu
      devices: 4
      precision: bf16-mixed

Workers have to be started together, each with its rank in the environment,
before any of them touches a chip. ``torch_tpu`` documents `two ways to do that
<https://github.com/google-pytorch/torch_tpu/blob/main/docs/distributed_support.md>`_
and both work.

**torchrun**::

    eval $(python -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE train.py

**Plain** ``python train.py``: the Manager acts as the parent launcher. Before
doing anything else it calls ``torch.tpu.distributed.set_tpu_launch_env`` and
starts one worker per chip with ``torch.distributed.launcher.elastic_launch``
(:func:`~stable_pretraining.utils.tpu.launch_tpu_workers`), then exits when they
finish. Code above the Manager call therefore also runs in every worker, and
must not touch the TPU: a ``seed_everything`` or ``torch.manual_seed`` there
already does, and the launcher then raises. This only happens for
``accelerator: tpu`` with more than one chip.

Notebooks and multi-task SLURM steps (``srun`` with several tasks, submitit)
cannot be re-run per chip this way and raise an error: use ``torchrun`` there.

With a pre-built ``pl.Trainer``, pass ``strategy=make_tpu_strategy(devices=4)``
and either use ``torchrun`` or call ``launch_tpu_workers(4)`` as the first
statement of the script.

- A run uses every chip of the host: 4 or 8 on TPU v5e and v6e.
- Only DDP is supported (``strategy`` unset, ``auto`` or ``ddp*``).
- Collectives only accept tensors on the TPU, not CPU tensors.

Notes
-----

- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, so an existing GPU config runs unchanged. ``32-true`` is
  slower and its matmuls still run at bfloat16 accuracy, because a TPU's default
  ``float32_matmul_precision`` is ``"medium"``. ``torch_tpu`` `recommends
  keeping that default
  <https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md>`_,
  so :func:`~stable_pretraining.make_it_fast` does not raise it to ``"high"``
  on a TPU.
- **Devices:** ``devices: auto`` means one chip, unless the process is already
  running under ``torchrun``, where it means every chip. Set the count
  explicitly for a plain ``python`` multi-chip run.
- **Checkpoints:** to load a TPU checkpoint on another machine with
  ``load_from_checkpoint``, pass ``map_location="cpu"``.
- **Device transforms:** :class:`~stable_pretraining.data.gpu_transforms.ToDevice`
  and the other ``gpu_transforms`` run on the TPU.
- **Memory:** ``DeviceStatsMonitor`` logs the chip's allocated, peak and
  reserved bytes (``torch.accelerator.memory_*``).
- **Testing:** hardware tests carry the ``tpu`` marker and are skipped unless a
  TPU is available: ``pytest stable_pretraining/tests -m tpu``.

Performance
-----------

Measured on one v5e chip with ``bf16-mixed``; see ``torch_tpu``'s `execution
model
<https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md>`_.

- **Fixed shapes:** ``torch_tpu`` compiles every new tensor shape, so keep batch
  shapes fixed (``drop_last=True``). The first steps of a run are slow, up to
  minutes for the first backward pass of a ViT at a very small batch size.
- **Compilation cache:** compiled programs are kept across runs in
  ``<cache_dir>/torch_tpu_cache`` (first step 5-16 s cold, under 1 s warm). Set
  ``TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`` to move it, e.g. to a ``gs://``
  path.
- **Optimized eager:** ``TORCH_TPU_DEFER_AND_FUSE=1`` in the environment made
  ResNet and ViT steps 16-42% faster, but MoCo v2 about 7x slower. Try it per
  method.
- **Compile:** ``Manager(compile=True)`` compiles the module with
  ``backend="tpu"``. On one chip a ResNet-50 step went from 68 to 36 ms, while
  ViT-S got slower (66 to 76 ms).
- **Channels-last** gave no gain on v5e.

Profiling and debugging
-----------------------

``trainer.profiler: pytorch`` records a trace, as does ``torch.profiler`` with
``ProfilerActivity.TPU``. Operations run asynchronously, so an error can
surface far from its cause: set ``TORCH_TPU_LAUNCH_BLOCKING=1`` to make it
surface in place, and ``TORCH_TPU_ENABLE_DEBUG_CHECKS=1`` to turn on bounds
checks, which are off by default.

Known torch_tpu limitations
---------------------------

Found with ``torch_tpu`` 0.3.0 (``libtpu`` 0.0.55, ``torch`` 2.13.0) on v5e.
These are gaps in ``torch_tpu``, not worked around here.
``test_known_torch_tpu_gap`` in ``tests/integration/test_tpu.py`` starts
failing when one of the single-operator ones is fixed.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Affected
     - Cause
   * - W-MSE, ``LiDAR`` callback
     - ``aten::_linalg_eigh`` is not implemented
   * - Data2Vec, I-JEPA
     - ``aten::smooth_l1_loss`` is not implemented (nor ``huber_loss``)
   * - LeJEPA, VISReg
     - ``_upsample_bicubic2d_aa_backward`` is not implemented (backward of an
       antialiased resize, bilinear too)
   * - CrossMAE, NEPA
     - "failed to inline functions in MLIR module", raised from
       ``F.layer_norm`` (no standalone repro found)
   * - ``sync_batchnorm: true``
     - ``aten::batch_norm_stats`` is not implemented
   * - ``FullGatherLayer`` backward
     - ``all_reduce`` refuses "inplace writes to overlapping views"
   * - ``compile=True`` on several chips
     - XLA error in ``torch.distributed.barrier``: "attempted to execute with 1
       argument lists when local device count is 0"
   * - ``torch.linalg.slogdet``
     - not implemented

These methods train on one chip: Barlow Twins, BEiT, BYOL, CMAE, DINO, DINOv2,
DINOv3, iBOT, iGPT, MAE, MaskFeat, MIM-Refiner, MoCo v2, MoCo v3, MSN, NNCLR,
PIRL, PMSN, SALT, SimCLR, SimMIM, SimSiam, SwAV, TiCO, VICReg, VICRegL. SALT
needs a few slow steps before it settles.
