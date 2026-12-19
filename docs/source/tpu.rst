Google TPUs (experimental)
==========================

``stable-pretraining`` can train on Google TPUs through
`torch_tpu <https://github.com/google-pytorch/torch_tpu>`_, the PyTorch backend
that replaces PyTorch/XLA. Support is **experimental**: ``torch_tpu`` itself is
in beta.

Validated on TPU v5e (one chip and a 4-chip host) with ``torch_tpu`` 0.3.0,
``torch`` 2.11 and ``lightning`` 2.6: training, online probes, ``bf16-mixed``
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

Run the script as usual (``python train.py``). ``torch_tpu`` needs every
worker's rank in the environment before the process first touches a chip, which
only ``torchrun`` provides, so the Manager re-launches the command under
``torchrun`` before doing anything else. Code above the Manager call therefore
runs once more in every worker, and must not touch the TPU.

Launching by hand is equivalent, and required with a pre-built ``pl.Trainer``
(pass ``strategy=make_tpu_strategy(devices=4)``)::

    eval $(python -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE train.py

- A run uses every chip of the host: 4 or 8 on TPU v5e and v6e.
- Only DDP is supported (``strategy`` unset, ``auto`` or ``ddp*``).
- Collectives only accept tensors on the TPU, not CPU tensors.

Notes
-----

- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, so an existing GPU config runs unchanged.
- **Devices:** ``auto`` means one chip, or all of them under ``torchrun``.
- **Checkpoints:** to load a TPU checkpoint on another machine with
  ``load_from_checkpoint``, pass ``map_location="cpu"``.
- **Performance:** ``torch_tpu`` recompiles when tensor shapes change, so keep
  batch shapes fixed (``drop_last=True``).
- **Testing:** hardware tests carry the ``tpu`` marker and are skipped unless a
  TPU is available: ``pytest stable_pretraining/tests -m tpu``.
