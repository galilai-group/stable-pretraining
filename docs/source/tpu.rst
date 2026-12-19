Google TPUs (experimental)
==========================

``stable-pretraining`` can train on Google TPUs through
`torch_tpu <https://github.com/google-pytorch/torch_tpu>`_, the PyTorch backend
that replaces PyTorch/XLA. Support is **experimental and single-chip**:
``torch_tpu`` itself is in beta, and multi-chip (DDP) training is not wired up
yet.

Validated on a single TPU v5e chip with ``torch_tpu`` 0.3.0, ``torch`` 2.11 and
``lightning`` 2.6: training, online probes, ``bf16-mixed`` autocast,
checkpointing and resuming.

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

Notes
-----

- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, so an existing GPU config runs unchanged.
- **Devices:** only ``devices: 1`` is accepted; anything else raises.
- **Checkpoints:** to load a TPU checkpoint on another machine with
  ``load_from_checkpoint``, pass ``map_location="cpu"``.
- **Performance:** ``torch_tpu`` recompiles when tensor shapes change, so keep
  batch shapes fixed (``drop_last=True``).
- **Testing:** hardware tests carry the ``tpu`` marker and are skipped unless a
  TPU is available: ``pytest stable_pretraining/tests -m tpu``.
