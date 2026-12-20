AWS Trainium (experimental)
===========================

``stable-pretraining`` can train on AWS Trainium through
`torch-neuronx <https://github.com/aws-neuron/torch-neuronx>`_, the native
PyTorch backend (PyTorch/XLA is not used). Support is **experimental**:
``torch-neuronx`` itself is in beta.

Validated on Trn2 with ``torch-neuronx`` 2.14.3, ``torch`` 2.14 and
``lightning`` 2.6: training, ``bf16-mixed`` autocast, checkpointing and resuming
on one device, DDP on two devices, and LeJEPA with a ViT-S/16.

Requirements: a Trn2 or Trn3 instance and Python 3.12 or later.

Install
-------

Use a Neuron DLAMI or Deep Learning Container, or follow the
`torch-neuronx installation steps
<https://github.com/aws-neuron/torch-neuronx#installation>`_, then install
``stable-pretraining`` in the same environment. ``torch-neuronx`` pins the
PyTorch version and comes from the AWS package index, so it is not an extra of
this package. The ``neuronx-cc`` compiler must be on ``PATH``; otherwise every
operation fails with ``posix_spawn failed: No such file or directory``.

Quick start
-----------

.. code-block:: yaml

    trainer:
      accelerator: neuron
      devices: 1
      precision: bf16-mixed

No changes to your :class:`~stable_pretraining.Module`, forward function, or
callbacks are required. With an already-built ``pl.Trainer`` the Manager cannot
rewrite the config, so pass the pieces explicitly:

.. code-block:: python

    from stable_pretraining.utils.neuron import (
        NeuronAccelerator,
        make_neuron_precision,
        make_neuron_strategy,
    )

    trainer = pl.Trainer(
        accelerator=NeuronAccelerator(),
        devices=1,
        strategy=make_neuron_strategy(),
        plugins=[make_neuron_precision()],
    )

Multiple devices
----------------

Set ``devices`` to a count to train with DDP, one process per device. A device is
a logical NeuronCore, not a whole chip: a Trn2 chip exposes four by default. Run the
script as usual (``python train.py``) or under ``torchrun``. ``auto`` uses every
visible device; restrict them with ``NEURON_RT_VISIBLE_CORES``. Only DDP is
supported (``strategy`` unset, ``auto`` or ``ddp*``).

Notes
-----

- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, so an existing GPU config runs unchanged.
- **Performance:** every new tensor shape is compiled on first use, so keep
  batch shapes fixed (``drop_last=True``) and expect slow first steps.
- **Testing:** hardware tests carry the ``neuron`` marker and are skipped unless
  a device is available: ``pytest stable_pretraining/tests -m neuron``.
