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

``torch-neuronx`` collectives span 2, 4, 8, 16 or a multiple of 32 processes; other
counts (for example 12) fail at the first barrier, and spt warns about them. A
single device runs without a process group, so train it with ``devices=1`` rather
than ``torchrun --nproc_per_node=1``, where collectives fail with "unsupported
world size 1".

Notes
-----

- **Precision:** use ``bf16-mixed``. ``16-mixed`` is switched to ``bf16-mixed``
  with a warning, so an existing GPU config runs unchanged.
- **Performance:** every new tensor shape is compiled on first use, so keep
  batch shapes fixed (``drop_last=True``) and expect slow first steps.
- **Testing:** hardware tests carry the ``neuron`` marker and are skipped unless
  a device is available: ``pytest stable_pretraining/tests -m neuron``.

Known ``torch-neuronx`` issues
------------------------------

Found on Trn2 with ``torch-neuronx`` 2.14.3 and handled or flagged here:

- **BatchNorm running statistics are not updated in eager mode.** Training is
  unaffected (it uses batch statistics), but evaluation, kNN/probe metrics and
  checkpoints would keep the initial values. The Neuron strategies detect this
  on the device and update the statistics of every BatchNorm layer
  (``SyncBatchNorm`` across ranks) after each training forward; nothing is added
  once the device does it itself. Under ``torch.compile`` the device updates
  them, except for ``momentum=None`` (cumulative average), which stays wrong.
  ``InstanceNorm`` with ``track_running_stats=True`` is not covered.
- **A seed set before the device is initialized is lost.** The strategies set
  the on-device seed again once the model is on the device, so
  ``seed_everything`` runs repeat. In plain PyTorch, touch the device before
  calling ``torch.manual_seed``.
- **Explicit device generators are rejected**
  (``torch.Generator(device="neuron")``); draw on CPU and move the tensor, as
  ``LeJEPA``, ``LambdaJEPA``, ``LpJEPA``, ``LeVLJEPA``, ``SubJEPA`` and
  ``StreamingTopKEigen`` do.
- **``all_gather`` can return wrong values across chips that are not directly
  linked.** On a trn2.48xlarge, 8 ranks on cores 44–51 (devices 11 and 12, which
  ``neuron-ls`` does not list as connected) got wrong ``all_gather`` results while
  ``all_reduce`` and ``broadcast`` were right, and DDP setup failed with "DDP
  expects same model across all ranks". Cores 48–55 (connected devices 12 and 13)
  were correct. When restricting ``NEURON_RT_VISIBLE_CORES``, pick cores on
  connected devices; the default order (cores 0–7 for 8 devices) does.
- **Compiler errors on some convolution shapes**, e.g. ConvMixer's backward
  (``NCC_IBIR549``) and a 3×3 depthwise convolution on a 16×16 map with 16
  channels (``NCC_IBCG901``). Other shapes of the same layers compile.
- **``torch.compile`` cannot lower antialiased bicubic interpolation**
  (``F.interpolate(..., mode="bicubic", antialias=True)``), which timm uses to
  resize ViT position embeddings for multi-crop views, so compiled LeJEPA and
  SwAV with ViT backbones fail; eager mode runs them.
- **``torch.compile`` cannot lower ``torch.linalg.qr``**, which ``LambdaJEPA``'s
  SACReg loss uses, so compiled LambdaJEPA fails ("failed to legalize operation
  'torch.aten.linalg_qr'"); eager mode runs it.
