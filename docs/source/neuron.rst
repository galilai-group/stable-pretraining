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
- **``all_gather`` returns wrong values when 8 ranks sit on two chips that are
  not directly linked.** On a trn2.48xlarge, 8 ranks on cores 44–51 (devices 11
  and 12, which ``neuron-ls`` does not list as connected) got wrong
  ``all_gather`` results while ``all_reduce`` and ``broadcast`` were right, and
  DDP setup failed with "DDP expects same model across all ranks". The same
  happened on all 7 unlinked pairs tried; all 20 linked pairs were correct, and
  so were 2, 4, 16, 32 and 64 ranks. When restricting
  ``NEURON_RT_VISIBLE_CORES`` to 8 cores, pick two connected devices; the
  default order (cores 0–7) does.
- **Narrow depthwise convolutions can return a wrong weight gradient**, eager
  or compiled, with no error: ``Conv2d(8, 8, 5, padding=2, groups=8)`` on a
  24×24 map is 42% off at batch 16. We saw it with 3 to 24 channels on maps of
  14 to 31 pixels, and a few neighbouring shapes stop with a compiler error in
  the backward pass instead (``NCC_IBCG901``, ``F139``). Ordinary convolutions
  and depthwise convolutions with 32 channels or more were correct, as were
  timm's ``mobilenetv3_small_100``, ``efficientnet_b0`` and ``convnext_atto``
  at 224 pixels. Check a custom backbone with narrow depthwise layers against
  CPU before training it.
- **``torch.compile`` cannot lower antialiased bicubic interpolation**
  (``F.interpolate(..., mode="bicubic", antialias=True)``), which timm uses to
  resize ViT position embeddings for multi-crop views, so compiled LeJEPA and
  SwAV with ViT backbones fail; eager mode runs them.
- **``torch.compile`` cannot lower ``torch.linalg.qr``**, which ``LambdaJEPA``'s
  SACReg loss uses, so compiled LambdaJEPA fails ("failed to legalize operation
  'torch.aten.linalg_qr'"); eager mode runs it.

``torch.compile``
-----------------

Eager mode is the supported path: every method runs in it. Compiling a module
(``module.compile(backend="neuron", dynamic=False)``) is optional and covers
part of the library. With ``torch-neuronx`` 2.14.3, one training step was
compared with CPU (same weights, inputs and random draws) and 30 steps with
eager mode:

- **Compile and match (38 methods):** BEiT, BYOL, CMAE, CPLearn, CrossMAE,
  Data2Vec, DIET, DINO, DINOv2, DINOv3, FroSSL, iBOT, iGPT, IJEPA, LeVLJEPA,
  LpJEPA, MaskFeat, MEC, MIMRefiner, MoCov2, MoCov3, MSN, NEPA, PMSN, PolyView,
  ReSA, RotNet, SALT, SFRIK, SimMIM, SimSiam, SpectralCL, SSLEY, SubJEPA, TiCO,
  TWIST, VICReg and VICRegL (VICRegL in fp32 only: its patch matching fails at
  run time under ``bf16-mixed``).
- **Compiles with a wrong result: DirectCLR** (ViT-Tiny, ``subspace_dim=64``).
  The loss is 4% and the gradient 49% off, with no error. The cause is a
  ``torch-neuronx`` miscompilation of a ViT applied to two views when exactly 64
  leading embedding dimensions are kept; 63 or 65 compile correctly. Before a
  long compiled run of a new model, compare one compiled step with eager mode.
- **Compile, not compared exactly:** MSF (its nearest-neighbour selection
  amplifies rounding on CPU as well), PCL and SCE (zero loss in the test
  set-up) and JEM (noise drawn inside the graph).
- **Do not compile:** SimCLR, NNCLR, DCL, HCL, ADNCE, BayesNCL, FlatNCE and
  RINCE (compiler error ``NCC_IBCG901`` in the NT-Xent loss at batch 4; at
  batch 128 NNCLR compiles and matches, SimCLR still fails); BarlowTwins, VIbCReg, SimCo, All4One and SimDINOv2 (gradient of
  ``diagonal``); W-MSE and DirectPred (``eigh``), MMCR (``svdvals``), LambdaJEPA
  (``qr``), AlignUniform (``pdist``); SwAV, LeJEPA and VISReg (antialiased
  bicubic resize); DenseCL, PIRL and ReSSL (``randperm`` inside the graph);
  MAE, CorInfoMax, CMC, LFR and LocalDIM.
- **Random draws inside a compiled graph** (masks, noise) come from the
  device's generator: the distribution is right, but the values are not the
  ones CPU draws from the same seed, and for IJEPA, SALT and JEM not the ones
  an eager run on the device draws either.
