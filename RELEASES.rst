
Unreleased
----------

**SPT Web**

- Refresh charts and run comparisons, distinguish duplicate names with run IDs,
  and remember the collapsible sidebar layout. Fix scrolling so every run in
  a long sidebar is reachable.

**Packaging**

- uv project support: ``requires-python = ">=3.11"`` (the version CI tests), a
  committed ``uv.lock``, a ``dev`` dependency group (``uv sync`` gives the full
  dev environment) and ``.python-version``. CI installs with ``uv sync --locked``; the pins from
  ``requirements-ci.txt`` moved to ``[tool.uv] constraint-dependencies``, so
  unit tests now run against the locked versions too. ``pip install -e ".[dev]"``
  is unchanged.

**Training speed**

- Speedups are now automatic, for the settings that you leave out. Turn them all off
  with ``spt.set(auto_speedup=False)`` or ``SPT_AUTO_SPEEDUP=0``:

  - ``DataModule`` chooses the number of data workers and pins memory, also for
    ready-made ``DataLoader`` objects. ``num_workers=0`` is respected. With workers, a
    seeded run draws other augmentations and shuffles than without. Data stays in the
    training process, with a warning, if the dataset holds open files or other
    objects that workers cannot share, or if a test sample fails to load in a worker.
    With several GPUs, workers get back the CPUs that NCCL can take from the training
    process (8 of 24 were left in one test).
  - ``Manager`` compiles the repeated blocks of the model, or whole convnets, on CUDA
    (``Manager(compile=False)`` for one run). It is skipped for sharded strategies
    and for runs known to be shorter than 500 steps. If ``torch.compile`` fails, the
    blocks run uncompiled and one warning says why; GPU transforms do the same.
  - The slow end of an augmentation pipeline (jitter, grayscale, blur, solarize, flips,
    normalization) runs on the GPU. Data workers still draw every random choice, so
    the recipe does not change. This is compared with the CPU version on a few of
    your samples first (at most 0.02 apart on average, for pixels in [0, 1]).
    Pipelines with custom transforms at the end, your own ``collate_fn`` or transfer
    hooks stay in the workers.
  - ``Manager`` trains in ``bf16-mixed`` on CUDA when the ``Trainer`` was given no
    ``precision``, and goes back to float32, with a warning, if the model does not
    support it. It also turns on what ``make_it_fast()`` does.
  - ``Manager`` lets float32 matrix products use TF32 on CUDA, as convolutions already do
    in PyTorch, unless you changed ``torch.set_float32_matmul_precision``.
  - A ``Speed`` section in the log lists what was chosen, and the reason.

- Planning with ``LeWM`` is faster (2 times on a T4, 1.5 times on an A100), with the same
  costs up to rounding. The predictor attends to many short windows at once, as PyTorch's
  GPU kernels compute at least 64 x 64 scores for each. ``get_cost`` keeps the image
  embeddings in ``info_dict``, so pass a new dict for new images.

- New callback ``MFUMonitor``: logs model FLOPs utilization, samples/s, step time and
  how often the GPU runs out of work, and warns whether data, Python or the network is
  the cause. FLOPs are counted once; after that it never waits for the GPU.

  - ``perf/mfu_pct`` follows the definition of the PaLM paper: online probes and
    recomputed work (activation checkpointing, FlashAttention's backward pass) are left
    out. ``perf/mfu_with_probes_pct`` and ``perf/hfu_pct`` include them.
  - ``perf/tfu_pct`` is the utilization that the GPU itself measures, for every kernel
    and precision (NVIDIA Hopper and later). The log warns if it contradicts the MFU.
  - FP8 matrix products count against the FP8 peak. FlexAttention, for which PyTorch's
    counter raises an error, counts without the blocks that its mask skips, and the
    ``flash-attn`` package is counted too. Kernels that cannot be counted are named.
  - The peak is that of the exact GPU: SXM, PCIe and NVL variants, MIG slices, and an
    estimate for NVIDIA GPUs that are not in the table.
  - ``perf/comm_wait_pct`` is the time spent waiting for gradients from other GPUs. The log
    also shows the PCIe, NVLink and InfiniBand links, and warns about a PCIe slot with
    missing lanes, a lowered power limit, or nodes without InfiniBand or RoCE.

- New ``utils.flops.TrainingFlopCounter``: FLOPs of a training step, split into model,
  probes and recomputed work, and by precision.
- ``benchmarks/mfu_bound.py`` compares any training script with a bare PyTorch loop on the
  same model, batch and optimizer.
- ``global_step`` and ``current_epoch`` in the samples now advance in data workers too;
  they used to keep the value from the start of the workers.
- ``LARS`` and the ``TeacherStudentWrapper`` EMA update all parameters together,
  and ``GPURandomResizedCrop`` crops a whole batch at once instead of looping over
  the images. ``GPUGaussianBlur`` is two matrix products, and ``GPUCompose``
  compiles the crop, the blur and the color jitter. Same results up to float rounding.
- GPU transforms draw their random parameters on one CPU thread and send them to the
  GPU without waiting. Drawing them could stall training for 100 ms per step when
  the data workers kept all cores busy. A given seed therefore gives other
  augmentations than before.
- ``GPURandomResizedCrop`` now resizes like ``torchvision``. Kornia aligns the corners
  and does not antialias.
- ``GPUColorJitter`` draws one order of brightness, contrast, saturation and hue per
  image, like ``torchvision``, instead of one per batch.
- Two-view methods call the backbone once for all views when that cannot change the
  result (no batch normalization, forward hook or custom layer).
- ``DINOv2``, ``DINOv3`` and ``iBOT`` run the patch head on the masked patches only, the
  ones that the loss uses. Same loss up to float rounding with the built-in heads.
- ``transforms.GaussianBlur`` blurs rows then columns for kernels of 7 and more
  (8 times faster for a 23x23 kernel; pixels differ by at most 1/255).
- ``OnlineProbe``, ``OnlineQueue``, ``HardwareMonitor``, ``TeacherStudentCallback``,
  the queues and the learning rate log no longer make the CPU wait for the GPU at
  every step. ``HardwareMonitor`` now logs only on the steps that Lightning sends to
  the loggers.
- New GPU transform ``GPUToFloat``, to send uint8 batches to the GPU.
- ``spt.set(default_callbacks={"hardware_monitor": False})`` works; the key used
  to be rejected.
- The benchmarks and the supervised example leave the data workers to spt, train in
  ``bf16-mixed`` and log their MFU.

**TPU support (experimental)**

- ``accelerator: tpu`` in a trainer config now runs on Google TPUs through
  ``torch_tpu``: ``Manager`` swaps in
  ``stable_pretraining.utils.tpu.TPUAccelerator`` with a TPU strategy and
  ``bf16-mixed`` autocast. New ``tpu`` extra, ``tpu`` pytest marker and
  ``docs/source/tpu.rst``.
- ``devices: N`` trains over every chip of a multi-chip host with DDP
  (``stable_pretraining.utils.tpu.TPUDDPStrategy``), one process per chip.
  Start it with ``torchrun``, or with plain ``python``: ``Manager`` then
  launches the workers itself the way ``torch_tpu`` documents
  (``set_tpu_launch_env`` + ``elastic_launch``).
- ``Manager`` no longer fails on a struct-mode (Hydra) trainer config, which
  ``spt run`` hands over for ``accelerator: tpu``.
- On a TPU, ``ToDevice`` and ``GPUCompose(compile=True)`` now target the chip,
  ``make_it_fast()`` keeps the default matmul precision, ``compile=True``
  uses ``backend="tpu"``, ``DeviceStatsMonitor`` reports chip memory, and
  compiled programs are cached in ``<cache_dir>/torch_tpu_cache``.
  ``docs/source/tpu.rst`` lists the known ``torch_tpu`` limitations.

**New method**

- ``PMSN`` (Prior Matching for Siamese Networks): extends ``MSN`` by replacing
  its uniform-prior mean-entropy regulariser with a KL-divergence term against
  an arbitrary prior distribution over prototypes (power-law by default,
  ``"uniform"``, or a custom tensor), per Assran et al., "The Hidden Uniform
  Cluster Prior in Self-Supervised Learning" (ICLR 2023). Registered in
  ``stable_pretraining.methods`` and ``METHODS.md``.
- ``VISReg``: multi-view invariance combined with a sliced-Wasserstein
  goodness-of-fit regulariser (center + scale + sliced inverse-CDF/quantile
  terms) that pushes embeddings toward an isotropic standard Gaussian — a
  drop-in alternative to ``LeJEPA``'s Epps-Pulley SIGReg. The loss is a convex
  mix ``(1 - lamb) * invariance + lamb * visreg``. Registered in
  ``stable_pretraining.methods`` and ``METHODS.md``, with an Imagenette
  ViT-S/16 benchmark under ``benchmarks/imagenet10/visreg-vit-small.py``.
- ``DirectPred``: BYOL whose linear predictor is not trained but set in
  closed form from a running correlation estimate of the online projections
  (shared eigenvectors, square-root eigenvalues plus a small boost), per Tian,
  Chen and Ganguli, "Understanding self-supervised learning dynamics without
  contrastive pairs" (ICML 2021). Adds ``stable_pretraining.backbone.DirectPredictor``
  (statistics and weight kept as buffers, so they are checkpointed), the
  ``directpred`` forward function, and the ``DirectPred`` method class (also
  ``stable_pretraining.DirectPred``; it trains directly with ``Manager``), with a
  CIFAR-10 ResNet-18 benchmark under ``benchmarks/cifar10/directpred-resnet18.py``.
  Registered in ``stable_pretraining.methods`` and ``METHODS.md``.
- ``ADNCE``: adaptive negative weighting for contrastive learning, following
  Wu et al., "Understanding Contrastive Learning via Distributionally Robust
  Optimization" (NeurIPS 2023). Adds ``ADNCELoss``, a composable ``adnce`` forward
  function, an ``ADNCE`` method class, and a CIFAR-10/CIFAR-100 benchmark
  with a matched SimCLR baseline and held-out frozen-feature evaluation. The
  loss uses stable logarithmic calculations and gradient-preserving distributed
  gathering while retaining the authors' image-loss stop-gradient convention.
- ``AlignUniform``: two-view self-supervised learning that directly optimizes
  positive-pair alignment and embedding uniformity on L2-normalized
  projections, per Wang and Isola (ICML 2020). Includes a CIFAR-10 ResNet-18
  benchmark using the same training setup as SimCLR.
- ``All4One``: neighbour, centroid, and feature contrast with parameter-only
  momentum teachers and a shared neighbour-attention encoder. Includes a
  composable forward, reusable loss and queue components, pretraining and
  frozen linear evaluation examples. ``TeacherStudentWrapper`` gains
  keyword-only ``update_buffers`` (parameter-only EMA) and ``ema_schedule``
  (``"epoch"`` default, or per-optimizer-step cosine in
  ``TeacherStudentCallback``); defaults keep the previous behaviour.
- ``BayesNCL``: nonnegative contrastive learning with learned binary gates
  and Bernoulli KL regularization. Includes a two-view method class,
  composable forward function, and ``BayesNCLLoss``.
- ``CAPI``: masked cluster prediction (Darcet et al., 2025) with position-wise distributed
  balancing, coordinate-preserving RoPE, a cross-attention predictor, disjoint
  optimization and checkpointed successful-step EMA. Includes reference
  configuration, numerical fixtures and a reduced-scale evaluation campaign.
- ``CMC`` (Contrastive Multiview Coding): contrasts the L (luminance) and ab
  (chrominance) channels of CIE Lab color space as two views of the same
  image, using two encoders (1-channel L and 2-channel ab) and ``CLIPLoss`` for the
  bidirectional InfoNCE objective between views, per Tian et al., "Contrastive
  Multiview Coding" (ECCV 2020). New ``RGBToLabViews`` transform
  (``stable_pretraining.data.transforms``) and ``cmc`` forward function
  (``stable_pretraining/forward.py``), with an optional per-rank FIFO memory
  bank (``queue_l``/``queue_ab``, following ``PIRL``'s ``UnsortedQueue``
  usage) for extra negatives beyond the in-batch/cross-GPU ones. The ``CMC``
  method class (``stable_pretraining.methods.cmc``) takes
  ``model(l_view, ab_view)`` and returns a ``CMCOutput``; a batch dict
  delegates to the ``cmc`` forward function, so it trains through
  ``spt.Manager``/``Trainer.fit`` like the other method classes. Registered
  in ``stable_pretraining.methods``, ``METHODS.md``, and the top-level
  ``spt.CMC`` namespace (including the ``.pyi`` stub), with a CIFAR-10
  ResNet-18 benchmark under ``benchmarks/cifar10/cmc-resnet18.py``.
- ``CorInfoMax``: combines agreement between augmented views with running
  covariance log-determinants to discourage dimensional collapse, per Ozsoy
  et al., "Self-Supervised Learning with an Information Maximization Criterion"
  (NeurIPS 2022). Includes the ``spt.CorInfoMax`` method, composable
  ``corinfomax`` forward function, and ``CorInfoMaxLoss`` with checkpointed
  running statistics. Adds a CIFAR-10 pretraining and frozen linear evaluation
  recipe in ``benchmarks/cifar10/corinfomax-resnet18.py``, focused unit tests, and API
  documentation.
- ``COSTAR`` (Counterfactual Self-Supervised Transformer): self-supervised
  pretraining for longitudinal histories, combining causal temporal and
  feature-wise attention with contrastive learning of full histories and their
  covariate, treatment and outcome components, per Meng et al., "COSTAR: Improved
  Temporal Counterfactual Estimation with Self-Supervised Learning"
  (arXiv:2311.00886). Registered in ``stable_pretraining.methods`` and
  ``METHODS.md``.
- ``CPLearn`` (Collapse-Proof Non-Contrastive SSL, Sansone et al., ICML 2025):
  a linear + batch-norm + tanh projector matched against a frozen dictionary of
  random +/-1 codes, trained with a cross-entropy invariance term plus a
  uniform-prior matching term. No stop-gradient, momentum encoder or predictor.
  Adds the ``CPLearn`` method class, ``CPLearnProjector``, ``CPLearnLoss``
  (with ``terms()`` returning the invariance and prior terms for logging) and
  the ``forward.cplearn`` forward function. Defaults follow the official code;
  the points where the paper is ambiguous or differs from it (epsilon, tanh vs.
  L2 scaling, reverse-KL vs. cross-entropy prior, symmetrization, multi-GPU
  batch mean) are exposed as options and documented in the docstrings.
  Registered in ``stable_pretraining.methods``, at the top level as
  ``spt.CPLearn`` and in ``METHODS.md``, with a CIFAR-10 ResNet-18 benchmark
  under ``benchmarks/cifar10/cplearn-resnet18.py``.
- ``DCL`` (Decoupled Contrastive Learning): contrastive learning with positive
  pairs excluded from the loss denominator, per Yeh et al., "Decoupled
  Contrastive Learning" (ECCV 2022). Includes ``DCLLoss``, the ``dcl`` forward
  function, and a method class supporting tensor and batch-dictionary calls.
  Registered in ``stable_pretraining.methods`` and ``METHODS.md``, with a
  matched CIFAR-10 ResNet-18 comparison against SimCLR under
  ``benchmarks/cifar10/dcl-resnet18.py``.
- ``DenseCL`` (Dense Contrastive Learning): MoCo-style global contrastive
  loss combined with a dense, per-location contrastive loss between
  best-matching spatial features of two views, per Wang et al., "Dense
  Contrastive Learning for Self-Supervised Visual Pre-Training" (CVPR 2021).
  The key encoder is a momentum (EMA) copy of the backbone and both
  projection heads, and negatives come from queues of past keys that are
  all-gathered across GPUs under DDP. Adds the ``DenseCL`` method class, the
  ``densecl`` forward function and ``DenseCLLoss``, registered in
  ``stable_pretraining.methods``, ``stable_pretraining.forward``,
  ``stable_pretraining.losses`` and ``METHODS.md``, with a CIFAR-10 ResNet-18
  benchmark under ``benchmarks/cifar10/densecl-resnet18.py``.
- ``DIET`` (Datum Index as Target): learns a representation by predicting each
  sample's stable dataset index with a bias-free linear classifier under a
  label-smoothed cross-entropy loss (Balestriero, 2023).
  Registered in ``stable_pretraining.methods`` and ``METHODS.md`` with a
  runnable CIFAR-100 ResNet-18 benchmark under
  ``benchmarks/cifar100/diet-resnet18.py`` with online linear-probe, k-NN, and
  RankMe evaluation.
- ``DirectCLR``: symmetric cross-view InfoNCE (the existing ``CLIPLoss``)
  on a fixed leading subvector of the encoder output, with no trainable
  projector, per Jing, Vincent, LeCun and Tian, "Understanding Dimensional
  Collapse in Contrastive Self-supervised Learning" (ICLR 2022). Adds the
  ``directclr`` forward function and the ``DirectCLR`` method class (also
  ``stable_pretraining.DirectCLR``; it trains directly with ``Manager``), with
  a ResNet-50 ImageNet-100 benchmark under ``benchmarks/imagenet100/directclr.py``.
  Registered in ``stable_pretraining.methods`` and ``METHODS.md``.
- ``EquiMod``: adds an equivariance module to SimCLR, per Devillers &
  Lefort, "EquiMod: An Equivariance Module to Improve Self-Supervised Learning"
  (ICLR 2023). A second projector and an augmentation-conditioned predictor map
  the embedding of the un-augmented image to the embedding of each augmented
  view, trained with a second NT-Xent loss. The heads live in a reusable
  ``EquivarianceModule`` whose ``augmentation_params`` assembles the parameter
  vector from the records the transforms already write into each view. The
  ``forward.equimod`` forward function takes three views (``[un-augmented,
  augmented, augmented]``). ``EquiMod`` follows the method-class API: tensors
  in, ``EquiModOutput`` out, and a batch dict with a stage runs
  ``forward.equimod``, so it trains through ``Manager`` as is.
  Comes with unit, CPU Manager training/requeue-resume (regression) and
  two-process DDP (distributed) tests. Registered in
  ``stable_pretraining.methods`` and ``METHODS.md``, with a CIFAR-10 ResNet-18
  benchmark under ``benchmarks/cifar10/equimod-resnet18.py`` (800 epochs,
  official recipe: 92.46% online linear top-1 vs 91.53% for the paired SimCLR
  baseline).
- ``FlatNCE``: SimCLR-style two-view contrastive learning with the FlatNCE
  negative-only, self-normalized objective (Chen et al., 2021); adds ``FlatNCELoss``,
  ``forward.flatnce`` and a CIFAR-10 benchmark
  (`PR #494 <https://github.com/galilai-group/stable-pretraining/pull/494>`_).
- ``FLIP``: image-text contrastive learning with image patches removed before
  transformer attention. Provides ``spt.FLIP`` and ``spt.forward.flip``, reuses
  ``MaskedEncoder`` and ``CLIPLoss``, and accepts an independent text encoder.
  Includes a reduced-scale COCO 2017 training/retrieval example and masking,
  gradient, checkpoint, and distributed tests.
- ``FroSSL`` (Skean et al., ECCV 2024): multiview joint-embedding learning
  with a trace-normalized Gram Frobenius regularizer and mean-view invariance.
  Includes ``FroSSLLoss``, the dictionary-based ``forward.frossl`` function,
  a pre-wired ``FroSSL`` module, tests for checkpoint resume and two-process
  CPU DDP, and a CIFAR-10/ResNet-18 benchmark with an online probe and
  training-curve plotter.
  The loss follows the authors' released multiview
  normalization, which does not mean-center projections.
- ``HCL`` (Contrastive Learning with Hard Negative Samples): SimCLR-style
  contrastive learning that reweights negatives toward hard negatives
  (``beta``) and applies the debiasing correction of Debiased Contrastive
  Learning (``tau_plus``), per Robinson et al., ICLR 2021. ``HCLLoss``
  (``stable_pretraining.losses``) matches the official implementation, is
  numerically stable at low temperatures, gathers negatives across ranks like
  ``NTXEntLoss`` (both now share the same gather / positive-index / self-mask
  helper), and is a drop-in ``simclr_loss`` for ``forward.simclr``
  (``beta=0, tau_plus=0`` recovers NT-Xent exactly). The ``HCL`` method class
  runs ``forward.simclr`` and trains directly with ``Manager``; it is exported
  from ``stable_pretraining`` and ``stable_pretraining.methods`` and listed in
  ``METHODS.md``. ``benchmarks/stl10/hcl-resnet50.py`` reproduces the paper's
  STL-10 result (87.38% vs. 87.44% reported, ResNet-50, 400 epochs).
- ``IWM`` (Image World Models): builds on I-JEPA so the predictor learns to
  apply photometric transformations in latent space, predicting a target view
  from a masked, corrupted source view conditioned on the action between them,
  per Garrido et al., "Learning and Leveraging World Models in Visual
  Representation Learning" (2024). Adds the ``IWMAction`` transform, which
  encodes that action from the parameters recorded by the augmentations, and a
  ``query_cond_net`` option on ``FlexibleTransformer`` to condition query
  tokens on a per-sample vector. Registered in ``stable_pretraining.methods``
  and ``METHODS.md``, with an Imagenette ViT-S/16 benchmark under
  ``benchmarks/imagenet10/iwm-vit-small.py``.
- ``JEM`` (Seitzer et al., "Scalable Patch-Level Self-Supervised Learning",
  2026): a student ViT without class token is aligned with an EMA teacher on
  the patches two views share, at several depths, through categorical
  distributions; an entropy term over the batch and a term on patch-to-patch
  similarities prevent collapse, with no centering, Sinkhorn-Knopp or KoLeo.
  Adds the ``jem`` forward function, ``JEMLoss``, the ``AlignedMultiCrop``
  transform that cuts all views on one patch grid, and an Imagenette ViT-S/16
  benchmark under ``benchmarks/imagenet10/jem-vit-small.py``.
- ``LambdaJEPA`` (λ-JEPA): multi-view invariance (to an EMA target, or
  between view pairs) combined with ``SACRegLoss``, a sliced Gaussian moment
  regulariser (KL of the batch mean and covariance to a standard normal on a
  random orthonormal slice) applied to the per-image view centers of both the
  projections and the backbone embeddings, per Demirel et al., "λ-JEPA:
  Spectral Anti-Collapse Regularization for Self-Supervised Learning" (2026).
  ``SACRegLoss`` is in ``stable_pretraining.losses`` and the composable form is
  ``stable_pretraining.forward.lambda_jepa``. Registered in
  ``stable_pretraining.methods`` (also exported as ``spt.LambdaJEPA``) and
  ``METHODS.md``, with an ImageNet-100 ViT-S/16 benchmark under
  ``benchmarks/imagenet100/lambdajepa-vit-small.py`` and an ImageNet-1k ViT-B/16
  benchmark under ``benchmarks/imagenet1k/lambdajepa-vit-base.py``.
- ``LeHami`` (Yalovetzky, Balestriero & LeCun, 2026): a JEPA world model whose
  predictor is an action-conditioned separable Hamiltonian ``K(p) + V(q, u)``
  integrated with an exactly symplectic leapfrog step, so rollouts preserve
  latent phase-space volume. Positions come from the encoder and momenta from
  Savitzky-Golay stencils on the latent trajectory; training unrolls the flow
  on its own predictions with SIGReg on the latents. Also exposes the reusable
  ``SeparableHamiltonianFlow`` and the ``centered_momentum`` /
  ``causal_momentum`` stencils, the ``forward.lehami`` forward function and
  ``losses.LeHamiLoss``. ``LeHami(video, action)`` returns a ``LeHamiOutput``
  and single frames give embeddings; ``LeHami(batch, stage=...)`` runs
  ``forward.lehami`` under ``spt.Manager``. ``LeHami.rollout`` predicts the
  frames after the context, or before it with ``backward=True``, with
  ``substeps`` leapfrog steps per frame. Exported as ``spt.LeHami`` and
  registered in ``METHODS.md``.
- ``LeVLJEPA``: adds bidirectional vision-language prediction with
  stop-gradient targets and per-modality SIGReg. Supports custom image and
  text encoders and includes a Flickr8k training example with a CLIP control
  and an ADE20K frozen-feature segmentation example. Paired CC12M benchmark
  recipes cover segmentation, classification and image-text retrieval.
- ``LeWM`` (LeWorldModel, Maes et al., 2026): an action-conditioned JEPA
  world model trained end-to-end from pixels with a latent prediction loss and
  SIGReg, with an autoregressive AdaLN-zero predictor. Exposed as
  ``spt.LeWM``, ``spt.forward.lewm`` and ``spt.losses.LeWMLoss``, with an
  OGBench Cube benchmark. Registered in ``stable_pretraining.methods`` and
  ``METHODS.md``.
- ``LFR`` (Learning From Randomness): learns from a single unaugmented view by
  predicting frozen random projections with per-projector heads, the new
  sample-wise ``BatchwiseBarlowTwinsLoss`` (global negatives under DDP), and the
  paper's alternating encoder/predictor epochs. Includes Beta-initialized
  image projectors with weight dropout, DPP projector selection, a CIFAR-10
  benchmark with a same-seed random-init baseline, a multi-seed CPU digits
  example, and unit, regression and two-process DDP tests.
- ``LocalDIM`` (Local Deep InfoMax, Hjelm et al., ICLR 2019) with the
  Jensen-Shannon estimator: forward function ``stable_pretraining.forward.local_dim``,
  losses ``LocalDIMLoss`` and ``DIMPriorLoss`` (optional adversarial prior
  matching), and the encode-and-dot-product critic ``LocalGlobalCritic`` /
  ``DIMEmbedding`` in ``stable_pretraining.backbone``, and the pre-wired
  method class ``LocalDIM`` (``spt.LocalDIM``). Only the local
  objective is implemented (no global DIM). Registered in ``METHODS.md``, with
  a CIFAR10 pretraining and frozen-encoder evaluation script under
  ``benchmarks/cifar10/local-dim-dcgan.py``.
- ``LpJEPA`` (Rectified LpJEPA): two-view mean squared error and rectified
  distribution matching with ``RDMReg``. Includes a shared dictionary-based
  ``stable_pretraining.forward.lpjepa`` function and the ``spt.LpJEPA`` method
  class, with encoder features and rectified projections available for probing.
  Adds the ``Sparsity`` monitoring callback and a CIFAR-100 / ResNet-18 benchmark
  with three-seed results.
  See `PR #453 <https://github.com/galilai-group/stable-pretraining/pull/453>`_.
- ``MEC`` (Maximum Entropy Coding): BYOL-style student/EMA-teacher
  architecture trained to maximize the coding length ``log det(I + λC)`` of
  the cross-view correlation, estimated with a truncated Taylor series, per
  Liu et al., "Self-Supervised Learning via Maximum Entropy Coding" (NeurIPS
  2022). Includes ``MECLoss``, the ``mec`` forward function, and the
  reference ``1/λ`` warm-up. ``MECLoss(symmetric=True)`` adds an optional
  symmetrized cross-correlation that avoids a collapse of the paper's
  objective at small scale (observed on CIFAR-10). Registered in
  ``stable_pretraining.methods``, the top-level namespace, and ``METHODS.md``.
- ``MMCR``: maximum manifold capacity representations with an explicit
  ``[batch, views, features]`` loss, FP32-or-higher SVD, differentiable
  distributed gathering, dict-based forward function and method class.
  Includes numerical/gradient tests and a CIFAR-10/ResNet-18 benchmark with a
  frozen ridge-probe evaluation under ``benchmarks/cifar10/``.
- ``MSF`` (Mean Shift for Self-Supervised Learning): extends ``BYOL`` by pulling
  the student prediction toward the mean of the target's k nearest neighbours in
  a memory bank of past EMA-teacher embeddings, per Koohpayegani et al., "Mean
  Shift for Self-Supervised Learning" (ICCV 2021). As in the paper, the loss is
  asymmetric and only the target view's embedding is added to the memory bank
  before the neighbour search; under DDP the targets of all ranks are gathered
  before they are enqueued, so the bank is global.
  Adds ``spt.losses.MSFLoss`` and the ``stable_pretraining.forward.msf``
  forward function. Registered in ``stable_pretraining.methods``, the top-level
  namespace and ``METHODS.md``, with an Imagenette ViT-S/16 benchmark under
  ``benchmarks/imagenet10/msf-vit-small.py``.
- ``PCL`` (Prototypical Contrastive Learning): extends MoCo-style
  instance contrastive learning with an EM-style training procedure.
  Momentum-encoder representations are periodically clustered with PyTorch
  k-means at multiple resolutions, and a concentration-scaled ProtoNCE
  objective provides prototype-level supervision. Includes EMA
  teacher/student encoders, a negative-key queue, clustering warm-up,
  checkpointable clustering state, and CIFAR-10 training and k-NN
  evaluation scripts in ``benchmarks/cifar10/``. Available as
  ``stable_pretraining.PCL``. Based on Li et al., ICLR 2021.
- ``PointJEPA``: point-cloud self-supervised pretraining with a PointNet patch
  tokenizer, spatial masking, an EMA teacher, and a Transformer predictor, per
  Saito, Kudeshia and Poovvancheri, "Point-JEPA" (arXiv:2404.16432). Adds the
  ``point_jepa`` forward function, ``stable_pretraining.backbone.point_cloud``
  (``PointTokenizer``, ``PointSequencer``, ``PointJEPAMasking``,
  ``PointTokenTransformer``, ``farthest_point_indices``),
  ``stable_pretraining.data.PointCloudTransform``, optional ``context_pos`` /
  ``query_pos`` arguments to ``FlexibleTransformer.forward`` and
  ``download(backend=None)`` for uncached streaming downloads, with a ShapeNet55
  benchmark under ``benchmarks/shapenet55/point-jepa.py``. Registered in
  ``stable_pretraining.methods`` and ``METHODS.md``.
- ``PolyView`` (Poly-View Contrastive Learning): generalizes SimCLR from 2 to
  ``M`` views per sample, per Shidani et al., "Poly-View Contrastive Learning"
  (ICLR 2024). Adds the ``poly_view`` forward function and two losses:
  ``PVCLoss`` with ``aggregation="geometric"`` or ``"arithmetic"``, and
  ``SufficientStatisticsLoss``. All three reduce to ``NTXEntLoss`` with two
  views. Registered in ``stable_pretraining.methods`` and ``METHODS.md``.
- ``RC-aux``: adds a budget-conditioned reachability auxiliary objective for
  latent world models, with multi-horizon prediction, temporal positive and
  hard-negative pair construction, unit tests, documentation, and reproducible
  synthetic and offline Reacher experiments, following Li et al.,
  "Predictive but Not Plannable: RC-aux for Latent World Models" (NeurIPS 2026).
- ``ReSA`` (Representation Self-Assignment): contrastive learning whose targets
  are soft labels built by Sinkhorn-Knopp from the encoder's own
  student-teacher similarities, per Weng et al., "Clustering Properties of
  Self-Supervised Learning" (ICML 2025). Adds ``ReSALoss``, the ``resa``
  forward function and the ``ReSA`` method class, registered in
  ``stable_pretraining``, ``stable_pretraining.methods`` and ``METHODS.md``,
  with ResNet-18 benchmarks under ``benchmarks/cifar10/resa-resnet18.py`` and
  ``benchmarks/cifar100/resa-resnet18.py`` and the paper's evaluation in
  ``benchmarks/cifar10/resa-resnet18-eval.py``.
- ``ReSSL`` (Relational Self-Supervised Learning): student-teacher self-supervised
  learning that matches relational similarity distributions over a queue of
  teacher embeddings using weak teacher and strong student augmentations.
  Implements temperature-scaled relational cross-entropy, parameter-only EMA
  teacher updates, SplitBatchNorm, and DDP-compatible queue synchronization,
  per Zheng et al., "ReSSL: Relational Self-Supervised Learning with Weak
  Augmentation" (NeurIPS 2021). Registered in ``stable_pretraining.methods``
  and ``METHODS.md``, with a CIFAR-10 ResNet-18 benchmark under
  ``benchmarks/cifar10/ressl-resnet18.py``.
- ``RINCE`` (Robust InfoNCE): a contrastive learning method designed
  to improve robustness to noisy positive views. Reuses the SimCLR
  architecture with the RINCE objective from Chuang et al.,
  "Robust Contrastive Learning Against Noisy Views" (2022).
  Includes loss and method classes, unit tests, and a CIFAR-10 benchmark
  under ``benchmarks/cifar10/rince-resnet18.py``. Registered in
  ``stable_pretraining.methods`` and ``METHODS.md``.
- ``RotNet`` (Gidaris et al., "Unsupervised Representation Learning by
  Predicting Image Rotations", ICLR 2018): classifies which of four rotations
  was applied to each image. Adds ``forward.rotnet``, the ``RotNet`` method
  class (which also trains directly under ``Manager`` from batch dicts), and
  the paper's ``NetworkInNetwork`` backbone. CIFAR-10 pretraining and
  frozen-feature evaluation scripts reproducing the official configs are under
  ``benchmarks/cifar10/rotnet-nin.py`` and ``rotnet-nin-eval.py``.
- ``SCE`` (Similarity Contrastive Estimation): combines instance
  discrimination with relational similarity targets from a momentum teacher.
  Includes ``SCELoss``, a student-teacher encoder, an automatically updated
  embedding queue, a reusable ``sce`` forward function, unit and integration
  tests, and usage documentation.
  Registered in ``stable_pretraining.methods`` and ``METHODS.md``
  (PR #485).
- ``SFRIK``: two-view self-supervised learning with rotation-invariant kernels
  (Zheng et al., ICLR 2023), with a CIFAR-10 benchmark and usage documentation.
- ``SigLIP``: language-image pretraining with a pairwise sigmoid loss instead
  of CLIP's batch softmax, per Zhai et al., "Sigmoid Loss for Language Image
  Pre-Training" (ICCV 2023). Adds ``SigLIPLoss`` (learnable logit scale and
  bias; under DDP, scores local images against texts gathered from all ranks),
  the ``siglip`` forward function, and the ``SigLIP`` method class, which
  builds Hugging Face SigLIP towers (random init or ``pretrained=True``,
  loading the checkpoint's logit scale and bias) or wraps custom
  vision/text encoders. Registered in ``stable_pretraining.methods``, the
  top-level namespace, and ``METHODS.md``, with a Flickr30k retrieval
  benchmark under ``benchmarks/flickr30k/siglip-vitb.py`` (results in
  ``benchmarks/flickr30k/RESULTS.md``).
- ``SimCo``: adds a symmetric cross-view contrastive loss with detached
  dual-temperature weighting, a composable forward function and a method class.
  The CIFAR-10/100 benchmark uses global negatives across DDP ranks.
- ``SimDINOv2``: simple self-distillation without prototypes or clustering
  (cosine compression + Gaussian coding-rate expansion + masked patch cosine similarity),
  per Wu et al., "Simplifying DINO via Coding Rate Regularization"
  (arXiv:2502.10385). Registered in ``stable_pretraining.methods``, ``stable_pretraining.losses``,
  ``stable_pretraining.forward`` (``forward.simdinov2``) and ``METHODS.md``, with an
  Imagenette ViT-S/16 benchmark under
  ``benchmarks/imagenet10/simdinov2-vit-small.py``.
- ``SpectralCL`` (Spectral Contrastive Learning): contrastive learning with the
  spectral contrastive loss, ``-2 E[z . z+] + E[(z . z-)^2]``, per HaoChen et al.,
  "Provable Guarantees for Self-Supervised Deep Learning with Spectral
  Contrastive Loss" (NeurIPS 2021). It needs no temperature, momentum encoder,
  or stop-gradient; embeddings are confined to a ball of radius ``sqrt(mu)``
  and the loss is divided by ``mu``, as in the authors' code. It accepts both
  tensors and the batch dicts of ``Module``, so it trains directly with
  ``Trainer`` / ``Manager``. Registered in ``stable_pretraining.methods``,
  exported as ``stable_pretraining.SpectralCL``, and listed in ``METHODS.md``.
  The loss is available as ``stable_pretraining.losses.SpectralContrastiveLoss``
  and the composable forward as ``stable_pretraining.forward.spectral``.
  Includes stable gradients for tiny embeddings, real two-process CPU/gloo DDP
  gradient tests, and a CIFAR-10 ResNet-18 benchmark under
  ``benchmarks/cifar10/spectral-resnet18.py`` that seeds initialization and uses
  the same projector for the spectral and NT-Xent objectives.
- ``SSL-EY``: centered two-view covariance objective, dict-based forward
  function, method class, and CIFAR-10 example (`#463 <https://github.com/galilai-group/stable-pretraining/pull/463>`_).
- ``SubJEPA``: action-conditioned latent prediction with frozen orthogonal
  subspace Gaussian regularization (Zhao et al., 2026). Includes the composable
  ``subjepa`` forward function, ``SubJEPALoss``, and a reproducible translated
  handwritten-digits validation example.
- ``TS2Vec``: dilated time-series encoder, aligned context cropping and
  hierarchical contrastive loss, with cumulative encoder averaging,
  timestamp/series representations and a local UCR classification example.
- ``TWIST`` (Twin Class Distribution Estimation): classifies two augmented
  views into ``C`` latent classes with a shared network ending in a batch
  normalisation and a softmax, and trains it with a single loss made of a
  consistency term (symmetric KL between the views), a sharpness term
  (per-sample entropy, minimised) and a diversity term (entropy of the
  batch-mean distribution, maximised), per Wang et al., "Self-Supervised
  Learning by Estimating Twin Class Distributions" (2021). Ships as
  ``spt.losses.TWISTLoss`` (DDP-correct global diversity term),
  ``spt.forward.twist`` and ``spt.methods.TWIST`` (two-view symmetric
  objective; no multi-crop, self-labeling or momentum encoder), with a
  CIFAR-10 ResNet-18 benchmark under ``benchmarks/cifar10/twist-resnet18.py``
  and an Imagenette ViT-S/16 benchmark under
  ``benchmarks/imagenet10/twist-vit-small.py``.
- ``VIbCReg`` (Variance-Invariance-better-Covariance Regularization): VICReg
  with an ``IterNorm`` whitening layer at the end of the projector and a
  scale-invariant feature-decorrelation term on the correlation matrix, per
  Lee & Aune (2021). Adds ``VIbCRegLoss``, the ``backbone.IterNorm`` layer,
  the ``forward.vibcreg`` forward function and the ``VIbCReg`` method class
  (``forward(view1, view2=None)``, or ``forward(batch, stage=...)`` to train
  with ``Manager``), registered in
  ``stable_pretraining.methods``, the top-level namespace and ``METHODS.md``.
  CIFAR-10 ResNet-18 benchmark under
  ``benchmarks/cifar10/vibcreg-resnet18.py`` (89.85 +/- 0.07% online linear
  top-1 over 3 seeds after 1000 epochs; solo-learn reference 91.18%), which
  also runs the VICReg baseline and the IterNorm ablation.

**Methods**

- ``DINOv2`` now accepts an optional ``koleo_weight`` argument (default ``0.0``
  for backward compatibility; the DINOv2 paper uses ``0.1``) that applies the
  KoLeo spreading penalty to each global view's student CLS embeddings and sums
  the results (matching official DINOv2), computed in ``float32`` with autocast
  disabled so ``eps=1e-8`` does not underflow in ``float16``. When
  ``koleo_weight > 0``, ``out["loss_koleo"]`` is returned detached; negative
  and non-finite weights raise ``ValueError`` (#433).

**Online evaluation**

- ``OnlineKNN(multi_label=True, num_classes=C)`` supports multi-hot targets of
  shape ``[B, C]`` and works with torchmetrics' multilabel metrics.

**Performance**

- ``SSLEYLoss`` (with ``force_float32=True``) computes ``tr(X^T Y)`` directly
  without materializing the ``[D, D]`` cross-covariance matrix and evaluates
  ``tr(V^2)`` as the squared Frobenius norm of the smaller of the ``[2N, 2N]``
  and ``[D, D]`` Gram matrices; ``MECLoss`` accumulates only the scalar trace,
  halving matrix powers via ``tr(C^k) = <C^(k-m), (C^m)^T>`` and using the
  ``[D, D]`` product when ``D < B`` (for ``symmetric=False``); CAPI's
  ``positionwise_sinkhorn`` runs the shift, exponentiation, and Sinkhorn
  normalization in place on a single contiguous ``[B, P, K]`` float32 buffer
  without transpose copies or per-iteration allocations.
- ``sinkhorn_knopp`` and ``SwAVLoss.sinkhorn`` now track scaling in 1-D vectors
  via read-only GEMVs with in-place exponentiation/scaling and a DDP-safe
  global max-shift (handling empty ranks cleanly); ``BarlowTwinsLoss`` avoids
  the strided ``off_diagonal`` reduction; ``WMSE`` offloads the small
  ``[D, D]`` ``torch.linalg.eigh`` to CPU on MPS so it runs without
  ``PYTORCH_ENABLE_MPS_FALLBACK=1``.
- ``VICReg(fused_vicreg=True)`` and ``VICRegLoss(fused=True)`` optionally use
  Triton to reduce covariance memory for wide projections on CUDA.
  PyTorch remains the default.
- ``LeJEPA(fused_sigreg=True)`` optionally computes SIGReg moments with Triton
  to reduce peak memory on CUDA, including DDP. The default remains PyTorch.
- LeJEPA now computes SIGReg over the global batch under DDP, including when
  the model is constructed before the process group is initialized.

**Logging**

- ``OnlineProbe(log_on="step" | "epoch" | "both")`` chooses when the probe loss
  and metrics are logged. The default, ``"both"``, is unchanged.

**Discoverability improvements**

- ``METHODS.md``: new root-level catalog table covering every method class and
  forward function with columns for forward fn, loss class, key callbacks, and
  paper reference. ``stable_pretraining/forward.py`` module docstring now
  cross-references ``stable_pretraining/methods/`` and ``METHODS.md`` for the full
  ``LightningModule`` catalog.
- Type annotations on the forward functions in ``stable_pretraining/forward.py``:
  ``batch: dict[str, Any]``, ``stage: str``, and ``-> dict[str, torch.Tensor]``
  return types. Added ``stable_pretraining/py.typed`` PEP 561 marker so mypy and
  pyright treat the package as typed.
- Top-level namespace: ``stable_pretraining.methods`` is now exposed as a lazy
  submodule. A curated set of common method classes (``SimCLR``, ``BYOL``,
  ``DINO``, ``DINOv2``, ``VICReg``, ``MAE``, ``NNCLR``, ``SwAV``,
  ``BarlowTwins``) are hoisted into the top-level ``__all__`` and
  ``_LAZY_ATTRS``, making ``import stable_pretraining as spt; spt.SimCLR``
  work without a deep import. The full catalog remains under
  ``stable_pretraining.methods``.
- Agent compatibility files: ``AGENTS.md`` (canonical instructions for all coding
  agents — repository layout, import patterns, core concepts, naming conventions,
  step-by-step guide for adding a new SSL method, and key design decisions);
  ``CLAUDE.md`` updated to point to ``AGENTS.md`` and add Claude-specific workflow
  notes; ``.github/copilot-instructions.md`` and ``.cursor/rules`` added as thin
  wrappers for GitHub Copilot and Cursor respectively.
- ``Module`` docstrings: added or expanded docstrings for ``training_step``,
  ``validation_step``, ``test_step``, ``predict_step``, ``on_train_start``,
  ``rescale_loss_for_grad_acc``, and ``after_manual_backward``.

- ``spt`` CLI: new ``spt web`` subcommand launches a local, dependency-free
  web viewer (stdlib ``http.server`` + Server-Sent Events, NFS-safe). Reads
  ``sidecar.json`` + ``metrics.csv`` (and optional ``media.jsonl``) under a
  given directory and renders a wandb-like UI with a metric tree, multi-run
  filter chips, group-by/sort, light/dark theme toggle, in-chart synced
  cursor tooltip, run-config modal, and a landing-page activity overview.
- ``spt web`` defaults to ``{cache_dir}/runs`` when no path is passed.
- ``RegistryLogger.log_image`` / ``log_video``: new methods matching
  Lightning's ``WandbLogger`` signatures. Existing callbacks gating on
  ``hasattr(logger, "log_image")`` start writing to disk without code
  changes. Files land under ``{run_dir}/media/<safe_tag>/`` with an
  append-only ``media.jsonl`` manifest. The web viewer renders these
  alongside scalar charts in the same metric tree.
- ``Manager._resolve_run_dir`` is now DDP-safe: rank-0 picks the
  ``run_dir`` and atomically publishes it under
  ``{cache_dir}/.rank_handoff/<launch_key>``; non-zero ranks block on
  that handoff and adopt the same value. Prevents ranks from generating
  divergent uuids and writing inconsistent ``.slurm_index`` entries (a
  silent data-loss source on multi-rank preempt+requeue). Rank detection
  uses Lightning's ``rank_zero_only.rank``. Override timeout via
  ``SPT_RANK_HANDOFF_TIMEOUT_S``.
- New documentation pages: :doc:`cache_dir` (run directory layout,
  resume / requeue / DDP semantics, media layout) and :doc:`cli`
  (full ``spt run`` / ``spt web`` / ``spt registry`` reference).
- New API pages: :doc:`api/registry` (RegistryLogger + Registry query)
  and :doc:`api/web` (``serve`` entry point).

**spt web — viewer improvements**

- **State persistence & shareable URLs**: all interactive state
  (selected runs, filters, group-by, sort, x-axis, smoothing, log-y, active
  tab, theme) is serialised to ``localStorage`` on every mutation and restored
  on load. The URL fragment is kept in sync (``#runs=…&tab=…``) so copying the
  address bar produces a link that reopens the exact same selection.

- **Chart value annotations**: each metric chart now has a compact table below
  it showing the last and best value for every visible series. The best row is
  highlighted; clicking a row toggles that series on/off. Lower-is-better is
  inferred automatically from metric names containing ``loss``, ``err``,
  ``perplexity``, or ``ppl``.

- **Runs table view**: a fourth **table** tab renders a horizontally-scrollable
  grid with one row per visible run and one column per hparam/summary key. Cells
  whose values differ across runs are highlighted in amber; identical cells are
  dimmed. Columns are sortable by click and filterable by a search box. The
  run-ID column and header row are sticky.

- **Run display names**: the sidebar and table now show ``display_name`` as the
  primary label with the raw path shown as a dimmed hint. Double-clicking the
  label opens an inline editor; changes are persisted via ``PATCH /api/run-meta``.

- **Notes editing**: the run detail modal has an editable notes textarea that
  auto-resizes to its content. Notes are saved on blur or ``Ctrl+Enter`` via
  ``PATCH /api/run-meta``.

- **Log auto-refresh / live tail**: the ``.out`` and ``.err`` tabs auto-refresh
  every 10 s while the selected run is running or stale, showing a pulsing
  **live** badge. A pause button stops the timer; a refresh button triggers a
  manual fetch. Scroll position is preserved when the user has scrolled up.

- **Elapsed time / duration**: each run row and the detail modal now show the
  elapsed or total duration. Running runs tick forward every 60 s without a full
  re-render. ``RegistryLogger.finalize()`` now records ``ended_at`` in the
  sidecar so completed durations survive restarts.

- **Heartbeat staleness**: runs whose heartbeat file is more than 5 minutes old
  are flagged as **stale** with an amber ⚠ indicator in the sidebar, topbar
  stats, detail modal, figures overview, and activity timeline. Filters,
  group-by, and sort all treat stale as a distinct status value via a centralised
  ``effectiveStatus()`` helper.

- **Scatter plot**: the figures tab renders a scatter plot below the metric
  charts when two or more runs are visible. X and Y axes are independently
  selectable from any numeric ``hparams.*`` or ``summary.*`` key across visible
  runs. Each run contributes one point (its final summary scalar). Axis
  selection is persisted to ``localStorage``.

- **CSV export**: a **download CSV** button in the figures toolbar downloads all
  visible metrics for the currently selected runs as a flat CSV
  (``run_id, run_name, metric, step, epoch, value``). Only the runs and metrics
  currently in view (respecting the metric-search filter) are included. No
  server round-trip — the data is built entirely from the in-memory metrics
  cache.

- **Zoom reset**: drag-selecting a region on any chart zooms all charts
  simultaneously (shared sync key). A **⤢** reset button appears in the chart
  title bar after zooming and resets all charts to their full x-range in one
  click. The drag-selection region is now styled with an accent-coloured border
  and fill.

- **Sidebar resize + virtual scroll**: the sidebar can be dragged to any width
  between 160 px and 600 px; the chosen width is persisted. The
  search/filter/sort controls are now fixed at the top of the sidebar while the
  run list scrolls independently below them. When more than 300 ungrouped runs
  are visible, the run list switches to a virtual-scroll window so SSE updates
  remain smooth at scale.

- **Keyboard shortcuts**: ``/`` focuses metric search, ``r`` focuses run
  search, ``t`` cycles tabs, ``Shift+A`` selects all, ``Shift+C`` clears all,
  ``?`` opens a help popover listing all shortcuts. ``Esc`` exits focused inputs
  and dismisses all modals and popovers.

- **Tag editing**: run tags are now displayed as editable pills in the detail
  modal. Clicking **star** on a pill removes the tag; a dashed ``+ tag`` input
  with autocomplete (populated from tags on other runs) adds new ones. All
  changes are persisted via ``PATCH /api/run-meta`` with optimistic updates and
  revert on failure.

**Bug fixes**

- **Behavior change:** ``Module`` now follows ``optim["interval"]`` (#513). It was ignored:
  every scheduler stepped after each optimizer step. With ``"epoch"``, a scheduler now
  steps once at the end of each epoch.

  - If your config has ``"interval": "epoch"`` and a scheduler length in batches
    (``T_max``, ``total_steps``, ``max_steps``, ``warmup_steps``, ``milestones``), change it
    to ``"step"`` to train as before. A warning at the start of training says so.
  - Without a length, schedulers still cover the whole run: the defaults are in epochs with
    ``"epoch"``. Prefer ``"step"`` for a warmup, because with ``"epoch"`` the whole first
    epoch trains at the starting learning rate. All recipes with a warmup now use
    ``"step"``, and train as before.
  - A run resumed from an older checkpoint keeps stepping after each optimizer step.
  - Other values of ``interval`` raise a ``ValueError``.

- ``optim["frequency"]`` (gradient accumulation) was ignored for a single optimizer in a
  YAML config. Default scheduler lengths now take it into account, also for callbacks with
  ``accumulate_grad_batches``: with a frequency of 2, the learning rate stopped halfway.
- ``ReduceLROnPlateau`` works in ``optim`` and in callbacks such as ``OnlineProbe``. It
  crashed at the first step, as ``Module`` did not pass the metric. It follows ``monitor``
  (default: ``"val_loss"``), once per epoch unless you set ``interval``. With several
  processes the metric is averaged, so that all keep the same learning rate.
- ``optim["scheduler_frequency"]`` was documented but ignored. The scheduler now steps every
  that many intervals. Set it to ``check_val_every_n_epoch`` for ``ReduceLROnPlateau``.
- ``OneCycleLR`` without options crashed in a run of exactly 100 steps, or with
  ``max_steps`` and no ``max_epochs``. Runs of fewer than 100 steps now have a warmup.
- ``OnlineImageDecoder`` docstring converted to Google style, resolving the
  Sphinx/docutils indentation error and warnings.
- In batched ``LeWM`` planning, ``get_cost`` now scores each task's action
  candidates against that task's own goal (#559).
- Losses that compare two views now raise a ``ValueError`` when the views have different
  shapes. Several of them, such as ``BYOLLoss``, ``NTXEntLoss``, ``SwAVLoss`` and
  ``RINCELoss``, returned a number computed from the wrong pairs.
- ``VICRegLoss``, ``VIbCRegLoss``, ``BarlowTwinsLoss`` and ``SACRegLoss`` (``LambdaJEPA``)
  raise a ``ValueError`` on a single sample, for example a last batch of one. They
  returned NaN, which then spread to the model weights.
- ``MultiBlockMasking`` returned the inverse of ``ids_restore``.
- ``OnlineWriter`` crashed in ``trainer.validate()``, ``test()`` and ``predict()`` when the
  trainer had no ``max_epochs``.
- Apple GPU (MPS) compatibility across PyTorch 2.5+ without
  ``PYTORCH_ENABLE_MPS_FALLBACK=1``: capability-based fallbacks
  (``try``/``except`` on ``NotImplementedError`` or ``TypeError``) run natively
  on MPS whenever the installed PyTorch supports the op and fall back cleanly
  on older PyTorch or missing ``float64`` support. Covers ``HostStateMixin``
  (unblocking ``TeacherStudentWrapper``, queues, and 11+ methods),
  ``AlignUniformLoss`` (native GEMM fallback for ``pdist``), ``WMSE``
  (``eigh``), ``DirectPredictor`` (``float64``/``eigh``), ``LFR``
  (``select_diverse_projectors``), ``SACRegLoss`` (``qr``), ``MMCRLoss``
  (``svdvals``), ``CorInfoMaxLoss`` (cached ``logdet`` backward probe; pass
  ``statistics_dtype=torch.float32`` on MPS since the default is ``float64``),
  and ``RDMReg`` (``_standard_gamma`` for ``p not in (1, 2)``).
- ``LeHami`` keeps its leapfrog step in fp32 under mixed precision on Apple GPUs
  (MPS) too. Autocast was only turned off on CUDA and CPU.
- ``spt run`` and ``instantiate_from_config``: the config ``seed`` was set only after
  the model was built, so initial weights differed between runs. They now follow the seed.
- ``VISReg`` docstring examples now pass separate 224px global and 96px local
  views (instead of passing ``all_images`` as local views); ``VISReg`` and
  ``MAE`` Lightning examples now fit the preset modules directly instead of
  nesting them inside another ``pl.LightningModule`` (follow-up to #523
  review).
- ``DINOv1Loss``: the teacher center was not saved in checkpoints, so a resumed
  DINO, iBOT or MIM-Refiner run restarted with no center. It is now saved, and
  restored except under ``strategy="fsdp2"``.
- Benchmarks and examples: ``RandomSolarize`` ran with ``threshold=0.5`` on
  PIL images, whose pixels range over 0-255, so it inverted almost every pixel
  instead of those above half brightness. The call sites that run before
  ``ToImage`` now use ``threshold=128``; earlier benchmark numbers used the
  stronger augmentation (#491).
- RoPE tables are now computed in float32. Under bf16 or fp16 they were computed in
  half precision, which gave wrong angles, above all for 1D RoPE on long sequences.
  They also follow a change of dtype, device or loaded weights. Models trained with
  RoPE in mixed precision give slightly different outputs after this fix, and clearly
  different ones for 1D RoPE on long sequences (#449).
- 2D and 3D RoPE applied only half of their frequencies, each one twice, for the
  usual head dimensions (``head_dim // 4`` even in 2D, ``head_dim // 6`` even in
  3D). Every frequency is now used once, as in 1D. This affects ``Attention`` and
  the models built on it with ``use_rope=True``, ``"2d"`` or ``"3d"`` (``NEPA`` by
  default) and ``PositionalEncoding2D(pos_type="rope")``. Older checkpoints of
  models with 2D/3D RoPE attention still load without an error but give different
  outputs: retrain them, or keep the version they were trained with (#526).
- Importing ``stable_pretraining`` no longer fails when the application has
  already registered an OmegaConf ``eval`` resolver; that resolver is kept.
- Gradient clipping works with fused optimizers, which ``make_it_fast()`` and the
  automatic speedups choose on CUDA. Training stopped with an error in mixed precision.
- ``Module`` with ``precision="16-mixed"``: gradients were clipped while still
  loss-scaled, so the effective limit was divided by the loss scale. The limit now
  applies to the true gradients, and value clipping no longer hides an overflow.
- ``OnlineProbe``: with ``metrics``, ``validate()``, ``test()`` or ``predict()`` after
  ``fit()`` raised an ``AssertionError``. With a ``loss`` but no ``metrics``, ``fit()``
  raised a ``KeyError``. Both now run.
- ``Manager`` and ``EnvironmentDumpCallback`` Windows and ``uv`` compatibility
  (#503, #506): guard POSIX-only ``SIGUSR1``, ``SIGUSR2``, ``SIGCONT``,
  unsupported integer SLURM preemption signals, and missing ``os.getpgid`` on
  Windows; fall back to ``importlib.metadata`` (preserving PEP 610
  ``direct_url.json`` editable ``#subdirectory`` and VCS provenance) when
  ``python -m pip`` is absent in ``uv venv`` environments.
- ``TeacherStudentCallback``: with ``Trainer(max_steps=N)`` and no ``max_epochs``, the
  teacher was frozen every other epoch. The EMA coefficient now anneals over steps.
- ``stable_pretraining.registry`` scanner: always record the discovered
  ``run_dir`` instead of ``setdefault`` (which preserved the pre-move path in
  ``sidecar.json``), rebase ``checkpoint_path`` when it lives under the
  original ``run_dir``, and re-upsert on incremental scans when a run directory
  has moved, so relocated caches are no longer marked ``orphaned``.
- ``IJEPA`` and ``IWM``: ``pretrained=True`` loaded the encoder and then applied the
  random-init rescaling to it, shrinking weights in every block (4.9x in the 12th).
  It now leaves the encoder unscaled, also for an already trained module you pass in.
- ``spt web``: a nearly constant metric no longer stops the page from drawing its
  charts, and an error in one chart no longer prevents the others from updating.
- ``LinearWarmupThreeStepsAnnealing`` kept the learning rate constant after
  warmup unless the number of post-warmup steps was a multiple of 5. The three
  drops now always happen; runs that already had them are unchanged.
- ``forward._get_views_list`` counted the ``batch_idx`` that
  ``Module.training_step`` injects into every batch as an extra view when
  views were passed as named keys, so the two-view forward functions
  (``simclr``, ``byol``, ``directpred``, ``vicreg``, ``vibcreg``,
  ``barlow_twins``, ``swav``, ``nnclr``) failed on named-view batches under ``Manager``. Only dict entries
  are now treated as views.
- ``RankMe`` used an epsilon of 1e-5 instead of the paper's 1e-7 and read too high (2345 for
  2048 equally used dimensions, now 2051). New values are not comparable with older runs.
- ``ImageRetrieval`` ignored correct matches with a cosine similarity of 0 or less in
  metrics such as mAP and recall. They now count like any other match.
- ``NNCLR`` added the current batch to its queue before the nearest-neighbor search, so
  each first view was its own neighbor. The search now comes first, as in the paper.
- ``ImageRetrieval`` with ``bf16-true`` or ``16-true`` precision crashed if ``features_dim``
  was set, and otherwise compared rounded similarities, so its metrics were wrong. It now
  stores float32 features. This also fixes a crash with ``bf16-mixed`` on CPU.
- ``MoCov2`` and ``PIRL`` added the current batch to their queue before computing the loss,
  so each sample's own key was also one of its negatives. The negatives now come from
  earlier batches only, as in the papers, and the queue starts full of random keys.
  With several GPUs, the queue now gets the keys of all GPUs instead of only the first.
- With stable-pretraining installed, Lightning checkpoints saved to a URL such as
  ``s3://`` or ``memory://`` went to a local folder named after the URL. Only
  local paths use the atomic save now; other URLs use Lightning's own save.
- ``Manager.save_checkpoint`` expands a leading ``~``, so the checkpoint uploaded to
  W&B is the one it just saved.
- ``spt run <config> -m`` (SLURM multirun) failed with ``No such option: -m``.
  The docs now use ``spt run`` and the current ``OnlineProbe`` / ``OnlineKNN``
  arguments.
- ``TiCO``: the covariance matrix was mean-centered, so a constant output had zero loss
  and training could collapse. It is now non-centered, as in the paper.
- ``MSN`` and ``PMSN``: with several GPUs, the mean-entropy and prior terms used each GPU's
  own mean prediction. They now use the mean over all GPUs, as in the MSN reference code.
- ``EnvironmentDumpCallback``: when ``python -m pip freeze`` is unavailable
  (e.g. ``uv venv`` without pip), fall back to ``importlib.metadata`` instead
  of recording 0 packages.
- ``multi_block_mask`` ignored its ``seed`` argument and always drew from the
  global RNG. The same ``seed`` now gives the same masks on the same device type.
  The default is now ``None`` (global RNG) instead of ``0``, so unseeded calls are
  unchanged.
- ``ModuleSummary`` and ``LoggingCallback`` log their tables after a real line
  break instead of a literal ``\n``, and ``LoggingCallback`` only colors metric
  names and values when stdout is a TTY and ``NO_COLOR`` is unset or empty, so
  output redirected to a file or pipe no longer contains raw ANSI escape codes.
- ``vit_hf``: state dicts saved with transformers < 5.9 load again with
  ``load_state_dict`` under newer versions (#527). This restores model weights only.
  Transformers 5.9 changed the parameter order. To resume with a single
  AdamW group built from ``model.parameters()`` (excluding separate
  ``spt.Module`` callback parameters), use
  ``stable_pretraining.backbone.remap_vit_adamw_state`` before loading the
  main optimizer. It needs the original optimizer parameter names in order.
  If that order is unknown, start with a fresh optimizer.

**Dependencies**

- ``torchvision>=0.21`` is now required (previously unbounded).
  ``stable_pretraining.data.transforms`` calls the public
  ``Transform.make_params`` / ``Transform.transform`` hooks that torchvision
  introduced in 0.21 (paired with torch 2.6); on older torchvision they are
  still named ``_get_params`` / ``_transform`` and every ``spt`` transform
  raised ``AttributeError`` when called.

Version 0.1
-----------

- Added `matmul_precision` config parameter to control TensorFloat-32 (TF32) precision on Ampere and newer GPUs.
- Base trainer offering the basic functionalities of stable-SSL (logging, checkpointing, data loading etc).
- Template trainers for supervised and self-supervised learning (general joint embedding, JEPA, and teacher student models).
- Examples of self-supervised learning methods : SimCLR, Barlow Twins, VicReg, DINO, MoCo, SimSiam.
- Classes to load templates neural networks (backbone, projector, etc).
- LARS optimizer.
- Linear warmup schedulers.
- Loss functions: NTXEnt, Barlow Twins, Negative Cosine Similarity, VICReg.
- Base classes for multi-view dataloaders.
- Functionalities to read the loggings and easily export the results.
- RankMe, LiDAR metrics to monitor training.
- Examples of extracting run data from WandB and utilizing it to create figures.
- Fixed a bug in the logging functionality.
