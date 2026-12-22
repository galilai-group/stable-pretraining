stable_pretraining.methods
==========================

.. module:: stable_pretraining.methods
.. currentmodule:: stable_pretraining.methods

The methods module provides ready-to-use ``LightningModule`` subclasses, one
per SSL algorithm. Each class pre-wires the backbone, loss function, optimizer,
and any required callbacks so you can start training with minimal boilerplate.

All method classes are importable from the top-level namespace::

    import stable_pretraining as spt

    model = spt.SimCLR(backbone=backbone, projector=projector, temperature=0.1)

Or directly from the sub-package::

    from stable_pretraining.methods import SimCLR, BYOL, DINO

See :doc:`forward` for the stateless forward-function equivalents and
``METHODS.md`` at the repository root for the complete method catalog.

Contrastive Methods
-------------------

Methods that learn representations by contrasting positive and negative pairs,
or by bootstrapping without explicit negatives.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   SimCLR
   BYOL
   DirectPred
   NNCLR
   MoCov2
   MoCov3
   SimSiam
   PIRL
   TiCO
   ADNCE
   AlignUniform
   All4One
   BayesNCL
   CMC
   COSTAR
   DCL
   DenseCL
   DirectCLR
   EquiMod
   FlatNCE
   HCL
   LocalDIM
   MEC
   MSF
   PCL
   PolyView
   ReSA
   RINCE
   SCE
   SpectralCL

Feature Redundancy Reduction
-----------------------------

Methods that learn representations by reducing redundancy, decorrelating
feature dimensions, or matching feature distributions.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   VICReg
   VICRegL
   BarlowTwins
   WMSE
   CorInfoMax
   FroSSL
   LFR
   LpJEPA
   MMCR
   SFRIK
   SimCo
   SSLEY
   VIbCReg

Self-Distillation and Clustering
----------------------------------

Methods that use momentum-updated teacher networks, self-distillation, or
online clustering to learn representations without negative pairs.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   DINO
   DINOv2
   DINOv3
   iBOT
   SwAV
   MSN
   Data2Vec
   CPLearn
   JEM
   ReSSL
   SimDINOv2
   TWIST

Masked Image Modeling
----------------------

Methods that learn representations by reconstructing masked regions of the
input, either in pixel space or in a latent feature space.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   MAE
   BEiT
   CMAE
   MaskFeat
   SimMIM
   MIMRefiner
   iGPT
   IJEPA
   LeJEPA
   VISReg
   SALT
   CAPI
   IWM
   LambdaJEPA

Language-Image Pretraining
--------------------------

Methods that align image and text representations from paired data.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   FLIP
   LeVLJEPA
   SigLIP

World Models
------------

Methods that learn action-conditioned latent dynamics.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   LeHami
   LeWM
   RCaux
   SubJEPA

Other
-----

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   NEPA
   DIET
   PointJEPA
   RotNet
   TS2Vec

Components
----------

Building blocks of the method classes that are also used directly with the
forward functions in :doc:`forward`.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   cplearn.CPLearnProjector

Method Notes
------------

Usage notes for methods whose setup differs from the standard two-view recipe.

CAPI
~~~~

CAPI :cite:`darcet2025capi` predicts position-wise balanced teacher clusters
from visible student patches. Use ``spt.CAPI`` with ``spt.Manager`` and a
single BCHW tensor under ``image``. Image height and width must be divisible
by the patch size, with enough patches to retain both visible and masked tokens.
The method class installs its EMA callback automatically.
Embeddings average teacher patches, excluding registers; select the student
with ``representation="student"``. Schedules count optimizer updates;
``accumulation_steps`` does not enlarge the assignment-balancing batch.

For an existing ImageFolder directory (one subdirectory per class), run from
the repository root:

.. code-block:: bash

   CAPI_TRAIN_DIRECTORY=/path/to/images spt examples/capi_config.yaml

The configuration supplies a single normalized 224-pixel crop per image;
labels are available to evaluation callbacks but are not used by the SSL loss.
Its architecture and schedules use author-scale defaults, which require
substantial GPU memory. For a reduced-scale example and frozen-feature
evaluation, run the following command from the repository root.

.. code-block:: bash

   python benchmarks/imagenet10/capi-vit-small.py

The benchmark downloads Imagenette and CIFAR-10 if needed.

.. autoclass:: stable_pretraining.callbacks.CAPIEMA

CorInfoMax
~~~~~~~~~~

CorInfoMax combines agreement between augmented views with covariance
log-determinants that discourage dimensional collapse.

.. code-block:: python

    import stable_pretraining as spt

    model = spt.CorInfoMax(
        encoder_name="resnet18",
        low_resolution=True,
        projector_dims=(2048, 2048, 64),
    )

Custom encoders can be passed through ``encoder_name`` with an explicit
``embed_dim`` when they do not expose ``num_features``. They must return feature
vectors shaped ``[batch_size, embed_dim]``. See
``benchmarks/cifar10/corinfomax-resnet18.py`` for the complete pretraining and frozen linear
evaluation recipe, including transforms and optimizer settings.

DIET
~~~~

DIET learns representations by predicting the stable dataset index assigned to
each training example, using semantic labels only for downstream probes.

RC-aux
~~~~~~

RC-aux combines multi-horizon latent prediction with budget-conditioned
reachability. Supply a world model that returns ``embedding`` (B, T, D),
``prediction`` (B, K, D), and optionally ``regularization_loss``::

    import stable_pretraining as spt

    model = spt.RCaux(
        world_model=world_model,
        embedding_dim=256,
        max_horizon=5,
        context_index=1,
        reachability_weight=0.35,
    )
    model.optim = {"optimizer": {"type": "AdamW", "lr": 3e-4}}
    spt.Manager(trainer=trainer, module=model, data=data, seed=0)()

The method delegates to :func:`stable_pretraining.forward.rcaux`. In evaluation
mode only ``embedding`` is required. Under DDP, cross-trajectory negatives come
from the local batch on each rank (per GPU); there is no global latent gather.
A local batch of one omits cross-trajectory negatives.

For full-state checkpoint resume, recreate the same model and loss configuration
and pass an absolute checkpoint path to ``Manager`` with ``weights_only=False``.
See ``benchmarks/rcaux/README.md`` for the complete prediction-only versus RC-aux
training comparison, dataset collection command, and measured results.

Sub-JEPA
~~~~~~~~

``SubJEPA`` trains a shared observation encoder and causal action-conditioned
predictor without an EMA teacher. It combines next-latent MSE with Gaussian
regularization in frozen row-orthonormal subspaces. Targets retain gradients.

Call ``model(images, actions)`` with trajectories ``[batch, time, C, H, W]``
and actions ``[batch, time - 1, action_dim]`` (``model(batch, stage="fit")``
with ``image``/``action`` keys under :class:`~stable_pretraining.Manager`);
``model(images)`` embeds single observations. The latent is the projector
output (``projector_dims[-1]``, 192 in the paper). The default causal
predictor is compact; pass ``predictor=`` to reproduce a particular LeWM
architecture. Use 32 subspaces for the paper's 192-dimensional latent, or 16
for PushT. Tune ``regularization_weight`` on held-out data.

The regularizer follows the authors' released code by estimating characteristic
functions across the batch separately at each time step, rather than pooling
time and batch as described in the paper's equation 6. Under DDP, the statistic
uses differentiable global batch sums. Frozen projection matrices and the
random-direction step counter are checkpointed.

Run ``python benchmarks/digits/subjepa.py --epochs 20 --output /tmp/subjepa-digits``
for a small CPU diagnostic on translated sklearn handwritten digits. This
reports held-out dynamics errors and representation diagnostics; it does not
reproduce the paper's Two-Room, Reacher, PushT, or OGB-Cube planning results.
