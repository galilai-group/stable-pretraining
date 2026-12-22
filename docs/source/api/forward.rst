stable_pretraining.forward
===========================

.. module:: stable_pretraining.forward
.. currentmodule:: stable_pretraining.forward

Forward functions define the core training logic for different self-supervised learning methods. They are called during the forward pass of the :class:`~stable_pretraining.Module` and handle how data flows through the model, compute losses, and return outputs.

Overview
--------

Forward functions are the heart of each SSL method implementation. They:

- Take a batch of data and training stage as input
- Process data through backbone and projection heads
- Compute method-specific losses during training
- Return a dictionary containing loss and embeddings

The forward function is bound to the Module instance at initialization, giving it access to all module attributes (backbone, projector, loss functions, etc.).

Usage in Config
---------------

Forward functions can be specified in YAML configs as string references:

.. code-block:: yaml

    module:
      _target_: stable_pretraining.Module
      forward: stable_pretraining.forward.simclr
      backbone: ...
      projector: ...
      simclr_loss: ...

Or in Python code:

.. code-block:: python

    from stable_pretraining import Module
    from stable_pretraining.forward import simclr

    module = Module(
        forward=simclr,
        backbone=backbone,
        projector=projector,
        simclr_loss=loss_fn
    )

Available Forward Functions
---------------------------

SimCLR
~~~~~~

.. autofunction:: simclr

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head for embedding transformation
- ``simclr_loss``: NTXent contrastive loss function

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.simclr
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet50
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 128
      simclr_loss:
        _target_: stable_pretraining.losses.NTXEntLoss
        temperature: 0.5

FlatNCE
~~~~~~~

.. autofunction:: flatnce

Requires ``backbone``, ``projector``, and ``flatnce_loss`` (an instance of
``stable_pretraining.losses.FlatNCELoss``). It shares SimCLR's two-view batch
format and returns backbone embeddings for single-view evaluation. The scalar
objective is always one; evaluate learning with probe or k-NN accuracy.

BayesNCL
~~~~~~~~

.. autofunction:: bayesncl

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head mapping features to latent space
- ``gating_head``: Head predicting binary feature gate probabilities
- ``bayesncl_loss``: Contrastive loss with Bernoulli KL regularization
- ``gate_temperature``: Sigmoid temperature for the feature gates
- ``gate_threshold``: Probability threshold for opening a gate

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.Module
      forward: stable_pretraining.forward.bayesncl
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
        low_resolution: true
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 512
            out_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 256
      gating_head:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 512
            out_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 256
      bayesncl_loss:
        _target_: stable_pretraining.losses.BayesNCLLoss
        temperature: 0.2
        kl_weight: 0.00003
        prior_probability: 0.8
      gate_temperature: 1.0
      gate_threshold: 0.5

ADNCE
~~~~~

.. autofunction:: adnce

**Required Module Attributes:**

- ``backbone``: Feature extraction network returning ``[B, D]`` tensors
- ``projector``: Projection head returning ``[B, P]`` tensors
- ``adnce_loss``: :class:`~stable_pretraining.losses.ADNCELoss`

The two-view batch contract matches SimCLR. During evaluation, a single
``image`` batch returns encoder features. Labels, when supplied, are carried
through for evaluation callbacks and never used by the SSL loss. See
:doc:`../guides/adnce` for the reference conventions and a complete example.

Poly-View
~~~~~~~~~

.. autofunction:: poly_view

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head for embedding transformation
- ``poly_view_loss``: ``PVCLoss`` (``aggregation="geometric"`` or
  ``"arithmetic"``) or ``SufficientStatisticsLoss``

Each training batch needs ``M >= 2`` views per sample, e.g. from
``MultiViewTransform`` with ``M`` transforms, or ``StackedMultiView`` with
``n_views=M`` on GPU. All views are encoded in one backbone call, so they must
have the same shape, and BatchNorm normalizes over all ``M * B`` views together.

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.poly_view
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet50
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 128
      poly_view_loss:
        _target_: stable_pretraining.losses.PVCLoss
        temperature: 0.1
        aggregation: geometric

NNCLR
~~~~~

.. autofunction:: nnclr

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head for embedding transformation
- ``predictor``: Prediction head for the online network
- ``nnclr_loss``: NTXent contrastive loss function

**Key Features:**

- Uses a support set of past embeddings to find nearest-neighbor positives.
- Encourages semantic similarity, going beyond instance-level discrimination.
- Requires an ``OnlineQueue`` callback with a matching ``key``.

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.nnclr
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 512
            out_features: 2048
          - _target_: torch.nn.BatchNorm1d
            num_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 256
      predictor:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 256
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 4096
            out_features: 256
      nnclr_loss:
        _target_: stable_pretraining.losses.NTXEntLoss
        temperature: 0.5
      hparams:
        support_set_size: 16384
        projection_dim: 256

    callbacks:
      - _target_: stable_pretraining.callbacks.OnlineQueue
        key: nnclr_support_set
        queue_length: ${module.hparams.support_set_size}
        dim: ${module.hparams.projection_dim}

All4One
~~~~~~~

.. autofunction:: all4one

See :doc:`../guides/all4one` for the runnable example, required components,
training configuration, and evaluation scope.

BYOL
~~~~

.. autofunction:: byol

**Required Module Attributes:**

- ``backbone``: Online network backbone
- ``projector``: Online network projector
- ``predictor``: Online network predictor
- ``target_backbone``: Target network backbone (momentum encoder)
- ``target_projector``: Target network projector

**Key Features:**

- Uses momentum encoder for target network
- No negative pairs required
- MSE loss between predictions and targets

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.byol
      backbone: ...
      projector: ...
      predictor:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 256
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 4096
            out_features: 256

DirectPred
~~~~~~~~~~

.. autofunction:: directpred

**Required Module Attributes:**

- ``backbone``: TeacherStudentWrapper for feature extraction
- ``projector``: TeacherStudentWrapper for projection head
- ``predictor``: :class:`~stable_pretraining.backbone.DirectPredictor`
- ``byol_loss``: BYOL loss function

**Key Features:**

- BYOL training with an EMA target network (requires ``TeacherStudentCallback``)
- Linear predictor set in closed form from a running correlation of the online projections
- Predictor statistics are buffers, so they are checkpointed with the model

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.directpred
      backbone: ...
      projector: ...
      predictor:
        _target_: stable_pretraining.backbone.DirectPredictor
        dim: 128
        rho: 0.3
        eps: 0.1
      byol_loss:
        _target_: stable_pretraining.losses.BYOLLoss

CMC
~~~

.. autofunction:: cmc

**Required Module Attributes:**

- ``backbone_l``: Feature extraction network for the L (1-channel) view
- ``backbone_ab``: Feature extraction network for the ab (2-channel) view
- ``projector_l``: Projection head for the L embedding
- ``projector_ab``: Projection head for the ab embedding
- ``cmc_loss``: Bidirectional InfoNCE loss (e.g. ``CLIPLoss``)
- ``queue_l`` / ``queue_ab`` (optional): :class:`~stable_pretraining.callbacks.queues.UnsortedQueue`
  memory banks of past projections, used as extra negatives

**Key Features:**

- Contrasts the L (luminance) and ab (chrominance) channels of CIE Lab
  color space as two views of the same image, instead of two independently
  augmented crops
- Negatives are the other samples of the batch, gathered across all DDP
  ranks (same mechanism as ``CLIPLoss``)
- Optional per-rank memory bank of earlier projections (``queue_l``/
  ``queue_ab``) adds further negatives beyond the batch, without being
  synchronized across ranks — see the function's docstring for the exact
  local-vs-gathered breakdown

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.cmc
      backbone_l:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
        in_channels: 1
      backbone_ab:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
        in_channels: 2
      projector_l:
        _target_: torch.nn.Linear
        in_features: 512
        out_features: 128
      projector_ab:
        _target_: torch.nn.Linear
        in_features: 512
        out_features: 128
      cmc_loss:
        _target_: stable_pretraining.losses.CLIPLoss
        temperature: 0.07

SFRIK
~~~~~

.. autofunction:: sfrik

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``sfrik_loss``: SFRIKLoss spherical kernel objective

See :doc:`../guides/sfrik` for the objective, configuration and benchmark.

MSF
~~~

.. autofunction:: msf

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` backbone (student + EMA teacher)
- ``projector``: ``TeacherStudentWrapper`` projector
- ``predictor``: Student-only predictor
- ``queue``: ``UnsortedQueue`` memory bank of teacher projections
- ``msf_loss``: ``MSFLoss`` with the number of nearest neighbours ``topk``

**Key Features:**

- BYOL-style EMA teacher, no negative pairs
- Target is the mean of the ``topk`` nearest neighbours in the memory bank
- Asymmetric loss: only the target view's embedding is added to the bank before the search
- Under DDP the targets of all ranks are gathered before they are enqueued, so the memory bank is global

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.msf
      backbone: ...
      projector: ...
      predictor: ...
      queue:
        _target_: stable_pretraining.callbacks.queues.UnsortedQueue
        max_length: 16384
        shape: [256]
      msf_loss:
        _target_: stable_pretraining.losses.MSFLoss
        topk: 5

ReSSL
~~~~~~

.. autofunction:: ressl

**Required Module Attributes:**

- ``backbone``: Teacher–student wrapper for feature extraction
- ``projector``: Teacher–student wrapper for projecting backbone features
- ``ressl_loss``: ReSSL relational cross-entropy loss
- ``queue``: ``UnsortedQueue`` prefilled with L2-normalized keys of the
  projection dimension

**Key Features:**

- Expects the weak teacher view at ``views[0]`` and the strong student
  view at ``views[1]``
- Matches student and teacher similarity distributions over a queue of
  teacher projections
- Gathers teacher projections across ranks during distributed training
  and appends them to the queue after computing the loss
- Uses ``TeacherStudentCallback`` for EMA updates. ``spt.Manager`` adds
  it automatically. When calling Lightning's ``Trainer.fit`` directly,
  register the callback on the trainer.

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.ressl
      backbone: ...  # ReSSLTeacherStudentWrapper
      projector: ...  # ReSSLTeacherStudentWrapper
      queue: ...  # UnsortedQueue prefilled with L2-normalized keys
      ressl_loss:
        _target_: stable_pretraining.losses.ReSSLLoss
        temperature_student: 0.1
        temperature_teacher: 0.05

MEC
~~~

.. autofunction:: mec

**Required Module Attributes:**

- ``backbone``: TeacherStudentWrapper around the backbone
- ``projector``: TeacherStudentWrapper around the projector
- ``predictor``: Online network predictor
- ``mec_loss``: MEC loss function

**Key Features:**

- Same student/EMA-teacher architecture as BYOL
- Maximizes the entropy (coding length) of the representation instead of
  only aligning views
- Optional ``1/λ`` warm-up via ``mec_warmup_epochs`` keeps the Taylor
  expansion convergent early in training
- ``MECLoss(symmetric=True)`` symmetrizes the cross-correlation, which
  prevents a collapse we observed with the paper's objective at small scale
  (CIFAR-10, ResNet-18, batch 256)

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.mec
      backbone: ...
      projector: ...
      predictor: ...
      mec_loss:
        _target_: stable_pretraining.losses.MECLoss
        eps: 64.0
        order: 4
        symmetric: false  # true recommended for small-scale training
      mec_warmup_epochs: 10

ReSA
~~~~

.. autofunction:: resa

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` around the encoder
- ``projector``: ``TeacherStudentWrapper`` around the projector
- ``resa_loss``: ``ReSALoss`` instance

**Key Features:**

- Soft labels from Sinkhorn-Knopp on the student-teacher similarities of the
  first view, which should be the weakly augmented one
- Cross-entropy between the soft labels and the cross-view projection
  similarities; identity labels recover InfoNCE
- Returns the detached soft labels as ``resa_assignment`` for monitoring

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.resa
      backbone:
        _target_: stable_pretraining.TeacherStudentWrapper
        student: ...
        base_ema_coefficient: 0.996
      projector:
        _target_: stable_pretraining.TeacherStudentWrapper
        student: ...
        base_ema_coefficient: 0.996
      resa_loss:
        _target_: stable_pretraining.losses.ReSALoss
        temperature: 0.4

VICReg
~~~~~~

.. autofunction:: vicreg

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``vicreg_loss``: VICReg loss (variance + invariance + covariance)

**Key Features:**

- Variance regularization to maintain information
- Invariance to augmentations
- Covariance regularization to decorrelate features

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.vicreg
      backbone: ...
      projector: ...
      vicreg_loss:
        _target_: stable_pretraining.losses.VICRegLoss
        sim_weight: 25.0
        var_weight: 25.0
        cov_weight: 1.0

LpJEPA
~~~~~~

.. autofunction:: lpjepa

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head; the forward function applies ReLU to its output
- ``rdmreg``: :class:`~stable_pretraining.losses.RDMReg`
- ``inv_weight``: Weight of the two-view mean squared error
- ``rdmreg_weight``: Weight of the distribution-matching loss

**Key Features:**

- Aligns exactly two augmented views during training.
- Matches each view's rectified projections to sampled target distributions,
  sharing random slice directions across views.
- Returns both ``embedding`` and ``projection`` for online probes.
- Uses ``self.training`` to control loss computation; ``stage`` supplies the
  logging prefix. Evaluation accepts one or two views and omits loss keys.

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.Module
      forward: stable_pretraining.forward.lpjepa
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
        weights: null
      projector:
        _target_: torch.nn.Linear
        in_features: 512
        out_features: 128
      rdmreg:
        _target_: stable_pretraining.losses.RDMReg
        num_slices: 1024
        p: 1.0
        mu: 0.0
      inv_weight: 25.0
      rdmreg_weight: 125.0

This example illustrates component configuration with a custom linear projector.
For the method class and its default three-layer projector, see
:class:`~stable_pretraining.methods.LpJEPA`.

FroSSL
~~~~~~

.. autofunction:: frossl

**Required Module Attributes:** ``backbone``, ``projector``, and
``frossl_loss`` (:class:`~stable_pretraining.losses.FroSSLLoss`). Training
uses at least two aligned views. Single-view validation returns backbone
embeddings for callbacks such as ``OnlineProbe``. See
``benchmarks/cifar10/frossl-resnet18.py`` for the CIFAR-10 benchmark.

VIbCReg
~~~~~~~

.. autofunction:: vibcreg

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head, typically ending in ``IterNorm``
- ``vibcreg_loss``: VIbCReg loss (invariance + variance + feature decorrelation)

**Key Features:**

- IterNorm whitening of the projector output
- Scale-invariant feature decorrelation on the correlation matrix
- Same two-view setup and invariance/variance terms as VICReg

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.vibcreg
      backbone: ...
      projector: ...
      vibcreg_loss:
        _target_: stable_pretraining.losses.VIbCRegLoss
        sim_coeff: 25.0
        std_coeff: 25.0
        cov_coeff: 200.0

CorInfoMax
~~~~~~~~~~

.. autofunction:: corinfomax

**Required Module Attributes:**

- ``backbone``: Encoder returning feature vectors shaped ``[N, embed_dim]``
- ``projector``: Projection head with output width matching ``projection_dim``
- ``corinfomax_loss``: :class:`~stable_pretraining.losses.CorInfoMaxLoss`

**Batch and Evaluation Contract:**

Training uses ``stage="fit"`` with the module in training mode and exactly two
view dictionaries, each containing an ``image`` tensor. Views can be provided
under ``views`` as a sequence or mapping, or as direct named view dictionaries.
If labels are supplied, both views must contain them.

The output contains view-major ``embedding`` and optional ``label`` tensors;
training also returns scalar ``loss`` and raw ``projection`` tensors. Each view
passes through the encoder separately to preserve its BatchNorm statistics.
The loss normalizes projections by default and stores detached running means
and covariances as checkpoint buffers.

Evaluation accepts a single ``image`` dictionary or two views and bypasses the
projector and loss, preserving their running statistics. Supported stages are
``fit``, ``validate``, ``test``, and ``predict``.

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.Module
      forward: stable_pretraining.forward.corinfomax
      backbone: ...
      projector: ...  # Must output 64-dimensional vectors.
      corinfomax_loss:
        _target_: stable_pretraining.losses.CorInfoMaxLoss
        projection_dim: 64
        sim_coeff: 250.0
        cov_coeff: 1.0
        mean_momentum: 0.01
        covariance_momentum: 0.01
        initial_covariance: 1.0
        epsilon: 1.0e-8
        normalize: true

For a pre-wired method class, use
:class:`~stable_pretraining.methods.CorInfoMax`. The complete CIFAR-10 recipe
is in ``benchmarks/cifar10/corinfomax-resnet18.py``.

Barlow Twins
~~~~~~~~~~~~

.. autofunction:: barlow_twins

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``barlow_loss``: Barlow Twins loss function

**Key Features:**

- Reduces redundancy between embedding components
- Makes cross-correlation matrix close to identity
- No negative pairs or momentum encoder needed

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.barlow_twins
      backbone: ...
      projector: ...
      barlow_loss:
        _target_: stable_pretraining.losses.BarlowTwinsLoss
        lambda_: 0.005

SigLIP
~~~~~~

.. autofunction:: siglip

**Required Module Attributes:**

- ``vision_model``: Image encoder returning ``image_embeds`` or ``pooler_output``
- ``text_model``: Text encoder returning ``text_embeds`` or ``pooler_output``
- ``siglip_loss``: SigLIP loss function

**Expected Batch Keys:**

- ``image``: Image tensor passed to the vision model
- ``tokenized_prompt``: Token ids passed to the text model
- ``attention_mask``: Optional text attention mask

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.siglip
      vision_model: ...
      text_model: ...
      siglip_loss:
        _target_: stable_pretraining.losses.SigLIPLoss
        normalize: false  # the forward function already normalizes

IWM
~~~

.. autofunction:: iwm

**Required Module Attributes:**

- ``encoder``: ``TeacherStudentWrapper`` around a ``MaskedEncoder``, with the teacher as the EMA target
- ``predictor``: ``FlexibleTransformer`` whose mask tokens are conditioned on the action through ``query_cond_net``
- ``masking``: ``IJEPAMasking`` sampling the masked blocks
- ``embed_dim``: Encoder embedding dimension

**Key Features:**

- Predicts the teacher's representation of a target view from a masked, corrupted source view
- Conditions the prediction on the action between the views, built by ``IWMAction``
- Uses ``TeacherStudentCallback`` for EMA updates; the ``IWM`` class wires all attributes

Point-JEPA
~~~~~~~~~~

.. autofunction:: point_jepa

CPLearn
~~~~~~~

.. autofunction:: cplearn

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: :class:`~stable_pretraining.methods.cplearn.CPLearnProjector` (linear + batch norm + tanh, matched against a frozen random code dictionary)
- ``cplearn_loss``: CPLearn loss (invariance + uniform prior matching)

**Key Features:**

- Frozen dictionary of random +/-1 codes; the projector outputs code logits
- No stop-gradient, momentum encoder, predictor or clustering step
- Larger dictionaries (``dictionary_size`` much larger than ``projector_dim``) decorrelate and cluster the embeddings

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.cplearn
      backbone: ...
      projector:
        _target_: stable_pretraining.methods.cplearn.CPLearnProjector
        in_dim: 512
        projector_dim: 2048
        dictionary_size: 16384
      cplearn_loss:
        _target_: stable_pretraining.losses.CPLearnLoss
        beta: 1.0

λ-JEPA
~~~~~~

.. autofunction:: lambda_jepa

**Required Module Attributes:**

- ``backbone``: Feature extraction network, or a ``TeacherStudentWrapper`` for the EMA target
- ``projector``: Projection head, wrapped like ``backbone``
- ``sacreg_z``, ``sacreg_h``: SACReg losses on the view centers of the projections and of the backbone features
- ``slice_step``: Long buffer counting the steps, which seeds the SACReg bases
- ``w_inv``, ``beta_z``, ``beta_h``: Weights of the invariance and SACReg terms

**Key Features:**

- Invariance between two or more views, pairwise or to an EMA target
- SACReg pushes the view centers toward an isotropic Gaussian on random orthonormal bases
- No negative pairs needed

LFR
~~~

.. autofunction:: lfr

**Required Module Attributes:**

- ``backbone``: Encoder returning ``[B, E]`` embeddings
- ``projectors``: ``nn.ModuleList`` of frozen random target networks
- ``predictors``: ``nn.ModuleList`` with one prediction head per projector
- ``lfr_loss``: Batch-wise Barlow Twins loss

**Key Features:**

- Single, unaugmented view per sample
- Targets come from frozen, randomly initialized projectors
- Sample-wise (``B x B``) redundancy reduction instead of feature-wise
- Use :class:`stable_pretraining.LFR` for the paper's alternating encoder/predictor schedule

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.LFR
      encoder_name: resnet18
      low_resolution: true
      num_projectors: 40
      predictor_epochs: 5

SimDINOv2
~~~~~~~~~

.. autofunction:: simdinov2

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` around a timm ViT built with ``dynamic_img_size=True``
- ``cls_head``: ``TeacherStudentWrapper`` around the CLS projection head (ends in ``L2Norm``)
- ``patch_head``: ``TeacherStudentWrapper`` around the patch projection head (ends in ``L2Norm``)
- ``mask_token``: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
- ``simdinov2_loss``: ``SimDINOv2Loss`` (compression + coding-rate expansion + masked patches)

**Key Features:**

- No prototypes, softmax, centering or Sinkhorn-Knopp
- Coding-rate regularizer on the student's global views prevents collapse
- Shares its training step with the ``SimDINOv2`` method class
- Requires ``TeacherStudentCallback`` for the EMA teacher

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.simdinov2
      backbone:
        _target_: stable_pretraining.TeacherStudentWrapper
        student:
          _target_: timm.create_model
          model_name: vit_small_patch16_224
          num_classes: 0
          dynamic_img_size: true
      cls_head: ...
      patch_head: ...
      mask_token: ...
      simdinov2_loss:
        _target_: stable_pretraining.losses.SimDINOv2Loss
        eps: 0.05

    callbacks:
      - _target_: stable_pretraining.callbacks.TeacherStudentCallback

DCL
~~~

.. autofunction:: dcl

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head for embedding transformation
- ``dcl_loss``: Decoupled contrastive loss function

**Key Features:**

- Excludes positive pairs and self-similarities from the loss denominator.
- Requires exactly two augmented views during training.
- Supports single-view feature extraction during evaluation.
- Uses negatives from all distributed ranks; the loss can be negative.

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.dcl
      backbone:
        _target_: stable_pretraining.backbone.from_torchvision
        model_name: resnet18
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 512
            out_features: 2048
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 128
      dcl_loss:
        _target_: stable_pretraining.losses.DCLLoss
        temperature: 0.1

SSL-EY
~~~~~~

.. autofunction:: ssley

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``ssley_loss``: SSL-EY loss (unconstrained stochastic CCA objective)

**Key Features:**

- Centered two-view covariance objective, ``-2 trace(C) + trace(V @ V)``
- Labels never enter the SSL objective; evaluation skips the projector
- Covariance arithmetic is promoted to FP32 by default under mixed precision

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.ssley
      backbone: ...
      projector: ...
      ssley_loss:
        _target_: stable_pretraining.losses.SSLEYLoss
        force_float32: true

TWIST
~~~~~

.. autofunction:: twist

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Classification head ending with ``BatchNorm1d(C, affine=False)``
- ``twist_loss``: TWIST loss function

**Key Features:**

- Classifies both views into ``C`` latent classes with a shared network
- Consistency, sharpness and diversity terms in a single loss
- No negative pairs, stop-gradient or momentum encoder needed

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.twist
      backbone: ...
      projector:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 2048
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 4096
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
            affine: false
      twist_loss:
        _target_: stable_pretraining.losses.TWISTLoss
        sharpness_weight: 1.0
        diversity_weight: 1.0

Alignment and Uniformity
~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: align_uniform

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``align_uniform_loss``: Alignment and uniformity loss function

**Key Features:**

- Replaces the contrastive loss with two terms on L2-normalized embeddings
- Alignment pulls positive pairs together
- Uniformity spreads samples over the unit hypersphere
- Exactly two views are required

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.align_uniform
      backbone: ...
      projector: ...
      align_uniform_loss:
        _target_: stable_pretraining.losses.AlignUniformLoss
        alpha: 2.0
        t: 2.0

DenseCL
~~~~~~~

.. autofunction:: densecl

**Required Module Attributes:**

- ``backbone``: Online encoder returning spatial feature maps ``[B, C, H, W]``.
- ``momentum_backbone``: Momentum (EMA) copy of the backbone.
- ``global_projector``: Online global projection head operating on pooled features.
- ``local_projector``: Online dense projection head operating on spatial features.
- ``momentum_global_projector``: Momentum copy of the global projection head.
- ``momentum_local_projector``: Momentum copy of the dense projection head.
- ``densecl_loss``: :class:`~stable_pretraining.losses.DenseCLLoss` instance.
- ``momentum``: Momentum coefficient used to update the momentum encoder and projection heads.

**Queue Management:**

DenseCL uses two ``OnlineQueue`` callbacks to store global and dense
momentum keys:

- ``densecl_global_queue``: stores global momentum keys.
- ``densecl_dense_queue``: stores dense momentum keys.

For a ``DenseCL`` method instance, the queues are initialized by the
method class, and their size is configured through ``queue_length`` in
``DenseCL.__init__``.

For a plain ``spt.Module``, the forward function finds or creates the
corresponding ``OnlineQueue`` callbacks. These queues are created when
a Trainer is attached, so the forward function must be called through
the training workflow. Their length is configured through
``hparams.queue_length``, which defaults to 65536 when this attribute
is not provided.

The queues are updated with momentum keys during training.

**Key Features:**

- Combines a global contrastive loss with a dense, per-location contrastive loss.
- Computes keys using the momentum backbone and momentum projection heads.
- Updates the momentum encoder and projection heads using exponential
  moving averages inside the forward function.
- Uses global and dense queues to provide negative keys from previous steps.
- Under DDP, gathers keys across ranks before updating the queues.
- Requires exactly two augmented views during training.
- Does not require the queue length to be divisible by twice the global batch size.
- Returns the global and dense queue callback outputs under
  ``densecl_global_queue`` and ``densecl_dense_queue``.

Supervised
~~~~~~~~~~

.. autofunction:: supervised

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``classifier``: Classification head

**Key Features:**

- Standard supervised learning
- Cross-entropy loss for classification
- Useful for baseline comparisons

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.supervised
      backbone: ...
      classifier:
        _target_: torch.nn.Linear
        in_features: 2048
        out_features: 1000

CAPI
~~~~

.. autofunction:: capi

LeWorldModel
~~~~~~~~~~~~

.. autofunction:: lewm

**Required Module Attributes:**

- ``model``: Action-conditioned world model
- ``history_size``: Number of context timesteps
- ``num_preds``: Prediction offset
- ``loss_fn``: LeWMLoss instance

**Key Features:**

- Prediction in latent space
- SIGReg regularization
- Gradients through context and target embeddings
- Per-GPU SIGReg batch statistics under DDP

LeHami
~~~~~~

.. autofunction:: lehami

**Required Module Attributes:**

- ``encoder``: Maps frames to features
- ``projector``: Maps features to positions ``q``
- ``flow``: :class:`~stable_pretraining.methods.lehami.SeparableHamiltonianFlow`
- ``lehami_loss``: :class:`~stable_pretraining.losses.LeHamiLoss`
- ``action_encoder`` (optional): Maps actions to the flow's action embedding

COSTAR
~~~~~~

.. autofunction:: costar

Local DIM
~~~~~~~~~

.. autofunction:: local_dim

**Required Module Attributes:**

- ``backbone``: ``HiddenStateExtractor`` wrapping the encoder
- ``local_layer``: Name of the hooked layer providing the local feature map
- ``dim_critic``: Critic scoring global/local pairs (``LocalGlobalCritic``)
- ``dim_loss``: ``LocalDIMLoss``
- ``prior_loss`` / ``prior_weight`` (optional): ``DIMPriorLoss`` and its weight

**Key Features:**

- Single view per image, no data augmentation required
- Jensen-Shannon mutual information between the global feature and every local feature
- Optional adversarial matching of the global feature to a uniform prior
- Only the local objective of Deep InfoMax; the global objective is not implemented

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.local_dim
      backbone:
        _target_: stable_pretraining.backbone.HiddenStateExtractor
        backbone: ...
        module_names: [layer1]
      local_layer: layer1
      dim_critic:
        _target_: stable_pretraining.backbone.LocalGlobalCritic
        local_channels: 128
        global_dim: 64
      dim_loss:
        _target_: stable_pretraining.losses.LocalDIMLoss

JEM
~~~

.. autofunction:: jem

EquiMod
~~~~~~~

.. autofunction:: equimod

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head for the invariance loss
- ``simclr_loss``: NT-Xent loss for the invariance term
- ``equi``: :class:`~stable_pretraining.methods.equimod.EquivarianceModule`
  (equivariance projector, parameter projector, predictor, loss weight)
- ``equi_loss``: NT-Xent loss for the equivariance term

**Key Features:**

- SimCLR invariance plus an augmentation-equivariance objective
- Predictor conditioned on the recorded augmentation parameters
- Needs three views per sample: ``[un-augmented, augmented, augmented]``
- Run by the :class:`~stable_pretraining.methods.equimod.EquiMod` method
  class when it is called with a batch dict and a stage
- Under DDP both NT-Xent terms use negatives gathered from all ranks;
  batch-norm statistics stay per GPU unless ``SyncBatchNorm`` is used

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.equimod
      backbone: ...
      projector: ...
      simclr_loss:
        _target_: stable_pretraining.losses.NTXEntLoss
        temperature: 0.5
      equi:
        _target_: stable_pretraining.methods.equimod.EquivarianceModule
        embed_dim: 512
        projector_dims: [2048, 2048, 128]
      equi_loss:
        _target_: stable_pretraining.losses.NTXEntLoss
        temperature: 0.2

TS2Vec
~~~~~~

.. autofunction:: ts2vec

**Required Module Attributes:**

- ``backbone``: Time-series encoder mapping ``[B, T, C]`` to ``[B, T, D]``
- ``ts2vec_loss``: :class:`~stable_pretraining.losses.TS2VecLoss`
- ``averaged_backbone`` (optional): evaluation encoder, updated by
  :class:`~stable_pretraining.callbacks.TS2VecAveraging`

Instance negatives are **local to each rank**, including under DDP. Embeddings
are not gathered across ranks; DDP averages parameter gradients. For a per-rank
batch of B series, each timestamp anchor has 2(B - 1) instance negatives.
Increasing the world size at a fixed per-rank batch size does not enlarge this
pool. A per-rank batch size of one therefore has zero instance contrast, while
temporal contrast can still contribute.

Reproducible UCR comparisons and the two-process CPU DDP test command are in
``benchmarks/ts2vec/README.md`` in the repository.

Prototypical Contrastive Learning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: pcl

RotNet
~~~~~~

.. autofunction:: rotnet

**Required Module Attributes:**

- ``backbone``: Feature extractor (may return a feature map)
- ``rotation_head``: Maps backbone features to one logit per rotation
- ``rotnet_loss``: Rotation-classification loss, e.g. ``torch.nn.CrossEntropyLoss()``
- ``rotations`` (optional): Angles in degrees, default ``(0, 90, 180, 270)``

**Key Features:**

- Single view per image; the four rotations are built inside the forward
  function, so the data pipeline only needs crop and flip
- Probes see features of the unrotated images only
- No cross-sample loss terms, so nothing is gathered under DDP

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.methods.RotNet
      encoder_name: nin
      num_blocks: 4
      feature_block: 2

DirectCLR
~~~~~~~~~

.. autofunction:: directclr

Required module attributes: ``backbone``, ``subspace_dim`` and
``directclr_loss``. See :doc:`../directclr` for usage and the
`ImageNet-100 results <https://github.com/galilai-group/stable-pretraining/blob/main/benchmarks/imagenet100/RESULTS.md>`_
for evaluation protocols and matched controls.

Spectral Contrastive Learning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: spectral

Compose the same dictionary training interface used by ``spt.SpectralCL`` with
custom components:

.. code-block:: python

    import stable_pretraining as spt

    module = spt.Module(
        forward=spt.forward.spectral,
        backbone=backbone,
        projector=projector,
        spectral_loss=spt.losses.SpectralContrastiveLoss(mu=10.0),
        optim={"optimizer": {"type": "SGD", "lr": 0.06}},
    )

FLIP
~~~~

.. autofunction:: flip

See :doc:`../flip` for the text-encoder contract, training modes, and COCO example.

Sub-JEPA
~~~~~~~~

.. autofunction:: subjepa

**Required Module Attributes:**

- ``backbone``: Observation encoder returning a flat latent vector per observation
- ``predictor``: Causal predictor taking latent and action histories
- ``subjepa_loss``: :class:`~stable_pretraining.losses.SubJEPALoss`

Training batches contain ``image`` with shape ``[batch, time, ...]`` and
``action`` with shape ``[batch, time - 1, action_dim]``. The function returns
next-latent predictions, embeddings, and loss components. Targets remain
differentiable. Without actions, evaluation returns observation embeddings.

SCE
~~~

.. autofunction:: sce

**Required Module Attributes:**

- ``backbone``: Student/teacher encoder wrapper
- ``projector``: Student/teacher projection head
- ``sce_loss``: Similarity Contrastive Estimation loss
- ``queue``: Queue of previously generated teacher representations

During training, the queue is updated automatically after computing the loss.
In distributed training, teacher keys are gathered across ranks so that all
ranks maintain the same queue. Distributed batches must have equal sizes.

MMCR
~~~~

.. autofunction:: mmcr

See :doc:`../guides/mmcr` for the loss, batch layout and example.

LeVLJEPA
~~~~~~~~

.. autofunction:: levljepa

See :doc:`../guides/levljepa` for encoder contracts, objective, training and
distributed validation.

SimCo
~~~~~

.. autofunction:: simco

Requires ``backbone``, ``projector``, and ``simco_loss`` (``SimCoLoss``).

DIET
~~~~

.. autofunction:: diet

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``index_classifier``: Bias-free linear classifier with one output per training example
- ``num_samples``: Number of training examples / index classes
- ``label_smoothing``: Cross-entropy label-smoothing value

**Input batch:** ``image`` and, during training, stable ``sample_idx``; ``label`` is
passed through for downstream evaluation callbacks.

RC-aux
~~~~~~

.. autofunction:: rcaux

**Required Module Attributes:**

- ``world_model``: A module that returns trajectory embeddings with shape
  ``(batch, time, embedding_dim)`` and open-loop predictions with shape
  ``(batch, horizon, embedding_dim)``.
- ``rcaux_loss``: A
  :class:`~stable_pretraining.losses.RCauxLoss` instance configured for the
  world model's embedding dimension and maximum planning horizon.
- ``context_index``: Optional index of the first encoded target aligned with
  the prediction at horizon one.

**Example:**

.. code-block:: python

    import stable_pretraining as spt
    from stable_pretraining.forward import rcaux
    from stable_pretraining.losses import RCauxLoss

    module = spt.Module(
        forward=rcaux,
        world_model=world_model,
        rcaux_loss=RCauxLoss(embedding_dim=256, max_horizon=5),
        context_index=4,
        optim={"optimizer": {"type": "AdamW", "lr": 3e-4}},
    )

The world model remains architecture-specific. RC-aux adds multi-horizon
prediction supervision and a budget-conditioned reachability objective to its
outputs. During evaluation, only the ``embedding`` output is required.

Custom Forward Functions
------------------------

You can create custom forward functions for new SSL methods:

.. code-block:: python

    def custom_ssl_forward(self, batch, stage):
        """Custom SSL method forward function.

        Args:
            self: Module instance with access to all attributes
            batch: Dict containing 'image' and other data
            stage: One of 'train', 'val', or 'test'

        Returns:
            Dict with at least 'loss' key during training
        """
        out = {}

        # Extract features
        out["embedding"] = self.backbone(batch["image"])

        if self.training:
            # Your custom SSL logic here
            proj = self.projector(out["embedding"])

            # Compute custom loss
            out["loss"] = self.custom_loss(proj)

        return out

**Requirements for Custom Functions:**

1. **Signature**: Must accept ``(self, batch, stage)``
2. **Return**: Dictionary with ``"loss"`` key during training (this is the only hardcoded requirement)
3. **Training Mode**: Check ``self.training`` or ``stage == "train"``
4. **Outputs**: You can return any other keys you want (embeddings, projections, logits, etc.) with any names you choose

**Important Note on Output Keys:**

The keys you use in the output dictionary (like ``"embedding"``, ``"logits"``, etc.) are not hardcoded requirements, but they serve as references for callbacks. For example:

- If you return ``out["embedding"]``, callbacks can access it via ``outputs["embedding"]``
- If you return ``out["features"]``, callbacks would access ``outputs["features"]``
- The OnlineProbe callback expects its ``input`` parameter to match one of your output keys

This allows flexible integration between your forward function and various callbacks.

**Example: Connecting Forward Outputs to Callbacks**

.. code-block:: yaml

    module:
      forward: my_custom_forward
      # Forward function returns: {"loss": ..., "my_features": ..., "my_projection": ...}

    callbacks:
      - _target_: stable_pretraining.callbacks.OnlineProbe
        name: probe1
        input: my_features  # References the "my_features" key from forward output
        target: label

      - _target_: stable_pretraining.callbacks.OnlineKNN
        name: knn1
        input: my_projection  # References the "my_projection" key from forward output
        target: label

The callback's ``input`` parameter must match the key name you chose in your forward function

Integration with Module
-----------------------

The forward function becomes the ``forward`` method of the Module:

.. code-block:: python

    class Module(pl.LightningModule):
        def __init__(self, forward, **kwargs):
            # Bind the forward function to this instance
            self.forward = forward.__get__(self, self.__class__)

        def training_step(self, batch, batch_idx):
            # Forward function is called here
            state = self(batch, stage="train")
            return state["loss"]

This design allows maximum flexibility while keeping the implementation clean and modular.

See Also
--------

- :doc:`losses` - Loss functions used by forward functions
- :doc:`module` - The Module class that uses forward functions
- :doc:`data` - Data utilities including ``fold_views``
