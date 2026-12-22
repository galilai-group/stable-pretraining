.. _method-densecl:

DenseCL
=======

.. currentmodule:: stable_pretraining.methods

MoCo v2-style global contrast combined with a dense per-location contrast between matched feature-map locations of two views.

- **Family:** Contrastive
- **Paper:** :cite:`wang2021dense` (`Wang et al., 2021 <https://arxiv.org/abs/2011.09157>`__)
- **Class:** :class:`stable_pretraining.methods.DenseCL`
- **Forward function:** :func:`stable_pretraining.forward.densecl`
- **Losses:** :class:`~stable_pretraining.losses.DenseCLLoss`
- **Callbacks (forward-function form):** ``OnlineQueue``
- **Source:** ``stable_pretraining/methods/densecl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DenseCL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.densecl

Components
----------

.. autoclass:: stable_pretraining.losses.DenseCLLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
