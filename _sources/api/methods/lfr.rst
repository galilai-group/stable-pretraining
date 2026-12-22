.. _method-lfr:

LFR
===

.. currentmodule:: stable_pretraining.methods

Learns from a single unaugmented view by predicting the outputs of frozen random projectors under a batch-wise Barlow Twins loss.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`sui2024lfr` (`Sui et al., 2024 <https://arxiv.org/abs/2310.07756>`__)
- **Class:** :class:`stable_pretraining.methods.LFR`
- **Forward function:** :func:`stable_pretraining.forward.lfr`
- **Losses:** :class:`~stable_pretraining.losses.BatchwiseBarlowTwinsLoss`
- **Source:** ``stable_pretraining/methods/lfr/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LFR
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.lfr

Components
----------

.. autoclass:: stable_pretraining.losses.BatchwiseBarlowTwinsLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
