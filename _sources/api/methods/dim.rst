.. _method-dim:

Local DIM (JSD)
===============

.. currentmodule:: stable_pretraining.methods

Maximizes a Jensen-Shannon estimate of the mutual information between an image's global feature and every location of an intermediate feature map, with an optional adversarial prior on the global feature.

- **Family:** Contrastive
- **Paper:** :cite:`hjelm2019learningdeeprepresentationsmutual` (`Hjelm et al., 2019 <https://arxiv.org/abs/1808.06670>`__)
- **Class:** :class:`stable_pretraining.methods.LocalDIM`
- **Forward function:** :func:`stable_pretraining.forward.local_dim`
- **Losses:** :class:`~stable_pretraining.losses.LocalDIMLoss`, :class:`~stable_pretraining.losses.DIMPriorLoss`
- **Source:** ``stable_pretraining/methods/dim/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LocalDIM
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.local_dim

Components
----------

.. autoclass:: stable_pretraining.losses.DIMPriorLoss
   :members:

.. autoclass:: stable_pretraining.losses.LocalDIMLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
