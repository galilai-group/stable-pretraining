.. _method-cmc:

CMC
===

.. currentmodule:: stable_pretraining.methods

Contrasts the luminance (L) and chrominance (ab) channels of CIE Lab images, each encoded by its own network, with a bidirectional InfoNCE loss and an optional memory bank of negatives.

- **Family:** Contrastive
- **Paper:** :cite:`tian2020contrastive` (`Tian et al., 2020 <https://arxiv.org/abs/1906.05849>`__)
- **Class:** :class:`stable_pretraining.methods.CMC`
- **Forward function:** :func:`stable_pretraining.forward.cmc`
- **Losses:** :class:`~stable_pretraining.losses.CLIPLoss`
- **Source:** ``stable_pretraining/methods/cmc/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CMC
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.cmc

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
