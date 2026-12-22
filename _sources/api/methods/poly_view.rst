.. _method-poly_view:

Poly-View
=========

.. currentmodule:: stable_pretraining.methods

Generalizes two-view contrastive learning to M views per sample, contrasting all views of the same instance jointly.

- **Family:** Contrastive
- **Paper:** :cite:`shidani2024polyview` (`Shidani et al., 2024 <https://arxiv.org/abs/2403.05490>`__)
- **Class:** :class:`stable_pretraining.methods.PolyView`
- **Forward function:** :func:`stable_pretraining.forward.poly_view`
- **Losses:** :class:`~stable_pretraining.losses.PVCLoss`, :class:`~stable_pretraining.losses.SufficientStatisticsLoss`
- **Source:** ``stable_pretraining/methods/poly_view/``

Method class
------------

.. autoclass:: stable_pretraining.methods.PolyView
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.poly_view

Components
----------

.. autoclass:: stable_pretraining.losses.PVCLoss
   :members:

.. autoclass:: stable_pretraining.losses.SufficientStatisticsLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
