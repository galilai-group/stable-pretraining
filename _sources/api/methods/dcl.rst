.. _method-dcl:

DCL
===

.. currentmodule:: stable_pretraining.methods

Two-view contrastive learning whose loss denominator contains only negative pairs, removing the positive from the partition function.

- **Family:** Contrastive
- **Paper:** :cite:`yeh2022decoupled` (`Yeh et al., 2022 <https://arxiv.org/abs/2110.06848>`__)
- **Class:** :class:`stable_pretraining.methods.DCL`
- **Forward function:** :func:`stable_pretraining.forward.dcl`
- **Losses:** :class:`~stable_pretraining.losses.DCLLoss`
- **Source:** ``stable_pretraining/methods/dcl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DCL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.dcl

Components
----------

.. autoclass:: stable_pretraining.losses.DCLLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
