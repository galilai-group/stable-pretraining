.. _method-simclr:

SimCLR
======

.. currentmodule:: stable_pretraining.methods

Maximizes agreement between two augmented views of each image with the NT-Xent contrastive loss over a projection head.

- **Family:** Contrastive
- **Paper:** :cite:`chen2020simple` (`Chen et al., 2020 <https://arxiv.org/abs/2002.05709>`__)
- **Class:** :class:`stable_pretraining.methods.SimCLR`
- **Forward function:** :func:`stable_pretraining.forward.simclr`
- **Losses:** :class:`~stable_pretraining.losses.NTXEntLoss`
- **Source:** ``stable_pretraining/methods/simclr/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SimCLR
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.simclr

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
