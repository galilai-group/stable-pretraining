.. _method-equimod:

EquiMod
=======

.. currentmodule:: stable_pretraining.methods

Adds to SimCLR an equivariance module that predicts each augmented view's embedding from the un-augmented image and the augmentation parameters, trained with a second NT-Xent loss.

- **Family:** Contrastive
- **Paper:** :cite:`devillers2023equimod` (`Devillers & Lefort, 2023 <https://arxiv.org/abs/2211.01244>`__)
- **Class:** :class:`stable_pretraining.methods.EquiMod`
- **Forward function:** :func:`stable_pretraining.forward.equimod`
- **Losses:** :class:`~stable_pretraining.losses.NTXEntLoss`
- **Source:** ``stable_pretraining/methods/equimod/``

Method class
------------

.. autoclass:: stable_pretraining.methods.EquiMod
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.equimod

Components
----------

.. autoclass:: stable_pretraining.methods.equimod.EquivarianceModule
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
