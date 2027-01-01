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
