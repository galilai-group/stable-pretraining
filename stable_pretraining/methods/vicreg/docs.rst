Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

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
