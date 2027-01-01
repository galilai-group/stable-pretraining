Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``barlow_loss``: Barlow Twins loss function

**Key Features:**

- Reduces redundancy between embedding components
- Makes cross-correlation matrix close to identity
- No negative pairs or momentum encoder needed

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.barlow_twins
      backbone: ...
      projector: ...
      barlow_loss:
        _target_: stable_pretraining.losses.BarlowTwinsLoss
        lambda_: 0.005
