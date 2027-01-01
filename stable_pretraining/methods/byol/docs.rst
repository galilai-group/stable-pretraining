Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Online network backbone
- ``projector``: Online network projector
- ``predictor``: Online network predictor
- ``target_backbone``: Target network backbone (momentum encoder)
- ``target_projector``: Target network projector

**Key Features:**

- Uses momentum encoder for target network
- No negative pairs required
- MSE loss between predictions and targets

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.byol
      backbone: ...
      projector: ...
      predictor:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 256
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 4096
            out_features: 256
