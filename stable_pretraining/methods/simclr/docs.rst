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
