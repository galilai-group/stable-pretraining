Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: TeacherStudentWrapper around the backbone
- ``projector``: TeacherStudentWrapper around the projector
- ``predictor``: Online network predictor
- ``mec_loss``: MEC loss function

**Key Features:**

- Same student/EMA-teacher architecture as BYOL
- Maximizes the entropy (coding length) of the representation instead of
  only aligning views
- Optional ``1/λ`` warm-up via ``mec_warmup_epochs`` keeps the Taylor
  expansion convergent early in training
- ``MECLoss(symmetric=True)`` symmetrizes the cross-correlation, which
  prevents a collapse we observed with the paper's objective at small scale
  (CIFAR-10, ResNet-18, batch 256)

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.mec
      backbone: ...
      projector: ...
      predictor: ...
      mec_loss:
        _target_: stable_pretraining.losses.MECLoss
        eps: 64.0
        order: 4
        symmetric: false  # true recommended for small-scale training
      mec_warmup_epochs: 10
