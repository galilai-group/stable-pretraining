.. _method-mec:

MEC
===

.. currentmodule:: stable_pretraining.methods

BYOL-style online and EMA target networks trained to maximize the coding length of the cross-view correlation, a Taylor-series estimate of the representation entropy.

- **Family:** Contrastive
- **Paper:** :cite:`liu2022self` (`Liu et al., 2022 <https://arxiv.org/abs/2210.11464>`__)
- **Class:** :class:`stable_pretraining.methods.MEC`
- **Forward function:** :func:`stable_pretraining.forward.mec`
- **Losses:** :class:`~stable_pretraining.losses.MECLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/mec/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MEC
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.mec

Components
----------

.. autoclass:: stable_pretraining.losses.MECLoss
   :members:

Notes
-----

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
