.. _method-directpred:

DirectPred
==========

.. currentmodule:: stable_pretraining.methods

BYOL whose linear predictor is not learned but set in closed form from the eigendecomposition of a running correlation estimate of the online projections.

- **Family:** Contrastive
- **Paper:** :cite:`tian2021understanding` (`Tian et al., 2021 <https://arxiv.org/abs/2102.06810>`__)
- **Class:** :class:`stable_pretraining.methods.DirectPred`
- **Forward function:** :func:`stable_pretraining.forward.directpred`
- **Losses:** :class:`~stable_pretraining.losses.BYOLLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/directpred/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DirectPred
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.directpred

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: TeacherStudentWrapper for feature extraction
- ``projector``: TeacherStudentWrapper for projection head
- ``predictor``: :class:`~stable_pretraining.backbone.DirectPredictor`
- ``byol_loss``: BYOL loss function

**Key Features:**

- BYOL training with an EMA target network (requires ``TeacherStudentCallback``)
- Linear predictor set in closed form from a running correlation of the online projections
- Predictor statistics are buffers, so they are checkpointed with the model

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.directpred
      backbone: ...
      projector: ...
      predictor:
        _target_: stable_pretraining.backbone.DirectPredictor
        dim: 128
        rho: 0.3
        eps: 0.1
      byol_loss:
        _target_: stable_pretraining.losses.BYOLLoss
