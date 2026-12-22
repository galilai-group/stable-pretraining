.. _method-sce:

SCE
===

.. currentmodule:: stable_pretraining.methods

Soft contrastive learning whose target mixes the one-hot positive with the momentum teacher's relational similarities to a queue of past keys.

- **Family:** Contrastive
- **Paper:** :cite:`denize2023similarity` (`Denize et al., 2023 <https://arxiv.org/abs/2111.14585>`__)
- **Class:** :class:`stable_pretraining.methods.SCE`
- **Forward function:** :func:`stable_pretraining.forward.sce`
- **Losses:** :class:`~stable_pretraining.losses.SCELoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/sce/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SCE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.sce

Components
----------

.. autoclass:: stable_pretraining.losses.SCELoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Student/teacher encoder wrapper
- ``projector``: Student/teacher projection head
- ``sce_loss``: Similarity Contrastive Estimation loss
- ``queue``: Queue of previously generated teacher representations

During training, the queue is updated automatically after computing the loss.
In distributed training, teacher keys are gathered across ranks so that all
ranks maintain the same queue. Distributed batches must have equal sizes.
