.. _method-resa:

ReSA
====

.. currentmodule:: stable_pretraining.methods

Contrastive learning against soft targets that Sinkhorn-Knopp builds from the similarities between student and EMA-teacher encoder features of a weakly augmented view.

- **Family:** Contrastive
- **Paper:** :cite:`weng2025clustering` (`Weng et al., 2025 <https://arxiv.org/abs/2501.18452>`__)
- **Class:** :class:`stable_pretraining.methods.ReSA`
- **Forward function:** :func:`stable_pretraining.forward.resa`
- **Losses:** :class:`~stable_pretraining.losses.ReSALoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/resa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.ReSA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.resa

Components
----------

.. autoclass:: stable_pretraining.losses.ReSALoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` around the encoder
- ``projector``: ``TeacherStudentWrapper`` around the projector
- ``resa_loss``: ``ReSALoss`` instance

**Key Features:**

- Soft labels from Sinkhorn-Knopp on the student-teacher similarities of the
  first view, which should be the weakly augmented one
- Cross-entropy between the soft labels and the cross-view projection
  similarities; identity labels recover InfoNCE
- Returns the detached soft labels as ``resa_assignment`` for monitoring

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.resa
      backbone:
        _target_: stable_pretraining.TeacherStudentWrapper
        student: ...
        base_ema_coefficient: 0.996
      projector:
        _target_: stable_pretraining.TeacherStudentWrapper
        student: ...
        base_ema_coefficient: 0.996
      resa_loss:
        _target_: stable_pretraining.losses.ReSALoss
        temperature: 0.4
