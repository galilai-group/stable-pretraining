.. _method-ressl:

ReSSL
=====

.. currentmodule:: stable_pretraining.methods

Trains a student on a strong view to match a momentum teacher's sharper similarity distribution over a queue of teacher projections.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`zheng2021ressl` (`Zheng et al., 2021 <https://arxiv.org/abs/2107.09282>`__)
- **Class:** :class:`stable_pretraining.methods.ReSSL`
- **Forward function:** :func:`stable_pretraining.forward.ressl`
- **Losses:** :class:`~stable_pretraining.losses.ReSSLLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/ressl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.ReSSL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.ressl

Components
----------

.. autoclass:: stable_pretraining.losses.ReSSLLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Teacher–student wrapper for feature extraction
- ``projector``: Teacher–student wrapper for projecting backbone features
- ``ressl_loss``: ReSSL relational cross-entropy loss
- ``queue``: ``UnsortedQueue`` prefilled with L2-normalized keys of the
  projection dimension

**Key Features:**

- Expects the weak teacher view at ``views[0]`` and the strong student
  view at ``views[1]``
- Matches student and teacher similarity distributions over a queue of
  teacher projections
- Gathers teacher projections across ranks during distributed training
  and appends them to the queue after computing the loss
- Uses ``TeacherStudentCallback`` for EMA updates. ``spt.Manager`` adds
  it automatically. When calling Lightning's ``Trainer.fit`` directly,
  register the callback on the trainer.

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.ressl
      backbone: ...  # ReSSLTeacherStudentWrapper
      projector: ...  # ReSSLTeacherStudentWrapper
      queue: ...  # UnsortedQueue prefilled with L2-normalized keys
      ressl_loss:
        _target_: stable_pretraining.losses.ReSSLLoss
        temperature_student: 0.1
        temperature_teacher: 0.05
