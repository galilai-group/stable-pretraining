.. _method-msf:

MSF
===

.. currentmodule:: stable_pretraining.methods

BYOL-style prediction of a momentum target, pulled toward the mean of the target's nearest neighbours in a memory bank of past targets.

- **Family:** Contrastive
- **Paper:** :cite:`koohpayegani2021mean` (`Koohpayegani et al., 2021 <https://arxiv.org/abs/2105.07269>`__)
- **Class:** :class:`stable_pretraining.methods.MSF`
- **Forward function:** :func:`stable_pretraining.forward.msf`
- **Losses:** :class:`~stable_pretraining.losses.MSFLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/msf/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MSF
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.msf

Components
----------

.. autoclass:: stable_pretraining.losses.MSFLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` backbone (student + EMA teacher)
- ``projector``: ``TeacherStudentWrapper`` projector
- ``predictor``: Student-only predictor
- ``queue``: ``UnsortedQueue`` memory bank of teacher projections
- ``msf_loss``: ``MSFLoss`` with the number of nearest neighbours ``topk``

**Key Features:**

- BYOL-style EMA teacher, no negative pairs
- Target is the mean of the ``topk`` nearest neighbours in the memory bank
- Asymmetric loss: only the target view's embedding is added to the bank before the search
- Under DDP the targets of all ranks are gathered before they are enqueued, so the memory bank is global

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.msf
      backbone: ...
      projector: ...
      predictor: ...
      queue:
        _target_: stable_pretraining.callbacks.queues.UnsortedQueue
        max_length: 16384
        shape: [256]
      msf_loss:
        _target_: stable_pretraining.losses.MSFLoss
        topk: 5
