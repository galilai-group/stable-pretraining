.. _method-jem:

JEM
===

.. currentmodule:: stable_pretraining.methods

Patch-level self-distillation that aligns student and EMA-teacher patch distributions on aligned crops, with global and structural regularizers against collapse.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`seitzer2026scalable` (`Seitzer et al., 2026 <https://arxiv.org/abs/2610.10013>`__)
- **Class:** :class:`stable_pretraining.methods.JEM`
- **Forward function:** :func:`stable_pretraining.forward.jem`
- **Losses:** :class:`~stable_pretraining.losses.JEMLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/jem/``

Method class
------------

.. autoclass:: stable_pretraining.methods.JEM
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.jem

Components
----------

.. autoclass:: stable_pretraining.losses.JEMLoss
   :members:
