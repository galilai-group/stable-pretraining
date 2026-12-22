.. _method-msn:

MSN
===

.. currentmodule:: stable_pretraining.methods

Matches the prototype assignment of a randomly masked view to the Sinkhorn-Knopp balanced assignment of an unmasked view from an EMA teacher, with mean-entropy maximisation.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`assran2022masked` (`Assran et al., 2022 <https://arxiv.org/abs/2204.07141>`__)
- **Class:** :class:`stable_pretraining.methods.MSN`
- **Forward function:** :func:`stable_pretraining.forward.msn`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/msn/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MSN
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.msn
