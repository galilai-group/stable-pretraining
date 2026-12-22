.. _method-pmsn:

PMSN
====

.. currentmodule:: stable_pretraining.methods

MSN with the mean-entropy term replaced by a KL divergence to an arbitrary (by default power-law) prior over prototypes.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`assran2023hidden` (`Assran et al., 2023 <https://arxiv.org/abs/2210.07277>`__)
- **Class:** :class:`stable_pretraining.methods.PMSN`
- **Forward function:** :func:`stable_pretraining.forward.msn`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/pmsn/``

Method class
------------

.. autoclass:: stable_pretraining.methods.PMSN
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs
