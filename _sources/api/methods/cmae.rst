.. _method-cmae:

CMAE
====

.. currentmodule:: stable_pretraining.methods

Adds to masked pixel reconstruction a contrastive term that aligns the masked student view with an EMA teacher's embedding of a second view.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`huang2023contrastive` (`Huang et al., 2023 <https://arxiv.org/abs/2207.13532>`__)
- **Class:** :class:`stable_pretraining.methods.CMAE`
- **Forward function:** :func:`stable_pretraining.forward.cmae`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/cmae/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CMAE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.cmae
