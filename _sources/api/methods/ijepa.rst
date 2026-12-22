.. _method-ijepa:

I-JEPA
======

.. currentmodule:: stable_pretraining.methods

Predicts the EMA target encoder's representations of masked image blocks from a visible context block with a lightweight transformer predictor.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`assran2023self` (`Assran et al., 2023 <https://arxiv.org/abs/2301.08243>`__)
- **Class:** :class:`stable_pretraining.methods.IJEPA`
- **Forward function:** :func:`stable_pretraining.forward.ijepa`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/ijepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.IJEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.ijepa
