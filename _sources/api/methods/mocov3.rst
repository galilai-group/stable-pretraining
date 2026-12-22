.. _method-mocov3:

MoCov3
======

.. currentmodule:: stable_pretraining.methods

Symmetric InfoNCE between a predictor on the online encoder and the momentum encoder's projection of the other view, without a memory queue.

- **Family:** Contrastive
- **Paper:** :cite:`chen2021empirical` (`Chen et al., 2021 <https://arxiv.org/abs/2104.02057>`__)
- **Class:** :class:`stable_pretraining.methods.MoCov3`
- **Forward function:** :func:`stable_pretraining.forward.mocov3`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/mocov3/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MoCov3
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.mocov3
