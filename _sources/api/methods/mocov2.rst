.. _method-mocov2:

MoCov2
======

.. currentmodule:: stable_pretraining.methods

Contrasts a query from the online encoder with its momentum-encoder key against a FIFO queue of past keys (InfoNCE), with the MoCo v2 MLP head.

- **Family:** Contrastive
- **Paper:** :cite:`chen2020improved` (`Chen et al., 2020 <https://arxiv.org/abs/2003.04297>`__)
- **Class:** :class:`stable_pretraining.methods.MoCov2`
- **Forward function:** :func:`stable_pretraining.forward.mocov2`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/mocov2/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MoCov2
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.mocov2
