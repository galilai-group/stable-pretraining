.. _method-dino:

DINO
====

.. currentmodule:: stable_pretraining.methods

Distills an EMA teacher's centered, sharpened prototype distribution on global crops into a student that sees global and local crops.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`caron2021emerging` (`Caron et al., 2021 <https://arxiv.org/abs/2104.14294>`__)
- **Class:** :class:`stable_pretraining.methods.DINO`
- **Forward function:** :func:`stable_pretraining.forward.dino`
- **Losses:** :class:`~stable_pretraining.losses.DINOv1Loss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/dino/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DINO
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.dino
