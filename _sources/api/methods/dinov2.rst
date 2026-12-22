.. _method-dinov2:

DINOv2
======

.. currentmodule:: stable_pretraining.methods

Combines DINO's CLS self-distillation with iBOT's masked-patch self-distillation, both with Sinkhorn-Knopp balanced teacher targets.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`oquab2024dinov2` (`Oquab et al., 2024 <https://arxiv.org/abs/2304.07193>`__)
- **Class:** :class:`stable_pretraining.methods.DINOv2`
- **Forward function:** :func:`stable_pretraining.forward.dinov2`
- **Losses:** :class:`~stable_pretraining.losses.DINOv2Loss`, :class:`~stable_pretraining.losses.iBOTPatchLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/dinov2/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DINOv2
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward functions
-----------------

.. autofunction:: stable_pretraining.forward.dinov2

.. autofunction:: stable_pretraining.forward.dinov2_hf
