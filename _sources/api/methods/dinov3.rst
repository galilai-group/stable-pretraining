.. _method-dinov3:

DINOv3
======

.. currentmodule:: stable_pretraining.methods

DINOv2-style CLS and masked-patch self-distillation with Sinkhorn-Knopp targets, plus register tokens and a KoLeo spreading penalty.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`simeoni2025dinov3` (`Siméoni et al., 2025 <https://arxiv.org/abs/2508.10104>`__)
- **Class:** :class:`stable_pretraining.methods.DINOv3`
- **Forward function:** :func:`stable_pretraining.forward.dinov3`
- **Losses:** :class:`~stable_pretraining.losses.DINOv2Loss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/dinov3/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DINOv3
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.dinov3
