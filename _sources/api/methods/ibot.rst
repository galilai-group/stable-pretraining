.. _method-ibot:

iBOT
====

.. currentmodule:: stable_pretraining.methods

Combines DINO's CLS self-distillation with masked patch self-distillation against an online EMA teacher tokenizer.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`zhou2022ibot` (`Zhou et al., 2022 <https://arxiv.org/abs/2111.07832>`__)
- **Class:** :class:`stable_pretraining.methods.iBOT`
- **Forward function:** :func:`stable_pretraining.forward.ibot`
- **Losses:** :class:`~stable_pretraining.losses.DINOv1Loss`, :class:`~stable_pretraining.losses.iBOTPatchLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/ibot/``

Method class
------------

.. autoclass:: stable_pretraining.methods.iBOT
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.ibot
