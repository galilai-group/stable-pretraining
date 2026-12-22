.. _method-mim_refiner:

MIMRefiner
==========

.. currentmodule:: stable_pretraining.methods

Refines a pretrained masked-image-modeling encoder with iBOT-style self-distillation (DINO on the CLS token plus masked patch distillation).

- **Family:** Masked Image Modeling
- **Paper:** :cite:`alkin2025mimrefiner` (`Alkin et al., 2025 <https://arxiv.org/abs/2402.10093>`__)
- **Class:** :class:`stable_pretraining.methods.MIMRefiner`
- **Forward function:** :func:`stable_pretraining.forward.ibot`
- **Losses:** :class:`~stable_pretraining.losses.DINOv1Loss`, :class:`~stable_pretraining.losses.iBOTPatchLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/mim_refiner/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MIMRefiner
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs
