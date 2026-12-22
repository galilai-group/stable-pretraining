.. _method-mae:

MAE
===

.. currentmodule:: stable_pretraining.methods

Masks a large random subset of patches, encodes only the visible ones and reconstructs the missing pixels with a lightweight decoder.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`he2022masked` (`He et al., 2022 <https://arxiv.org/abs/2111.06377>`__)
- **Class:** :class:`stable_pretraining.methods.MAE`
- **Forward function:** :func:`stable_pretraining.forward.mae`
- **Losses:** :class:`~stable_pretraining.losses.MAELoss`
- **Source:** ``stable_pretraining/methods/mae/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MAE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.mae
