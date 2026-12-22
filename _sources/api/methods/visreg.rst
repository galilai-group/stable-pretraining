.. _method-visreg:

VISReg
======

.. currentmodule:: stable_pretraining.methods

Multi-view invariance plus a sliced regularizer matching sorted random projections to Gaussian quantiles, with explicit centering and unit-variance terms.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`wu2026visreg` (`Wu et al., 2026 <https://arxiv.org/abs/2606.02572>`__)
- **Class:** :class:`stable_pretraining.methods.VISReg`
- **Forward function:** :func:`stable_pretraining.forward.visreg`
- **Losses:** :class:`~stable_pretraining.losses.VISRegLoss`
- **Source:** ``stable_pretraining/methods/visreg/``

Method class
------------

.. autoclass:: stable_pretraining.methods.VISReg
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.visreg

Components
----------

.. autoclass:: stable_pretraining.losses.VISRegLoss
   :members:
