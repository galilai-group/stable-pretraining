.. _method-hcl:

HCL
===

.. currentmodule:: stable_pretraining.methods

SimCLR-style contrastive learning whose negatives are reweighted toward hard negatives, with the debiasing correction of Debiased Contrastive Learning.

- **Family:** Contrastive
- **Paper:** :cite:`robinson2021contrastive` (`Robinson et al., 2021 <https://arxiv.org/abs/2010.04592>`__)
- **Class:** :class:`stable_pretraining.methods.HCL`
- **Forward function:** :func:`stable_pretraining.forward.simclr`
- **Losses:** :class:`~stable_pretraining.losses.HCLLoss`
- **Source:** ``stable_pretraining/methods/hcl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.HCL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Components
----------

.. autoclass:: stable_pretraining.losses.HCLLoss
   :members:
