.. _method-rince:

RINCE
=====

.. currentmodule:: stable_pretraining.methods

SimCLR trained with Robust InfoNCE, a contrastive objective that is less sensitive to noisy (false) positive views.

- **Family:** Contrastive
- **Paper:** :cite:`chuang2022robust` (`Chuang et al., 2022 <https://arxiv.org/abs/2201.04309>`__)
- **Class:** :class:`stable_pretraining.methods.RINCE`
- **Forward function:** :func:`stable_pretraining.forward.simclr`
- **Losses:** :class:`~stable_pretraining.losses.RINCELoss`
- **Source:** ``stable_pretraining/methods/rince/``

Method class
------------

.. autoclass:: stable_pretraining.methods.RINCE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Components
----------

.. autoclass:: stable_pretraining.losses.RINCELoss
   :members:
