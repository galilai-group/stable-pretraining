.. _method-cross_mae:

CrossMAE
========

.. currentmodule:: stable_pretraining.methods

A masked autoencoder whose decoder reconstructs a subset of masked patches by cross-attending from mask queries to the visible encoder tokens only.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`fu2025rethinking` (`Fu et al., 2025 <https://arxiv.org/abs/2401.14391>`__)
- **Class:** :class:`stable_pretraining.methods.CrossMAE`
- **Forward function:** :func:`stable_pretraining.forward.cross_mae`
- **Source:** ``stable_pretraining/methods/cross_mae/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CrossMAE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.cross_mae
