.. _method-tico:

TiCO
====

.. currentmodule:: stable_pretraining.methods

Maximizes the agreement of two views' unit-norm projections while penalizing their alignment with an exponential moving average of the projection covariance.

- **Family:** Contrastive
- **Paper:** :cite:`zhu2022tico` (`Zhu et al., 2022 <https://arxiv.org/abs/2206.10698>`__)
- **Class:** :class:`stable_pretraining.methods.TiCO`
- **Forward function:** :func:`stable_pretraining.forward.tico`
- **Source:** ``stable_pretraining/methods/tico/``

Method class
------------

.. autoclass:: stable_pretraining.methods.TiCO
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.tico
