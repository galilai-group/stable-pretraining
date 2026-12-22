.. _method-lejepa:

LeJEPA
======

.. currentmodule:: stable_pretraining.methods

Multi-view invariance to the mean of the global views plus SIGReg, a sliced Epps-Pulley test that pushes embeddings toward an isotropic Gaussian.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`balestriero2025lejepa` (`Balestriero & LeCun, 2025 <https://arxiv.org/abs/2511.08544>`__)
- **Class:** :class:`stable_pretraining.methods.LeJEPA`
- **Forward function:** :func:`stable_pretraining.forward.lejepa`
- **Source:** ``stable_pretraining/methods/lejepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LeJEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.lejepa
