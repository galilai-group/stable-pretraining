.. _method-igpt:

iGPT
====

.. currentmodule:: stable_pretraining.methods

A causal ViT regresses the normalized pixels of the next patch in raster order (autoregressive image modeling in the style of AIM).

- **Family:** Masked Image Modeling
- **Paper:** :cite:`elnouby2024scalable` (`El-Nouby et al., 2024 <https://arxiv.org/abs/2401.08541>`__)
- **Class:** :class:`stable_pretraining.methods.iGPT`
- **Forward function:** :func:`stable_pretraining.forward.igpt`
- **Source:** ``stable_pretraining/methods/igpt/``

Method class
------------

.. autoclass:: stable_pretraining.methods.iGPT
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.igpt
