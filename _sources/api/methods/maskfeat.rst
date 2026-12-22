.. _method-maskfeat:

MaskFeat
========

.. currentmodule:: stable_pretraining.methods

Predicts Histograms of Oriented Gradients (HOG) features of the masked patches instead of their raw pixels.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`wei2022masked` (`Wei et al., 2022 <https://arxiv.org/abs/2112.09133>`__)
- **Class:** :class:`stable_pretraining.methods.MaskFeat`
- **Forward function:** :func:`stable_pretraining.forward.maskfeat`
- **Source:** ``stable_pretraining/methods/maskfeat/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MaskFeat
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.maskfeat
