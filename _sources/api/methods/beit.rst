.. _method-beit:

BEiT
====

.. currentmodule:: stable_pretraining.methods

Replaces masked patches with a learnable token and predicts the discrete visual-token id of each masked patch given by an image tokenizer.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`bao2022beit` (`Bao et al., 2022 <https://arxiv.org/abs/2106.08254>`__)
- **Class:** :class:`stable_pretraining.methods.BEiT`
- **Forward function:** :func:`stable_pretraining.forward.beit`
- **Source:** ``stable_pretraining/methods/beit/``

Method class
------------

.. autoclass:: stable_pretraining.methods.BEiT
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.beit
