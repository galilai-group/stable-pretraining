.. _method-nepa:

NEPA
====

.. currentmodule:: stable_pretraining.methods

A causal transformer over patch embeddings predicts the embedding of the next patch, trained with a negative cosine similarity against detached targets.

- **Family:** Other
- **Paper:** :cite:`xu2025next` (`Xu et al., 2025 <https://arxiv.org/abs/2512.16922>`__)
- **Class:** :class:`stable_pretraining.methods.NEPA`
- **Forward function:** :func:`stable_pretraining.forward.nepa`
- **Source:** ``stable_pretraining/methods/nepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.NEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.nepa
