.. _method-simsiam:

SimSiam
=======

.. currentmodule:: stable_pretraining.methods

Siamese network whose predictor regresses the stop-gradient projection of the other view under a negative cosine similarity, with no negatives and no momentum encoder.

- **Family:** Contrastive
- **Paper:** :cite:`chen2021exploring` (`Chen & He, 2021 <https://arxiv.org/abs/2011.10566>`__)
- **Class:** :class:`stable_pretraining.methods.SimSiam`
- **Forward function:** :func:`stable_pretraining.forward.simsiam`
- **Source:** ``stable_pretraining/methods/simsiam/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SimSiam
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.simsiam
