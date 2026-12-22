.. _method-salt:

SALT
====

.. currentmodule:: stable_pretraining.methods

Trains a student and predictor to regress the latents of a frozen pixel-reconstruction teacher at masked positions.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`li2025rethinking` (`Li et al., 2025 <https://arxiv.org/abs/2509.24317>`__)
- **Class:** :class:`stable_pretraining.methods.SALT`
- **Forward function:** :func:`stable_pretraining.forward.salt`
- **Source:** ``stable_pretraining/methods/salt/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SALT
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.salt
