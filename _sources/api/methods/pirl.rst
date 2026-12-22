.. _method-pirl:

PIRL
====

.. currentmodule:: stable_pretraining.methods

Learns representations invariant to a jigsaw shuffle of the image by matching the jigsaw's projection to the image's against a memory bank of image projections.

- **Family:** Contrastive
- **Paper:** :cite:`misra2020self` (`Misra & van der Maaten, 2020 <https://arxiv.org/abs/1912.01991>`__)
- **Class:** :class:`stable_pretraining.methods.PIRL`
- **Forward function:** :func:`stable_pretraining.forward.pirl`
- **Source:** ``stable_pretraining/methods/pirl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.PIRL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.pirl
