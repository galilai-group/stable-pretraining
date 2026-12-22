.. _method-simmim:

SimMIM
======

.. currentmodule:: stable_pretraining.methods

Encodes visible patches together with mask tokens and regresses the raw pixels of masked patches with a one-layer linear decoder and an L1 loss.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`xie2022simmim` (`Xie et al., 2022 <https://arxiv.org/abs/2111.09886>`__)
- **Class:** :class:`stable_pretraining.methods.SimMIM`
- **Forward function:** :func:`stable_pretraining.forward.simmim`
- **Source:** ``stable_pretraining/methods/simmim/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SimMIM
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.simmim
