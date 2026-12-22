.. _method-vicregl:

VICRegL
=======

.. currentmodule:: stable_pretraining.methods

Combines the VICReg objective on global features with a VICReg term on nearest-neighbour matched local (patch) features of the two views.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`bardes2022vicregl` (`Bardes et al., 2022 <https://arxiv.org/abs/2210.01571>`__)
- **Class:** :class:`stable_pretraining.methods.VICRegL`
- **Forward function:** :func:`stable_pretraining.forward.vicregl`
- **Losses:** :class:`~stable_pretraining.losses.VICRegLoss`
- **Source:** ``stable_pretraining/methods/vicregl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.VICRegL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.vicregl
