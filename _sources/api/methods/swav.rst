.. _method-swav:

SwAV
====

.. currentmodule:: stable_pretraining.methods

Online clustering: each view predicts the Sinkhorn-Knopp balanced prototype assignment of the other views, with multi-crop.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`caron2020unsupervised` (`Caron et al., 2020 <https://arxiv.org/abs/2006.09882>`__)
- **Class:** :class:`stable_pretraining.methods.SwAV`
- **Forward function:** :func:`stable_pretraining.forward.swav`
- **Losses:** :class:`~stable_pretraining.losses.SwAVLoss`
- **Source:** ``stable_pretraining/methods/swav/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SwAV
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward functions
-----------------

.. autofunction:: stable_pretraining.forward.swav

.. autofunction:: stable_pretraining.forward.swav_joint
