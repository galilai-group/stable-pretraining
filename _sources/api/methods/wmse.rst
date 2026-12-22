.. _method-wmse:

WMSE
====

.. currentmodule:: stable_pretraining.methods

Whitens the batch of projections of both views jointly and minimizes the mean squared error between the normalized whitened projections of paired views.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`ermolov2021whitening` (`Ermolov et al., 2021 <https://arxiv.org/abs/2007.06346>`__)
- **Class:** :class:`stable_pretraining.methods.WMSE`
- **Forward function:** :func:`stable_pretraining.forward.wmse`
- **Source:** ``stable_pretraining/methods/wmse/``

Method class
------------

.. autoclass:: stable_pretraining.methods.WMSE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.wmse
