.. _method-vicreg:

VICReg
======

.. currentmodule:: stable_pretraining.methods

Regularizes the projections of two views with an invariance (MSE) term, a per-dimension variance hinge and a covariance decorrelation penalty.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`bardes2021vicreg` (`Bardes et al., 2022 <https://arxiv.org/abs/2105.04906>`__)
- **Class:** :class:`stable_pretraining.methods.VICReg`
- **Forward function:** :func:`stable_pretraining.forward.vicreg`
- **Losses:** :class:`~stable_pretraining.losses.VICRegLoss`
- **Source:** ``stable_pretraining/methods/vicreg/``

Method class
------------

.. autoclass:: stable_pretraining.methods.VICReg
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.vicreg

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``vicreg_loss``: VICReg loss (variance + invariance + covariance)

**Key Features:**

- Variance regularization to maintain information
- Invariance to augmentations
- Covariance regularization to decorrelate features

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.vicreg
      backbone: ...
      projector: ...
      vicreg_loss:
        _target_: stable_pretraining.losses.VICRegLoss
        sim_weight: 25.0
        var_weight: 25.0
        cov_weight: 1.0
