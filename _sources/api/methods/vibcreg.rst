.. _method-vibcreg:

VIbCReg
=======

.. currentmodule:: stable_pretraining.methods

A VICReg variant that whitens the projector output with IterNorm and replaces the covariance penalty with a scale-invariant feature-decorrelation term.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`lee2021vibcreg` (`Lee & Aune, 2021 <https://arxiv.org/abs/2109.00783>`__)
- **Class:** :class:`stable_pretraining.methods.VIbCReg`
- **Forward function:** :func:`stable_pretraining.forward.vibcreg`
- **Losses:** :class:`~stable_pretraining.losses.VIbCRegLoss`
- **Source:** ``stable_pretraining/methods/vibcreg/``

Method class
------------

.. autoclass:: stable_pretraining.methods.VIbCReg
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.vibcreg

Components
----------

.. autoclass:: stable_pretraining.losses.VIbCRegLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head, typically ending in ``IterNorm``
- ``vibcreg_loss``: VIbCReg loss (invariance + variance + feature decorrelation)

**Key Features:**

- IterNorm whitening of the projector output
- Scale-invariant feature decorrelation on the correlation matrix
- Same two-view setup and invariance/variance terms as VICReg

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.vibcreg
      backbone: ...
      projector: ...
      vibcreg_loss:
        _target_: stable_pretraining.losses.VIbCRegLoss
        sim_coeff: 25.0
        std_coeff: 25.0
        cov_coeff: 200.0
