.. _method-barlow_twins:

Barlow Twins
============

.. currentmodule:: stable_pretraining.methods

Drives the cross-correlation matrix between the projected embeddings of two augmented views toward the identity.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`zbontar2021barlow` (`Zbontar et al., 2021 <https://arxiv.org/abs/2103.03230>`__)
- **Class:** :class:`stable_pretraining.methods.BarlowTwins`
- **Forward function:** :func:`stable_pretraining.forward.barlow_twins`
- **Losses:** :class:`~stable_pretraining.losses.BarlowTwinsLoss`
- **Source:** ``stable_pretraining/methods/barlow_twins/``

Method class
------------

.. autoclass:: stable_pretraining.methods.BarlowTwins
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.barlow_twins

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``barlow_loss``: Barlow Twins loss function

**Key Features:**

- Reduces redundancy between embedding components
- Makes cross-correlation matrix close to identity
- No negative pairs or momentum encoder needed

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.barlow_twins
      backbone: ...
      projector: ...
      barlow_loss:
        _target_: stable_pretraining.losses.BarlowTwinsLoss
        lambda_: 0.005
