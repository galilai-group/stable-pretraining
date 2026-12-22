.. _method-ssley:

SSL-EY
======

.. currentmodule:: stable_pretraining.methods

Trains the centered projections of two views with the unconstrained stochastic CCA objective.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`chapman2024unconstrained` (`Chapman et al., 2024 <https://arxiv.org/abs/2310.01012>`__)
- **Class:** :class:`stable_pretraining.methods.SSLEY`
- **Forward function:** :func:`stable_pretraining.forward.ssley`
- **Losses:** :class:`~stable_pretraining.losses.SSLEYLoss`
- **Source:** ``stable_pretraining/methods/ssley/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SSLEY
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.ssley

Components
----------

.. autoclass:: stable_pretraining.losses.SSLEYLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``ssley_loss``: SSL-EY loss (unconstrained stochastic CCA objective)

**Key Features:**

- Centered two-view covariance objective, ``-2 trace(C) + trace(V @ V)``
- Labels never enter the SSL objective; evaluation skips the projector
- Covariance arithmetic is promoted to FP32 by default under mixed precision

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.ssley
      backbone: ...
      projector: ...
      ssley_loss:
        _target_: stable_pretraining.losses.SSLEYLoss
        force_float32: true
