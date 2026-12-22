.. _method-corinfomax:

CorInfoMax
==========

.. currentmodule:: stable_pretraining.methods

Keeps two views of each image in agreement while maximizing the log-determinant of running covariance estimates of their projections.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`ozsoy2022corinfomax` (`Ozsoy et al., 2022 <https://arxiv.org/abs/2209.07999>`__)
- **Class:** :class:`stable_pretraining.methods.CorInfoMax`
- **Forward function:** :func:`stable_pretraining.forward.corinfomax`
- **Losses:** :class:`~stable_pretraining.losses.CorInfoMaxLoss`
- **Source:** ``stable_pretraining/methods/corinfomax/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CorInfoMax
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.corinfomax

Components
----------

.. autoclass:: stable_pretraining.losses.CorInfoMaxLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Encoder returning feature vectors shaped ``[N, embed_dim]``
- ``projector``: Projection head with output width matching ``projection_dim``
- ``corinfomax_loss``: :class:`~stable_pretraining.losses.CorInfoMaxLoss`

**Batch and Evaluation Contract:**

Training uses ``stage="fit"`` with the module in training mode and exactly two
view dictionaries, each containing an ``image`` tensor. Views can be provided
under ``views`` as a sequence or mapping, or as direct named view dictionaries.
If labels are supplied, both views must contain them.

The output contains view-major ``embedding`` and optional ``label`` tensors;
training also returns scalar ``loss`` and raw ``projection`` tensors. Each view
passes through the encoder separately to preserve its BatchNorm statistics.
The loss normalizes projections by default and stores detached running means
and covariances as checkpoint buffers.

Evaluation accepts a single ``image`` dictionary or two views and bypasses the
projector and loss, preserving their running statistics. Supported stages are
``fit``, ``validate``, ``test``, and ``predict``.

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.Module
      forward: stable_pretraining.forward.corinfomax
      backbone: ...
      projector: ...  # Must output 64-dimensional vectors.
      corinfomax_loss:
        _target_: stable_pretraining.losses.CorInfoMaxLoss
        projection_dim: 64
        sim_coeff: 250.0
        cov_coeff: 1.0
        mean_momentum: 0.01
        covariance_momentum: 0.01
        initial_covariance: 1.0
        epsilon: 1.0e-8
        normalize: true

For a pre-wired method class, use
:class:`~stable_pretraining.methods.CorInfoMax`. The complete CIFAR-10 recipe
is in ``benchmarks/cifar10/corinfomax-resnet18.py``.

Usage notes
~~~~~~~~~~~

CorInfoMax combines agreement between augmented views with covariance
log-determinants that discourage dimensional collapse.

.. code-block:: python

    import stable_pretraining as spt

    model = spt.CorInfoMax(
        encoder_name="resnet18",
        low_resolution=True,
        projector_dims=(2048, 2048, 64),
    )

Custom encoders can be passed through ``encoder_name`` with an explicit
``embed_dim`` when they do not expose ``num_features``. They must return feature
vectors shaped ``[batch_size, embed_dim]``. See
``benchmarks/cifar10/corinfomax-resnet18.py`` for the complete pretraining and frozen linear
evaluation recipe, including transforms and optimizer settings.
