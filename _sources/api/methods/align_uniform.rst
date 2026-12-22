.. _method-align_uniform:

Alignment & Uniformity
======================

.. currentmodule:: stable_pretraining.methods

Two-view learning that aligns positive pairs and spreads normalized projections uniformly over the hypersphere.

- **Family:** Contrastive
- **Paper:** :cite:`wang2020understanding` (`Wang & Isola, 2020 <https://arxiv.org/abs/2005.10242>`__)
- **Class:** :class:`stable_pretraining.methods.AlignUniform`
- **Forward function:** :func:`stable_pretraining.forward.align_uniform`
- **Losses:** :class:`~stable_pretraining.losses.AlignUniformLoss`
- **Source:** ``stable_pretraining/methods/align_uniform/``

Method class
------------

.. autoclass:: stable_pretraining.methods.AlignUniform
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.align_uniform

Components
----------

.. autoclass:: stable_pretraining.losses.AlignUniformLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``align_uniform_loss``: Alignment and uniformity loss function

**Key Features:**

- Replaces the contrastive loss with two terms on L2-normalized embeddings
- Alignment pulls positive pairs together
- Uniformity spreads samples over the unit hypersphere
- Exactly two views are required

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.align_uniform
      backbone: ...
      projector: ...
      align_uniform_loss:
        _target_: stable_pretraining.losses.AlignUniformLoss
        alpha: 2.0
        t: 2.0
