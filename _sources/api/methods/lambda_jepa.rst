.. _method-lambda_jepa:

λ-JEPA
======

.. currentmodule:: stable_pretraining.methods

Multi-view invariance plus SACReg, a sliced Gaussian moment regularizer on the per-image view centers of the projections and backbone features.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`demirel2026lambda` (`Demirel et al., 2026 <https://arxiv.org/abs/2609.35288>`__)
- **Class:** :class:`stable_pretraining.methods.LambdaJEPA`
- **Forward function:** :func:`stable_pretraining.forward.lambda_jepa`
- **Losses:** :class:`~stable_pretraining.losses.SACRegLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/lambda_jepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LambdaJEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.lambda_jepa

Components
----------

.. autoclass:: stable_pretraining.losses.SACRegLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network, or a ``TeacherStudentWrapper`` for the EMA target
- ``projector``: Projection head, wrapped like ``backbone``
- ``sacreg_z``, ``sacreg_h``: SACReg losses on the view centers of the projections and of the backbone features
- ``slice_step``: Long buffer counting the steps, which seeds the SACReg bases
- ``w_inv``, ``beta_z``, ``beta_h``: Weights of the invariance and SACReg terms

**Key Features:**

- Invariance between two or more views, pairwise or to an EMA target
- SACReg pushes the view centers toward an isotropic Gaussian on random orthonormal bases
- No negative pairs needed
