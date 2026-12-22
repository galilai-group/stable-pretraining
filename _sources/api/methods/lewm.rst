.. _method-lewm:

LeWM
====

.. currentmodule:: stable_pretraining.methods

Action-conditioned JEPA world model trained end to end from pixels with latent prediction MSE plus SIGReg.

- **Family:** World Models
- **Paper:** :cite:`maes2026lewm` (`Maes et al., 2026 <https://arxiv.org/abs/2603.19312>`__)
- **Class:** :class:`stable_pretraining.methods.LeWM`
- **Forward function:** :func:`stable_pretraining.forward.lewm`
- **Losses:** :class:`~stable_pretraining.losses.LeWMLoss`
- **Source:** ``stable_pretraining/methods/lewm/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LeWM
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.lewm

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``model``: Action-conditioned world model
- ``history_size``: Number of context timesteps
- ``num_preds``: Prediction offset
- ``loss_fn``: LeWMLoss instance

**Key Features:**

- Prediction in latent space
- SIGReg regularization
- Gradients through context and target embeddings
- Per-GPU SIGReg batch statistics under DDP
