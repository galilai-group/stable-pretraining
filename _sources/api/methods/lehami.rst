.. _method-lehami:

LeHami
======

.. currentmodule:: stable_pretraining.methods

JEPA world model whose predictor is a learned separable Hamiltonian integrated with an exactly symplectic leapfrog step.

- **Family:** World Models
- **Paper:** :cite:`yalovetzky2026lehami` (`Yalovetzky et al., 2026 <https://arxiv.org/abs/2610.15267>`__)
- **Class:** :class:`stable_pretraining.methods.LeHami`
- **Forward function:** :func:`stable_pretraining.forward.lehami`
- **Losses:** :class:`~stable_pretraining.losses.LeHamiLoss`
- **Source:** ``stable_pretraining/methods/lehami/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LeHami
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.lehami

Components
----------

.. autoclass:: stable_pretraining.losses.LeHamiLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``encoder``: Maps frames to features
- ``projector``: Maps features to positions ``q``
- ``flow``: :class:`~stable_pretraining.methods.lehami.SeparableHamiltonianFlow`
- ``lehami_loss``: :class:`~stable_pretraining.losses.LeHamiLoss`
- ``action_encoder`` (optional): Maps actions to the flow's action embedding
