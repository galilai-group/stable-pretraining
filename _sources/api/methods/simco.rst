.. _method-simco:

SimCo
=====

.. currentmodule:: stable_pretraining.methods

Two-view contrastive learning with dual temperatures, without a momentum encoder or queue.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`zhang2022dual` (`Zhang et al., 2022 <https://arxiv.org/abs/2203.17248>`__)
- **Class:** :class:`stable_pretraining.methods.SimCo`
- **Forward function:** :func:`stable_pretraining.forward.simco`
- **Losses:** :class:`~stable_pretraining.losses.SimCoLoss`
- **Source:** ``stable_pretraining/methods/simco/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SimCo
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.simco

Components
----------

.. autoclass:: stable_pretraining.losses.SimCoLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

Requires ``backbone``, ``projector``, and ``simco_loss`` (``SimCoLoss``).

Guide
-----

.. toctree::
   :maxdepth: 1

   simco_guide
