.. _method-flatnce:

FlatNCE
=======

.. currentmodule:: stable_pretraining.methods

SimCLR architecture trained with FlatNCE, a self-normalized contrastive objective that drops the positive from the partition function.

- **Family:** Contrastive
- **Paper:** :cite:`chen2021flatnce` (`Chen et al., 2021 <https://arxiv.org/abs/2107.01152>`__)
- **Class:** :class:`stable_pretraining.methods.FlatNCE`
- **Forward function:** :func:`stable_pretraining.forward.flatnce`
- **Losses:** :class:`~stable_pretraining.losses.FlatNCELoss`
- **Source:** ``stable_pretraining/methods/flatnce/``

Method class
------------

.. autoclass:: stable_pretraining.methods.FlatNCE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.flatnce

Components
----------

.. autoclass:: stable_pretraining.losses.FlatNCELoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

Requires ``backbone``, ``projector``, and ``flatnce_loss`` (an instance of
``stable_pretraining.losses.FlatNCELoss``). It shares SimCLR's two-view batch
format and returns backbone embeddings for single-view evaluation. The scalar
objective is always one; evaluate learning with probe or k-NN accuracy.
