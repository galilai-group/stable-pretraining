.. _method-ts2vec:

TS2Vec
======

.. currentmodule:: stable_pretraining.methods

Time-series representation learning by hierarchical instance and temporal contrast between two overlapping random crops of each series.

- **Family:** Other
- **Paper:** :cite:`yue2022ts2vec` (`Yue et al., 2022 <https://arxiv.org/abs/2106.10466>`__)
- **Class:** :class:`stable_pretraining.methods.TS2Vec`
- **Forward function:** :func:`stable_pretraining.forward.ts2vec`
- **Losses:** :class:`~stable_pretraining.losses.TS2VecLoss`
- **Callbacks (forward-function form):** ``TS2VecAveraging``
- **Source:** ``stable_pretraining/methods/ts2vec/``

Method class
------------

.. autoclass:: stable_pretraining.methods.TS2Vec
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.ts2vec

Components
----------

.. autoclass:: stable_pretraining.methods.ts2vec.TS2VecAveraging
   :members:

.. autoclass:: stable_pretraining.losses.TS2VecLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Time-series encoder mapping ``[B, T, C]`` to ``[B, T, D]``
- ``ts2vec_loss``: :class:`~stable_pretraining.losses.TS2VecLoss`
- ``averaged_backbone`` (optional): evaluation encoder, updated by
  :class:`~stable_pretraining.callbacks.TS2VecAveraging`

Instance negatives are **local to each rank**, including under DDP. Embeddings
are not gathered across ranks; DDP averages parameter gradients. For a per-rank
batch of B series, each timestamp anchor has 2(B - 1) instance negatives.
Increasing the world size at a fixed per-rank batch size does not enlarge this
pool. A per-rank batch size of one therefore has zero instance contrast, while
temporal contrast can still contribute.

Reproducible UCR comparisons and the two-process CPU DDP test command are in
``benchmarks/ts2vec/README.md`` in the repository.
