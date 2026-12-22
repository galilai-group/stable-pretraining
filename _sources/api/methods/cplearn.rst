.. _method-cplearn:

CPLearn
=======

.. currentmodule:: stable_pretraining.methods

Projects features onto a frozen dictionary of random bipolar codes and trains with code-assignment invariance plus uniform-prior matching.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`sansone2025collapse` (`Sansone et al., 2025 <https://arxiv.org/abs/2410.04959>`__)
- **Class:** :class:`stable_pretraining.methods.CPLearn`
- **Forward function:** :func:`stable_pretraining.forward.cplearn`
- **Losses:** :class:`~stable_pretraining.losses.CPLearnLoss`
- **Source:** ``stable_pretraining/methods/cplearn/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CPLearn
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.cplearn

Components
----------

.. autoclass:: stable_pretraining.losses.CPLearnLoss
   :members:

.. autoclass:: stable_pretraining.methods.cplearn.CPLearnProjector
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: :class:`~stable_pretraining.methods.cplearn.CPLearnProjector` (linear + batch norm + tanh, matched against a frozen random code dictionary)
- ``cplearn_loss``: CPLearn loss (invariance + uniform prior matching)

**Key Features:**

- Frozen dictionary of random +/-1 codes; the projector outputs code logits
- No stop-gradient, momentum encoder, predictor or clustering step
- Larger dictionaries (``dictionary_size`` much larger than ``projector_dim``) decorrelate and cluster the embeddings

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.cplearn
      backbone: ...
      projector:
        _target_: stable_pretraining.methods.cplearn.CPLearnProjector
        in_dim: 512
        projector_dim: 2048
        dictionary_size: 16384
      cplearn_loss:
        _target_: stable_pretraining.losses.CPLearnLoss
        beta: 1.0

Guide
-----

.. toctree::
   :maxdepth: 1

   cplearn_guide
