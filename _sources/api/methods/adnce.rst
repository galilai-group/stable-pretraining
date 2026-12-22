.. _method-adnce:

ADNCE
=====

.. currentmodule:: stable_pretraining.methods

SimCLR-style contrastive learning in which each negative is reweighted by a detached Gaussian function of its cosine similarity.

- **Family:** Contrastive
- **Paper:** :cite:`wu2023adnce` (`Wu et al., 2023 <https://arxiv.org/abs/2310.11048>`__)
- **Class:** :class:`stable_pretraining.methods.ADNCE`
- **Forward function:** :func:`stable_pretraining.forward.adnce`
- **Losses:** :class:`~stable_pretraining.losses.ADNCELoss`
- **Source:** ``stable_pretraining/methods/adnce/``

Method class
------------

.. autoclass:: stable_pretraining.methods.ADNCE
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.adnce

Components
----------

.. autoclass:: stable_pretraining.losses.ADNCELoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network returning ``[B, D]`` tensors
- ``projector``: Projection head returning ``[B, P]`` tensors
- ``adnce_loss``: :class:`~stable_pretraining.losses.ADNCELoss`

The two-view batch contract matches SimCLR. During evaluation, a single
``image`` batch returns encoder features. Labels, when supplied, are carried
through for evaluation callbacks and never used by the SSL loss. See
:doc:`adnce_guide` for the reference conventions and a complete example.

Guide
-----

.. toctree::
   :maxdepth: 1

   adnce_guide
