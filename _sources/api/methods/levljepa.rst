.. _method-levljepa:

LeVLJEPA
========

.. currentmodule:: stable_pretraining.methods

Vision-language pretraining without negatives: each modality predicts the other's embedding, with SIGReg keeping both embedding spaces Gaussian.

- **Family:** Language-Image Pretraining
- **Paper:** :cite:`kuhn2026levljepa` (`Kuhn et al., 2026 <https://arxiv.org/abs/2607.00784>`__)
- **Class:** :class:`stable_pretraining.methods.LeVLJEPA`
- **Forward function:** :func:`stable_pretraining.forward.levljepa`
- **Losses:** :class:`~stable_pretraining.losses.LeVLJEPALoss`
- **Source:** ``stable_pretraining/methods/levljepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.LeVLJEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.levljepa

Components
----------

.. autoclass:: stable_pretraining.losses.LeVLJEPALoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`levljepa_guide` for encoder contracts, objective, training and
distributed validation.

Guide
-----

.. toctree::
   :maxdepth: 1

   levljepa_guide
