.. _method-mmcr:

MMCR
====

.. currentmodule:: stable_pretraining.methods

Maximizes the nuclear norm of the matrix of per-sample centroids of the L2-normalized projections of two or more views.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`yerxa2023learning` (`Yerxa et al., 2023 <https://arxiv.org/abs/2303.03307>`__)
- **Class:** :class:`stable_pretraining.methods.MMCR`
- **Forward function:** :func:`stable_pretraining.forward.mmcr`
- **Losses:** :class:`~stable_pretraining.losses.MMCRLoss`
- **Source:** ``stable_pretraining/methods/mmcr/``

Method class
------------

.. autoclass:: stable_pretraining.methods.MMCR
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.mmcr

Components
----------

.. autoclass:: stable_pretraining.losses.MMCRLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`mmcr_guide` for the loss, batch layout and example.

Guide
-----

.. toctree::
   :maxdepth: 1

   mmcr_guide
