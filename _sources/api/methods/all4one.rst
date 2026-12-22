.. _method-all4one:

All4One
=======

.. currentmodule:: stable_pretraining.methods

Combines neighbour contrast, a self-attention centroid contrast over retrieved neighbours, and feature-wise redundancy reduction with momentum teachers.

- **Family:** Contrastive
- **Paper:** :cite:`estepa2023all4one` (`Estepa et al., 2023 <https://arxiv.org/abs/2303.09417>`__)
- **Class:** :class:`stable_pretraining.methods.All4One`
- **Forward function:** :func:`stable_pretraining.forward.all4one`
- **Losses:** :class:`~stable_pretraining.losses.All4OneLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/all4one/``

Method class
------------

.. autoclass:: stable_pretraining.methods.All4One
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.all4one

Components
----------

.. autoclass:: stable_pretraining.losses.All4OneLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`all4one_guide` for the runnable example, required components,
training configuration, and evaluation scope.

Guide
-----

.. toctree::
   :maxdepth: 1

   all4one_guide
