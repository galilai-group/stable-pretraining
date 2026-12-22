.. _method-sfrik:

SFRIK
=====

.. currentmodule:: stable_pretraining.methods

Matches two views on the unit sphere and pushes their distribution toward the uniform one with a rotation-invariant kernel MMD.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`zheng2023sfrik` (`Zheng et al., 2023 <https://arxiv.org/abs/2208.00789>`__)
- **Class:** :class:`stable_pretraining.methods.SFRIK`
- **Forward function:** :func:`stable_pretraining.forward.sfrik`
- **Losses:** :class:`~stable_pretraining.losses.SFRIKLoss`
- **Source:** ``stable_pretraining/methods/sfrik/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SFRIK
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.sfrik

Components
----------

.. autoclass:: stable_pretraining.losses.SFRIKLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``sfrik_loss``: SFRIKLoss spherical kernel objective

See :doc:`sfrik_guide` for the objective, configuration and benchmark.

Guide
-----

.. toctree::
   :maxdepth: 1

   sfrik_guide
