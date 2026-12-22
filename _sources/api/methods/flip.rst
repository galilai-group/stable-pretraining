.. _method-flip:

FLIP
====

.. currentmodule:: stable_pretraining.methods

Language-image contrastive pretraining that drops a large random fraction of image patches during training, making each step cheaper.

- **Family:** Language-Image Pretraining
- **Paper:** :cite:`li2023scaling` (`Li et al., 2023 <https://arxiv.org/abs/2212.00794>`__)
- **Class:** :class:`stable_pretraining.methods.FLIP`
- **Forward function:** :func:`stable_pretraining.forward.flip`
- **Losses:** :class:`~stable_pretraining.losses.CLIPLoss`
- **Source:** ``stable_pretraining/methods/flip/``

Method class
------------

.. autoclass:: stable_pretraining.methods.FLIP
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.flip

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`flip_guide` for the text-encoder contract, training modes, and COCO example.

Guide
-----

.. toctree::
   :maxdepth: 1

   flip_guide
