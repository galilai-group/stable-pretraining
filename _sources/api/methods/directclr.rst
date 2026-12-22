.. _method-directclr:

DirectCLR
=========

.. currentmodule:: stable_pretraining.methods

Applies a symmetric InfoNCE loss directly to a fixed subset of the leading backbone feature coordinates, without a trainable projector.

- **Family:** Contrastive
- **Paper:** :cite:`jing2022understanding` (`Jing et al., 2022 <https://arxiv.org/abs/2110.09348>`__)
- **Class:** :class:`stable_pretraining.methods.DirectCLR`
- **Forward function:** :func:`stable_pretraining.forward.directclr`
- **Losses:** :class:`~stable_pretraining.losses.CLIPLoss`
- **Source:** ``stable_pretraining/methods/directclr/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DirectCLR
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.directclr

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

Required module attributes: ``backbone``, ``subspace_dim`` and
``directclr_loss``. See :doc:`directclr_guide` for usage and the
`ImageNet-100 results <https://github.com/galilai-group/stable-pretraining/blob/main/benchmarks/imagenet100/RESULTS.md>`_
for evaluation protocols and matched controls.

Guide
-----

.. toctree::
   :maxdepth: 1

   directclr_guide
