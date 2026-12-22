.. _method-frossl:

FroSSL
======

.. currentmodule:: stable_pretraining.methods

Minimizes the log squared Frobenius norm of each view's trace-normalized Gram matrix and pulls every view toward the mean view.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`skean2024frossl` (`Skean et al., 2024 <https://arxiv.org/abs/2310.02903>`__)
- **Class:** :class:`stable_pretraining.methods.FroSSL`
- **Forward function:** :func:`stable_pretraining.forward.frossl`
- **Losses:** :class:`~stable_pretraining.losses.FroSSLLoss`
- **Source:** ``stable_pretraining/methods/frossl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.FroSSL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.frossl

Components
----------

.. autoclass:: stable_pretraining.losses.FroSSLLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:** ``backbone``, ``projector``, and
``frossl_loss`` (:class:`~stable_pretraining.losses.FroSSLLoss`). Training
uses at least two aligned views. Single-view validation returns backbone
embeddings for callbacks such as ``OnlineProbe``. See
``benchmarks/cifar10/frossl-resnet18.py`` for the CIFAR-10 benchmark.
