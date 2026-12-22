.. _method-diet:

DIET
====

.. currentmodule:: stable_pretraining.methods

Treats every training image as its own class and predicts its dataset index with a linear classifier and a label-smoothed cross-entropy.

- **Family:** Other
- **Paper:** :cite:`balestriero2023unsupervised` (`Balestriero, 2023 <https://arxiv.org/abs/2302.10260>`__)
- **Class:** :class:`stable_pretraining.methods.DIET`
- **Forward function:** :func:`stable_pretraining.forward.diet`
- **Source:** ``stable_pretraining/methods/diet/``

Method class
------------

.. autoclass:: stable_pretraining.methods.DIET
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.diet

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``index_classifier``: Bias-free linear classifier with one output per training example
- ``num_samples``: Number of training examples / index classes
- ``label_smoothing``: Cross-entropy label-smoothing value

**Input batch:** ``image`` and, during training, stable ``sample_idx``; ``label`` is
passed through for downstream evaluation callbacks.

Usage notes
~~~~~~~~~~~

DIET learns representations by predicting the stable dataset index assigned to
each training example, using semantic labels only for downstream probes.
