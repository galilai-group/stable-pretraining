.. _method-data2vec:

Data2Vec
========

.. currentmodule:: stable_pretraining.methods

A student encoding a masked image regresses, at masked positions, the average of the top blocks' outputs of an EMA teacher seeing the full image.

- **Family:** Self-Distillation and Clustering
- **Paper:** :cite:`baevski2022data2vec` (`Baevski et al., 2022 <https://arxiv.org/abs/2202.03555>`__)
- **Class:** :class:`stable_pretraining.methods.Data2Vec`
- **Forward function:** :func:`stable_pretraining.forward.data2vec`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/data2vec/``

Method class
------------

.. autoclass:: stable_pretraining.methods.Data2Vec
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.data2vec
