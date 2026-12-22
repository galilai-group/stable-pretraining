.. _method-pcl:

PCL
===

.. currentmodule:: stable_pretraining.methods

Instance InfoNCE against a queue of momentum keys plus ProtoNCE against multi-resolution k-means prototypes refreshed during training.

- **Family:** Contrastive
- **Paper:** :cite:`li2021prototypical` (`Li et al., 2021 <https://arxiv.org/abs/2005.04966>`__)
- **Class:** :class:`stable_pretraining.methods.PCL`
- **Forward function:** :func:`stable_pretraining.forward.pcl`
- **Losses:** :class:`~stable_pretraining.losses.ProtoNCELoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``, ``PCLClusteringCallback``
- **Source:** ``stable_pretraining/methods/pcl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.PCL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.pcl

Components
----------

.. autoclass:: stable_pretraining.methods.pcl.PCLClusteringCallback
   :members:

.. autoclass:: stable_pretraining.losses.ProtoNCELoss
   :members:
