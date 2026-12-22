.. _method-point_jepa:

Point-JEPA
==========

.. currentmodule:: stable_pretraining.methods

Joint-embedding predictive learning on XYZ point clouds: predicts EMA-teacher features of masked point patches from visible context patches.

- **Family:** Other
- **Paper:** :cite:`saito2024pointjepa` (`Saito et al., 2024 <https://arxiv.org/abs/2404.16432>`__)
- **Class:** :class:`stable_pretraining.methods.PointJEPA`
- **Forward function:** :func:`stable_pretraining.forward.point_jepa`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/point_jepa/``

Method class
------------

.. autoclass:: stable_pretraining.methods.PointJEPA
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.point_jepa
