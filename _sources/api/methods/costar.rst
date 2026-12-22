.. _method-costar:

COSTAR
======

.. currentmodule:: stable_pretraining.methods

Contrasts two augmentations of every valid prefix of a longitudinal history with an online encoder, a prediction head and an EMA teacher, over the history and its covariate, treatment and outcome streams.

- **Family:** Contrastive
- **Paper:** :cite:`meng2023costar` (`Meng et al., 2023 <https://arxiv.org/abs/2311.00886>`__)
- **Class:** :class:`stable_pretraining.methods.COSTAR`
- **Forward function:** :func:`stable_pretraining.forward.costar`
- **Losses:** :class:`~stable_pretraining.losses.COSTARLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/costar/``

Method class
------------

.. autoclass:: stable_pretraining.methods.COSTAR
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.costar

Components
----------

.. autoclass:: stable_pretraining.methods.costar.COSTARAugmentation
   :members:

.. autoclass:: stable_pretraining.methods.costar.COSTAREncoder
   :members:

.. autoclass:: stable_pretraining.methods.costar.COSTARFeatureBlock
   :members:

.. autoclass:: stable_pretraining.losses.COSTARLoss
   :members:

.. autoclass:: stable_pretraining.methods.costar.COSTARPooling
   :members:

.. autoclass:: stable_pretraining.methods.costar.COSTARTemporalAttention
   :members:

.. autoclass:: stable_pretraining.methods.costar.COSTARTemporalBlock
   :members:

.. autofunction:: stable_pretraining.methods.costar.select_last_valid_representations
