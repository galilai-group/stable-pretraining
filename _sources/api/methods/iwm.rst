.. _method-iwm:

IWM
===

.. currentmodule:: stable_pretraining.methods

Extends I-JEPA with an action-conditioned predictor that learns to apply photometric transformations in latent space.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`garrido2024learning` (`Garrido et al., 2024 <https://arxiv.org/abs/2403.00504>`__)
- **Class:** :class:`stable_pretraining.methods.IWM`
- **Forward function:** :func:`stable_pretraining.forward.iwm`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/iwm/``

Method class
------------

.. autoclass:: stable_pretraining.methods.IWM
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.iwm

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``encoder``: ``TeacherStudentWrapper`` around a ``MaskedEncoder``, with the teacher as the EMA target
- ``predictor``: ``FlexibleTransformer`` whose mask tokens are conditioned on the action through ``query_cond_net``
- ``masking``: ``IJEPAMasking`` sampling the masked blocks
- ``embed_dim``: Encoder embedding dimension

**Key Features:**

- Predicts the teacher's representation of a target view from a masked, corrupted source view
- Conditions the prediction on the action between the views, built by ``IWMAction``
- Uses ``TeacherStudentCallback`` for EMA updates; the ``IWM`` class wires all attributes
