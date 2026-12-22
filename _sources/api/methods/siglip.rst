.. _method-siglip:

SigLIP
======

.. currentmodule:: stable_pretraining.methods

Language-image pretraining that scores every image-text pair in the batch as an independent binary classification with a sigmoid loss.

- **Family:** Language-Image Pretraining
- **Paper:** :cite:`zhai2023sigmoid` (`Zhai et al., 2023 <https://arxiv.org/abs/2303.15343>`__)
- **Class:** :class:`stable_pretraining.methods.SigLIP`
- **Forward function:** :func:`stable_pretraining.forward.siglip`
- **Losses:** :class:`~stable_pretraining.losses.SigLIPLoss`
- **Source:** ``stable_pretraining/methods/siglip/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SigLIP
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.siglip

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``vision_model``: Image encoder returning ``image_embeds`` or ``pooler_output``
- ``text_model``: Text encoder returning ``text_embeds`` or ``pooler_output``
- ``siglip_loss``: SigLIP loss function

**Expected Batch Keys:**

- ``image``: Image tensor passed to the vision model
- ``tokenized_prompt``: Token ids passed to the text model
- ``attention_mask``: Optional text attention mask

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.siglip
      vision_model: ...
      text_model: ...
      siglip_loss:
        _target_: stable_pretraining.losses.SigLIPLoss
        normalize: false  # the forward function already normalizes
