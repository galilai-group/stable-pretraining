.. _method-rotnet:

RotNet
======

.. currentmodule:: stable_pretraining.methods

Learns features by classifying which of four rotations (0, 90, 180, 270 degrees) was applied to each image.

- **Family:** Other
- **Paper:** :cite:`gidaris2018unsupervised` (`Gidaris et al., 2018 <https://arxiv.org/abs/1803.07728>`__)
- **Class:** :class:`stable_pretraining.methods.RotNet`
- **Forward function:** :func:`stable_pretraining.forward.rotnet`
- **Source:** ``stable_pretraining/methods/rotnet/``

Method class
------------

.. autoclass:: stable_pretraining.methods.RotNet
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.rotnet

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extractor (may return a feature map)
- ``rotation_head``: Maps backbone features to one logit per rotation
- ``rotnet_loss``: Rotation-classification loss, e.g. ``torch.nn.CrossEntropyLoss()``
- ``rotations`` (optional): Angles in degrees, default ``(0, 90, 180, 270)``

**Key Features:**

- Single view per image; the four rotations are built inside the forward
  function, so the data pipeline only needs crop and flip
- Probes see features of the unrotated images only
- No cross-sample loss terms, so nothing is gathered under DDP

**Example Config:**

.. code-block:: yaml

    module:
      _target_: stable_pretraining.methods.RotNet
      encoder_name: nin
      num_blocks: 4
      feature_block: 2
