Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: ``TeacherStudentWrapper`` around a timm ViT built with ``dynamic_img_size=True``
- ``cls_head``: ``TeacherStudentWrapper`` around the CLS projection head (ends in ``L2Norm``)
- ``patch_head``: ``TeacherStudentWrapper`` around the patch projection head (ends in ``L2Norm``)
- ``mask_token``: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
- ``simdinov2_loss``: ``SimDINOv2Loss`` (compression + coding-rate expansion + masked patches)

**Key Features:**

- No prototypes, softmax, centering or Sinkhorn-Knopp
- Coding-rate regularizer on the student's global views prevents collapse
- Shares its training step with the ``SimDINOv2`` method class
- Requires ``TeacherStudentCallback`` for the EMA teacher

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.simdinov2
      backbone:
        _target_: stable_pretraining.TeacherStudentWrapper
        student:
          _target_: timm.create_model
          model_name: vit_small_patch16_224
          num_classes: 0
          dynamic_img_size: true
      cls_head: ...
      patch_head: ...
      mask_token: ...
      simdinov2_loss:
        _target_: stable_pretraining.losses.SimDINOv2Loss
        eps: 0.05

    callbacks:
      - _target_: stable_pretraining.callbacks.TeacherStudentCallback
