Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Student/teacher encoder wrapper
- ``projector``: Student/teacher projection head
- ``sce_loss``: Similarity Contrastive Estimation loss
- ``queue``: Queue of previously generated teacher representations

During training, the queue is updated automatically after computing the loss.
In distributed training, teacher keys are gathered across ranks so that all
ranks maintain the same queue. Distributed batches must have equal sizes.
