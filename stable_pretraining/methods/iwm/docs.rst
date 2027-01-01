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
