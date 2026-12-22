Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network, or a ``TeacherStudentWrapper`` for the EMA target
- ``projector``: Projection head, wrapped like ``backbone``
- ``sacreg_z``, ``sacreg_h``: SACReg losses on the view centers of the projections and of the backbone features
- ``slice_step``: Long buffer counting the steps, which seeds the SACReg bases
- ``w_inv``, ``beta_z``, ``beta_h``: Weights of the invariance and SACReg terms

**Key Features:**

- Invariance between two or more views, pairwise or to an EMA target
- SACReg pushes the view centers toward an isotropic Gaussian on random orthonormal bases
- No negative pairs needed
