stable_pretraining.backbone
===========================
.. module:: stable_pretraining.backbone
.. currentmodule:: stable_pretraining.backbone

The backbone module provides neural network architectures and utilities for self-supervised learning.

Architectures
-------------

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   MLP
   Resnet9
   NetworkInNetwork
   ConvMixer
   Jet
   TS2VecEncoder

Utility Functions
-----------------

.. autosummary::
   :toctree: gen_modules/
   :template: myfunc_template.rst

   capi_backbone
   from_timm
   from_torchvision
   remap_vit_adamw_state
   set_embedding_dim

Specialized Modules
-------------------

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   TeacherStudentWrapper
   DirectPredictor
   IterNorm
   EvalOnly
   PointTokenizer
   PointSequencer
   PointTokenTransformer
   DIMEmbedding
   LocalGlobalCritic

.. autosummary::
   :toctree: gen_modules/
   :template: myfunc_template.rst

   farthest_point_indices
