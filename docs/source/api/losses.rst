stable_pretraining.losses
=========================

.. module:: stable_pretraining.losses
.. currentmodule:: stable_pretraining.losses

Losses shared by several methods, or generic building blocks, live in
``stable_pretraining.losses``. A loss used by a single method lives in that
method's folder and is documented on the method's page (see :doc:`methods`); it
is still importable as ``stable_pretraining.losses.<Name>``.

.. autosummary::
   :toctree: gen_modules/
   :template: myclass_template.rst

   NTXEntLoss
   NegativeCosineSimilarity
   VICRegLoss
   BarlowTwinsLoss
   CLIPLoss
   LeWMLoss
   ControllabilityGramRegLoss
   SigLIPLoss
   SpectralContrastiveLoss
   BYOLLoss
   DINOv2Loss
   iBOTPatchLoss
   MAELoss
   SwAVLoss
   VCRegLoss
