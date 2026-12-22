.. _method-spectral_cl:

SpectralCL
==========

.. currentmodule:: stable_pretraining.methods

Contrastive learning with the spectral contrastive loss, which pulls positive pairs together and pushes squared inner products of independent pairs to zero.

- **Family:** Contrastive
- **Paper:** :cite:`haochen2021provable` (`HaoChen et al., 2021 <https://arxiv.org/abs/2106.04156>`__)
- **Class:** :class:`stable_pretraining.methods.SpectralCL`
- **Forward function:** :func:`stable_pretraining.forward.spectral`
- **Losses:** :class:`~stable_pretraining.losses.SpectralContrastiveLoss`
- **Source:** ``stable_pretraining/methods/spectral_cl/``

Method class
------------

.. autoclass:: stable_pretraining.methods.SpectralCL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.spectral

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

Compose the same dictionary training interface used by ``spt.SpectralCL`` with
custom components:

.. code-block:: python

    import stable_pretraining as spt

    module = spt.Module(
        forward=spt.forward.spectral,
        backbone=backbone,
        projector=projector,
        spectral_loss=spt.losses.SpectralContrastiveLoss(mu=10.0),
        optim={"optimizer": {"type": "SGD", "lr": 0.06}},
    )
