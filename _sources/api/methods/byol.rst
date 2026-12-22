.. _method-byol:

BYOL
====

.. currentmodule:: stable_pretraining.methods

Trains an online network with a predictor to regress the projection of another view produced by an exponential-moving-average target network, without negative pairs.

- **Family:** Contrastive
- **Paper:** :cite:`grill2020bootstrap` (`Grill et al., 2020 <https://arxiv.org/abs/2006.07733>`__)
- **Class:** :class:`stable_pretraining.methods.BYOL`
- **Forward function:** :func:`stable_pretraining.forward.byol`
- **Losses:** :class:`~stable_pretraining.losses.BYOLLoss`
- **Callbacks (forward-function form):** ``TeacherStudentCallback``
- **Source:** ``stable_pretraining/methods/byol/``

Method class
------------

.. autoclass:: stable_pretraining.methods.BYOL
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.byol

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Online network backbone
- ``projector``: Online network projector
- ``predictor``: Online network predictor
- ``target_backbone``: Target network backbone (momentum encoder)
- ``target_projector``: Target network projector

**Key Features:**

- Uses momentum encoder for target network
- No negative pairs required
- MSE loss between predictions and targets

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.byol
      backbone: ...
      projector: ...
      predictor:
        _target_: torch.nn.Sequential
        _args_:
          - _target_: torch.nn.Linear
            in_features: 256
            out_features: 4096
          - _target_: torch.nn.BatchNorm1d
            num_features: 4096
          - _target_: torch.nn.ReLU
          - _target_: torch.nn.Linear
            in_features: 4096
            out_features: 256
