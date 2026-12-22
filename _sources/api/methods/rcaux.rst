.. _method-rcaux:

RC-aux
======

.. currentmodule:: stable_pretraining.methods

Adds a budget-conditioned reachability objective to multi-horizon latent prediction so that latent world models become plannable.

- **Family:** World Models
- **Paper:** :cite:`li2026rcaux` (`Li et al., 2026 <https://arxiv.org/abs/2605.07278>`__)
- **Class:** :class:`stable_pretraining.methods.RCaux`
- **Forward function:** :func:`stable_pretraining.forward.rcaux`
- **Losses:** :class:`~stable_pretraining.losses.RCauxLoss`
- **Source:** ``stable_pretraining/methods/rcaux/``

Method class
------------

.. autoclass:: stable_pretraining.methods.RCaux
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.rcaux

Components
----------

.. autoclass:: stable_pretraining.losses.BudgetConditionedReachabilityHead
   :members:

.. autoclass:: stable_pretraining.losses.RCauxLoss
   :members:

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``world_model``: A module that returns trajectory embeddings with shape
  ``(batch, time, embedding_dim)`` and open-loop predictions with shape
  ``(batch, horizon, embedding_dim)``.
- ``rcaux_loss``: A
  :class:`~stable_pretraining.losses.RCauxLoss` instance configured for the
  world model's embedding dimension and maximum planning horizon.
- ``context_index``: Optional index of the first encoded target aligned with
  the prediction at horizon one.

**Example:**

.. code-block:: python

    import stable_pretraining as spt
    from stable_pretraining.forward import rcaux
    from stable_pretraining.losses import RCauxLoss

    module = spt.Module(
        forward=rcaux,
        world_model=world_model,
        rcaux_loss=RCauxLoss(embedding_dim=256, max_horizon=5),
        context_index=4,
        optim={"optimizer": {"type": "AdamW", "lr": 3e-4}},
    )

The world model remains architecture-specific. RC-aux adds multi-horizon
prediction supervision and a budget-conditioned reachability objective to its
outputs. During evaluation, only the ``embedding`` output is required.

Usage notes
~~~~~~~~~~~

RC-aux combines multi-horizon latent prediction with budget-conditioned
reachability. Supply a world model that returns ``embedding`` (B, T, D),
``prediction`` (B, K, D), and optionally ``regularization_loss``::

    import stable_pretraining as spt

    model = spt.RCaux(
        world_model=world_model,
        embedding_dim=256,
        max_horizon=5,
        context_index=1,
        reachability_weight=0.35,
    )
    model.optim = {"optimizer": {"type": "AdamW", "lr": 3e-4}}
    spt.Manager(trainer=trainer, module=model, data=data, seed=0)()

The method delegates to :func:`stable_pretraining.forward.rcaux`. In evaluation
mode only ``embedding`` is required. Under DDP, cross-trajectory negatives come
from the local batch on each rank (per GPU); there is no global latent gather.
A local batch of one omits cross-trajectory negatives.

For full-state checkpoint resume, recreate the same model and loss configuration
and pass an absolute checkpoint path to ``Manager`` with ``weights_only=False``.
See ``benchmarks/rcaux/README.md`` for the complete prediction-only versus RC-aux
training comparison, dataset collection command, and measured results.
