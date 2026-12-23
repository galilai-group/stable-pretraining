.. _method-capi:

CAPI
====

.. currentmodule:: stable_pretraining.methods

Masked image modeling that predicts, from visible patches, the online clusters of an EMA teacher's patch features.

- **Family:** Masked Image Modeling
- **Paper:** :cite:`darcet2025capi` (`Darcet et al., 2025 <https://arxiv.org/abs/2502.08769>`__)
- **Class:** :class:`stable_pretraining.methods.CAPI`
- **Forward function:** :func:`stable_pretraining.forward.capi`
- **Losses:** :class:`~stable_pretraining.losses.CAPILoss`
- **Callbacks (forward-function form):** ``CAPIEMA``
- **Source:** ``stable_pretraining/methods/capi/``

Method class
------------

.. autoclass:: stable_pretraining.methods.CAPI
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.capi

Components
----------

.. autoclass:: stable_pretraining.methods.capi.CAPIEMA
   :members:

.. autoclass:: stable_pretraining.losses.CAPILoss
   :members:

Notes
-----

Usage notes
~~~~~~~~~~~

CAPI :cite:`darcet2025capi` predicts position-wise balanced teacher clusters
from visible student patches. Use ``spt.CAPI`` with ``spt.Manager`` and a
single BCHW tensor under ``image``. Image height and width must be divisible
by the patch size, with enough patches to retain both visible and masked tokens.
The method class installs its EMA callback automatically.
Embeddings average teacher patches, excluding registers; select the student
with ``representation="student"``. Schedules count optimizer updates;
``accumulation_steps`` does not enlarge the assignment-balancing batch.

For an existing ImageFolder directory (one subdirectory per class), run from
the repository root:

.. code-block:: bash

   CAPI_TRAIN_DIRECTORY=/path/to/images spt run examples/capi_config.yaml

The configuration supplies a single normalized 224-pixel crop per image;
labels are available to evaluation callbacks but are not used by the SSL loss.
Its architecture and schedules use author-scale defaults, which require
substantial GPU memory. For a reduced-scale example and frozen-feature
evaluation, run the following command from the repository root.

.. code-block:: bash

   python benchmarks/imagenet10/capi-vit-small.py

The benchmark downloads Imagenette and CIFAR-10 if needed.
