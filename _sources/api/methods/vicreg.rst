.. _method-vicreg:

VICReg
======

.. currentmodule:: stable_pretraining.methods

Regularizes the projections of two views with an invariance (MSE) term, a per-dimension variance hinge and a covariance decorrelation penalty.

- **Family:** Feature Redundancy Reduction
- **Paper:** :cite:`bardes2021vicreg` (`Bardes et al., 2022 <https://arxiv.org/abs/2105.04906>`__)
- **Class:** :class:`stable_pretraining.methods.VICReg`
- **Forward function:** :func:`stable_pretraining.forward.vicreg`
- **Losses:** :class:`~stable_pretraining.losses.VICRegLoss`
- **Source:** ``stable_pretraining/methods/vicreg/``

Method class
------------

.. autoclass:: stable_pretraining.methods.VICReg
   :members:
   :show-inheritance:
   :no-undoc-members:
   :exclude-members: forward_fn, meta, inputs

Forward function
----------------

.. autofunction:: stable_pretraining.forward.vicreg

Notes
-----

Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Feature extraction network
- ``projector``: Projection head
- ``vicreg_loss``: VICReg loss (variance + invariance + covariance)

**Key Features:**

- Variance regularization to maintain information
- Invariance to augmentations
- Covariance regularization to decorrelate features

**Example Config:**

.. code-block:: yaml

    module:
      forward: stable_pretraining.forward.vicreg
      backbone: ...
      projector: ...
      vicreg_loss:
        _target_: stable_pretraining.losses.VICRegLoss
        sim_coeff: 25.0
        std_coeff: 25.0
        cov_coeff: 1.0
        fused: false

Optional Triton regularization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``VICReg(fused_vicreg=True)`` or pass ``fused=True`` to ``VICRegLoss``.
PyTorch is the default. For wide projections the fused path computes a
sample Gram matrix instead of materializing the feature covariance. It
accumulates in FP32, including under autocast. When subtracting the
diagonal would leave at most 1% of the squared norm, it recomputes the
off-diagonal terms in tiles to limit cancellation.

This path supports first-order training on NVIDIA Ampere or newer with
Triton installed, TF32 matmul disabled, and two matching FP32, FP16 or
BF16 projections. Supported global batch sizes are 256 and 512 with
projection widths of 2048, 4096 or 8192. Other configurations fall back
to PyTorch. Eager execution warns once per loss instance and gives the
reason. For example, ``torch.set_float32_matmul_precision("high")`` enables
TF32 matmul. Use the default for higher-order derivatives.

Under DDP, pass equal-sized local batches. Similarity stays local while
variance and covariance use gathered projections. Backpropagate the
local loss directly. For logging, average detached losses across ranks.
The built-in forward already does this with ``sync_dist=True``.

Run ``python benchmarks/benchmark_vicreg.py`` to measure the loss and
backward pass on your GPU. Training speed also depends on the backbone,
projector and communication costs.
