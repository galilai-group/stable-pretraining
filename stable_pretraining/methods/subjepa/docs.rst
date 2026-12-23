Forward function usage
~~~~~~~~~~~~~~~~~~~~~~

**Required Module Attributes:**

- ``backbone``: Observation encoder returning a flat latent vector per observation
- ``predictor``: Causal predictor taking latent and action histories
- ``subjepa_loss``: :class:`~stable_pretraining.losses.SubJEPALoss`

Training batches contain ``image`` with shape ``[batch, time, ...]`` and
``action`` with shape ``[batch, time - 1, action_dim]``. The function returns
next-latent predictions, embeddings, and loss components. Targets remain
differentiable. Without actions, evaluation returns observation embeddings.

Usage notes
~~~~~~~~~~~

``SubJEPA`` trains a shared observation encoder and causal action-conditioned
predictor without an EMA teacher. It combines next-latent MSE with Gaussian
regularization in frozen row-orthonormal subspaces. Targets retain gradients.

Call ``model(images, actions)`` with trajectories ``[batch, time, C, H, W]``
and actions ``[batch, time - 1, action_dim]`` (``model(batch, stage="fit")``
with ``image``/``action`` keys under :class:`~stable_pretraining.Manager`);
``model(images)`` embeds single observations. The latent is the projector
output (``projector_dims[-1]``, 192 in the paper). The default causal
predictor is compact; pass ``predictor=`` to reproduce a particular LeWM
architecture. Use 32 subspaces for the paper's 192-dimensional latent, or 16
for PushT. Tune ``regularization_weight`` on held-out data.

The regularizer follows the authors' released code by estimating characteristic
functions across the batch separately at each time step, rather than pooling
time and batch as described in the paper's equation 6. Under DDP, the statistic
uses differentiable global batch sums. Frozen projection matrices and the
random-direction step counter are checkpointed.

Run ``python benchmarks/digits/subjepa.py --epochs 20 --output /tmp/subjepa-digits``
for a small CPU diagnostic on translated sklearn handwritten digits. This
reports held-out dynamics errors and representation diagnostics; it does not
reproduce the paper's Two-Room, Reacher, PushT, or OGB-Cube planning results.
