"""CPLearn projector onto a frozen dictionary of random bipolar codes."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CPLearnProjector"]


class CPLearnProjector(nn.Module):
    """CPLearn projector (Eq. 1): embeddings matched against frozen random codes.

    Computes ``H = act(BN(Linear(Z)))`` and returns the code logits
    ``H @ W / tau``, where ``W`` is a frozen ``f x c`` matrix with i.i.d.
    Rademacher (+/-1) entries and::

        tau = f / (sqrt(n) * log((1 - eps * (c - 1)) / eps))

    with ``n`` the batch size. ``softmax`` of the output gives the code
    assignment probabilities ``P``; ``argmax`` gives the cluster assignment.

    Note:
        **epsilon.** Footnote 3 of the paper states ``eps = 1e-8``
        throughout, while the Algorithm 1 pseudocode writes ``eps: 1e-6``.
        The official code uses ``1e-8``, which is the default. ``eps`` is the
        probability given to non-assigned codes at the optimum (Lemma 1), so
        it must satisfy ``0 < eps < 1/c``; ``log((1 - eps * (c - 1)) / eps)``
        sets the logit scale (about 18.4 for ``1e-8``, 13.8 for ``1e-6``).

        **activation.** Eq. 1 uses ``H = sqrt(f / n) * L2-norm(.)``. Then
        ``sqrt(f / n)`` cancels against the ``sqrt(n)`` in ``tau`` and the
        logits reduce to ``log((1 - eps * (c - 1)) / eps) * cos(h, w_j)``,
        independent of the batch size. Section 3.3 says experiments replace
        the L2 normalization with ``tanh`` but does not say whether the
        ``sqrt(f / n)`` scale or ``tau`` change. The official code applies
        ``tanh`` with no scale and keeps ``tau``, so the logits become
        ``sqrt(n) * log((1 - eps * (c - 1)) / eps) * (tanh(h) . w_j) / f``:
        up to ``sqrt(n)`` times larger than with L2 and dependent on the
        (per-device) batch size. ``"tanh"`` (default) reproduces the official
        code and ``"l2"`` reproduces Eq. 1.

        **embedding size.** The paper sets ``f`` to the backbone output size,
        while the official ResNet-18 config first maps the 512-d features to
        ``f = 2048`` with the linear layer. ``projector_dim`` controls ``f``.

    The codes are a buffer: they are not trained, they are saved in
    checkpoints, and DDP broadcasts them from rank 0, so all ranks share the
    same dictionary even without ``seed``.

    Args:
        in_dim (int): Backbone feature dimension.
        projector_dim (int, optional): Embedding dimension ``f``. Default is 2048.
        dictionary_size (int, optional): Number of codes ``c``. The paper
            recommends ``c >> f``. Default is 16384.
        activation (str, optional): ``"tanh"`` or ``"l2"``. Default is ``"tanh"``.
        epsilon (float, optional): Probability of the non-assigned codes at
            the optimum; sets the logit scale (see Note). Default is 1e-8.
        seed (int, optional): Seed for sampling the codes. If None, the global
            torch RNG is used. Default is None.
    """

    def __init__(
        self,
        in_dim: int,
        projector_dim: int = 2048,
        dictionary_size: int = 16384,
        activation: str = "tanh",
        epsilon: float = 1e-8,
        seed: Optional[int] = None,
    ):
        super().__init__()
        if activation not in ("tanh", "l2"):
            raise ValueError(f"activation must be 'tanh' or 'l2', got {activation!r}")
        if not 0 < epsilon < 1 / dictionary_size:
            raise ValueError(
                f"epsilon must lie in (0, 1/dictionary_size) = (0, {1 / dictionary_size:g}), "
                f"got {epsilon:g}"
            )
        self.projector_dim = projector_dim
        self.dictionary_size = dictionary_size
        self.activation = activation
        self.epsilon = epsilon
        self.log_odds = math.log((1 - epsilon * (dictionary_size - 1)) / epsilon)

        self.linear = nn.Linear(in_dim, projector_dim)
        self.bn = nn.BatchNorm1d(projector_dim)

        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
        codes = torch.randint(
            0, 2, (projector_dim, dictionary_size), generator=generator
        )
        self.register_buffer("codes", 2.0 * codes.float() - 1.0)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Return the embeddings ``H``, shape ``[N, f]``."""
        h = self.bn(self.linear(x))
        if self.activation == "l2":
            return F.normalize(h, dim=-1) * math.sqrt(self.projector_dim / h.size(0))
        return torch.tanh(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the code logits ``H @ W / tau``, shape ``[N, c]``."""
        h = self.embed(x)
        tau = self.projector_dim / (math.sqrt(h.size(0)) * self.log_odds)
        return (h @ self.codes) / tau
