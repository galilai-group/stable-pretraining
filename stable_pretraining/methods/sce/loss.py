import torch
import torch.nn as nn
import torch.nn.functional as F

# GENERAL NOTES
# online encoder = student learns image representations using backprop
# momentum encoder = teacher produces stables representations using ema

# query = representation of the current images first augmented view (from online encoder)
# key = representation of the current images second augmented view (from momentum encoder)

# queue = collection of key representations saved from prev batches (from momentum encoder)

# Suppose we have:
# - queries: [8, 128] — eight current online representations
# - keys: [8, 128] — their corresponding momentum representations
# - queue: [100, 128] — 100 previously stored momentum representations
# The resulting logits tensor has shape [8, 101]


class SCELoss(nn.Module):
    """Similarity Contrastive Estimation loss (Denize et al., Eqs. 3, 6-8).

    Soft-target cross-entropy between the student distribution over
    ``[positive key, queue]`` (temperature ``temperature``) and the target
    ``lambda_weight * one_hot(positive) + (1 - lambda_weight) * s``, where ``s``
    is the teacher key's softmax similarity to the queue (temperature
    ``target_temperature``) with zero mass on the positive.

    Args:
        temperature: Student temperature ``tau`` (paper: 0.1).
        target_temperature: Teacher temperature ``tau_m`` (paper: 0.07).
        lambda_weight: Weight ``lambda`` of the one-hot positive (paper: 0.5).

    Reference:
        https://arxiv.org/abs/2111.14585
    """

    def __init__(
        self,
        temperature: float = 0.1,
        target_temperature: float = 0.07,  # smaller = teacher favors the most similar examples
        lambda_weight: float = 0.5,
    ):
        super().__init__()

        self.temperature = temperature
        self.target_temperature = target_temperature
        self.lambda_weight = lambda_weight

        if temperature <= 0:
            raise ValueError("temperature must be positive")

        if target_temperature <= 0:
            raise ValueError("target_temperature must be positive")

        if not 0 <= lambda_weight <= 1:
            raise ValueError("lambda_weight must be between 0 and 1")

    def forward(self, queries, keys, queue):
        """Compute the SCE loss.

        Args:
            queries: Student projections ``[N, D]`` (gradients flow).
            keys: Teacher projections of the other view ``[N, D]`` (positives).
            queue: Teacher keys of previous steps ``[K, D]`` (``K`` may be 0).

        Returns:
            Scalar loss. With an empty queue the targets are one-hot on the
            positive, the only logit, so the loss is 0.
        """
        # normalize to unit length
        queries = F.normalize(queries, dim=-1)
        keys = F.normalize(keys, dim=-1)
        queue = F.normalize(queue, dim=-1)

        # similarity to the matching positive key
        positive_logits = (queries * keys).sum(dim=-1, keepdim=True)

        # similarities to stored queue representations
        negative_logits = queries @ queue.T

        # put the positive match at column 0
        logits = torch.cat([positive_logits, negative_logits], dim=1) / self.temperature

        """Rather than treating all queued representations as equally incorrect targets,
        the momentum encoder measures their relative similarity"""

        # No relational targets exist when the queue is empty.
        if queue.shape[0] == 0:
            return -F.log_softmax(logits, dim=1)[:, 0].mean()

        # Teacher similarities to previously stored keys.
        relational_logits = keys @ queue.T

        # Normalize only across the queued representations.
        negative_probs = F.softmax(
            relational_logits / self.target_temperature,
            dim=1,
        )

        # The positive has zero probability in the relational distribution.
        relational_probs = torch.cat(
            [torch.zeros_like(positive_logits), negative_probs],
            dim=1,
        )

        # Hard target: the positive match is at index 0
        hard_targets = torch.zeros_like(relational_probs)
        hard_targets[:, 0] = 1.0

        # put into one target distribution
        targets = (
            self.lambda_weight * hard_targets
            + (1 - self.lambda_weight) * relational_probs
        )

        """calculating the sce loss"""
        # Numerical stability: compute log probabilities directly
        log_probs = F.log_softmax(logits, dim=1)

        # Soft-target cross-entropy
        loss = -(targets.detach() * log_probs).sum(dim=1).mean()

        return loss
