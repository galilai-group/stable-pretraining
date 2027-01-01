import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce(
    pos_similarity_score: torch.Tensor,
    neg_similarity_score: torch.Tensor,
) -> torch.Tensor:
    """Compute InfoNCE loss from positive and negative similarity scores.

    Args:
        pos_similarity_score: Positive similarity scores, shape [B].
        neg_similarity_score: Negative similarity scores, shape [B, N].

    Returns:
        Per-example contrastive loss, shape [B].
    """
    all_logits = torch.cat(
        [pos_similarity_score.unsqueeze(-1), neg_similarity_score], dim=-1
    )  # put positive and negative similarity score into a tensor / torch.cat concatenates vectors
    info_nce_loss = torch.logsumexp(all_logits, dim=-1) - pos_similarity_score
    return info_nce_loss


@torch.no_grad()
def dense_correspondence(
    q: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Find the best matching spatial location between two feature maps.

    Args:
        q: Query feature maps, shape [B, C, H, W].
        k: Key feature maps, shape [B, C, H, W].

    Returns:
        Indices of the most similar key locations for each query location.
    """
    fq = F.normalize(q.flatten(2), dim=1)
    fk = F.normalize(k.flatten(2), dim=1)
    sim = torch.bmm(fq.transpose(1, 2), fk)
    return sim.argmax(dim=2)


def global_contrastive_loss(
    q: torch.Tensor,
    k_positive: torch.Tensor,
    k_negative: torch.Tensor,
    temperature: float,
    exclude_self: bool = False,
) -> torch.Tensor:
    """Compute global contrastive loss using positive and negative keys.

    Args:
        q: Global query representations, shape [B, D].
        k_positive: Corresponding positive key representations, shape [B, D].
        k_negative: Negative key representations, shape [N, D].
        temperature: Temperature used to scale similarity logits.
        exclude_self: Whether to mask each query's corresponding in-batch key.

    Returns:
        Mean global contrastive loss.
    """
    q = F.normalize(q, dim=-1)
    k_positive = F.normalize(k_positive, dim=-1).detach()
    k_negative = F.normalize(k_negative, dim=-1).detach()

    neg_logits = torch.einsum("bd,nd->bn", q, k_negative)
    if exclude_self:  # ensure that a query view (q) does not have a negative correspondence with itself
        own = torch.eye(q.size(0), dtype=torch.bool, device=q.device)
        neg_logits = neg_logits.masked_fill(own, float("-inf"))

    pos_logit = (q * k_positive).sum(dim=-1)  # (B,)
    return info_nce(pos_logit / temperature, neg_logits / temperature).mean()


def dense_contrastive_loss(
    r: torch.Tensor,
    t_all: torch.Tensor,
    idx: torch.Tensor,
    t_negative: torch.Tensor,
    temperature: float,
    exclude_self: bool = False,
) -> torch.Tensor:
    """Compute dense contrastive loss between spatial features.

    For each spatial feature in the input view, the function identifies
    its corresponding feature in the target view as a positive pair.
    Features in ``t_negative`` provide negative pairs. The resulting
    similarities are passed to InfoNCE.

    Args:
        r: Spatial features from the input view, shaped [B, S, D],
            where B is the batch size, S is the number of spatial
            locations, and D is the feature dimension.
        t_all: Target features containing the positive correspondences,
            shaped [B, N, D].
        idx: Indices identifying the positive correspondence for each
            spatial feature in ``r``, shaped [B, S].
        t_negative: Target features used as negative samples,
            shaped [N_neg, D].
        temperature: Temperature scaling factor applied to similarities.
        exclude_self: If True, excludes features from the same batch
            index from the negative similarities. Defaults to False.

    Returns:
        Scalar tensor containing the mean InfoNCE loss across the
        spatial features and batch.
    """
    r = F.normalize(r, dim=-1)  # input view
    t_all = F.normalize(t_all, dim=-1).detach()
    t_negative = F.normalize(
        t_negative, dim=-1
    ).detach()  # all views with negative correspondence

    positive_correspondence = torch.gather(
        t_all, 1, idx.unsqueeze(-1).expand(-1, -1, t_all.size(-1))
    )

    negative_similarity_score = torch.einsum("bsd,nd->bsn", r, t_negative)
    if exclude_self:
        self_r = torch.eye(r.size(0), dtype=torch.bool, device=r.device)
        negative_similarity_score = negative_similarity_score.masked_fill(
            self_r[:, None, :], float("-inf")
        )

    positive_similarity_score = (r * positive_correspondence).sum(dim=-1)
    return info_nce(
        positive_similarity_score / temperature, negative_similarity_score / temperature
    ).mean()


def feature_map_to_feature_vector(x: torch.Tensor) -> torch.Tensor:
    """Convert spatial feature maps into sequences of feature vectors.

    Args:
        x: Feature maps, shape [B, D, H, W].

    Returns:
        Flattened feature vectors, shape [B, H*W, D].
    """
    return x.flatten(
        2
    ).transpose(
        1, 2
    )  # convert spatial feature map into feature vectors / flatten heit and width dimensions


class DenseCLLoss(nn.Module):
    """Combine global and dense contrastive objectives.

    Computes global image-level contrastive loss and spatially
    matched dense contrastive loss, optionally using queued
    representations as additional negative examples.

    With queues - the negatives are the keys stored in the queues, i.e. keys
    from *previous* steps. Under DDP these are keys gathered from *all* GPUs
    (``DenseCL`` all-gathers keys before enqueueing), and the queues are
    identical on every rank. The current batch's other images are not used as
    negatives.

    Without queues - (fallback): the negatives are the other images in the
    *local* batch of each GPU only. Nothing is gathered across GPUs, so under
    DDP each process contrasts against its own per-GPU batch. Each query's own
    image is masked out.

    Positives always come from the momentum branch for the same image: the
    global key for the global loss, and the best-matching key location for the
    dense loss.

    Args:
        temperature: Temperature used for contrastive similarity logits.
        dense_loss_weight: Weight assigned to the dense loss.
    """

    def __init__(
        self, temperature: float = 0.2, dense_loss_weight: float = 0.5
    ) -> None:
        """Initialize the DenseCL loss.

        Args:
            temperature: Temperature for contrastive logits.
            dense_loss_weight: Relative contribution of the dense loss.
        """
        super().__init__()
        self.temperature = temperature
        self.dense_loss_weight = dense_loss_weight

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        feat_q: torch.Tensor,
        feat_k: torch.Tensor,
        queue_global: torch.Tensor | None = None,
        queue_dense: torch.Tensor | None = None,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute combined global and dense contrastive loss.

        Args:
            q: Online global query representations.
            k: Momentum global key representations.
            r: Online dense query feature maps.
            t: Momentum dense key feature maps.
            feat_q: Online feature maps used for spatial correspondence.
            feat_k: Momentum feature maps used for spatial correspondence.
            queue_global: Previously stored global negative representations.
            queue_dense: Previously stored dense negative representations.
            return_parts: Whether to return individual global and dense losses.

        Returns:
            Combined contrastive loss, or a tuple containing the combined
            loss and a dictionary of individual loss components.
        """
        idx = dense_correspondence(feat_q, feat_k)
        t_all = feature_map_to_feature_vector(t)

        in_batch = queue_global is None or queue_dense is None
        if in_batch:
            neg_global = k  # (B, D)
            neg_dense = t_all.mean(dim=1)  # (B, D) one pooled vector per image
        else:
            neg_global, neg_dense = queue_global, queue_dense

        loss_global = global_contrastive_loss(
            q, k, neg_global, self.temperature, exclude_self=in_batch
        )
        loss_dense = dense_contrastive_loss(
            feature_map_to_feature_vector(r),
            t_all,
            idx,
            neg_dense,
            self.temperature,
            exclude_self=in_batch,
        )
        lam = self.dense_loss_weight
        loss = (1 - lam) * loss_global + lam * loss_dense
        if return_parts:
            return loss, {
                "loss_global": loss_global.detach(),
                "loss_dense": loss_dense.detach(),
            }
        return loss
