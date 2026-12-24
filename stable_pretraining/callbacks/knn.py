from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as logging
from torch import Tensor

from ..utils.distance_metrics import compute_pairwise_distances_chunked

from .queue import find_or_create_queue_callback
from .utils import format_metrics_as_dict, get_data_from_batch_or_outputs, log_header


class OnlineKNN(Callback):
    """Weighted K-Nearest Neighbors online evaluator using queue discovery.

    This callback implements a weighted KNN classifier that evaluates the quality of
    learned representations during training. It automatically discovers or creates
    OnlineQueue callbacks to maintain circular buffers of features and labels, then
    uses this cached data to compute KNN predictions during validation.

    The KNN evaluation is performed by:
    1. Finding k nearest neighbors in the feature space
    2. Weighting neighbors by inverse distance with temperature scaling
    3. Using weighted voting to produce class predictions
    4. Computing specified metrics on the predictions

    Note:
        Auto-creates its own input and target ``OnlineQueue`` callbacks if
        none with matching keys are registered, so users typically only
        need to add ``OnlineKNN`` itself. Pass a manually-registered
        ``OnlineQueue`` only to override the default queue length or share
        a queue across multiple consumers.

    Args:
        name: Unique identifier for this callback instance. Used for logging and
            storing metrics.
        input: Key in batch dict containing input features to evaluate.
        target: Key in batch dict containing ground truth target labels.
        queue_length: Size of the circular buffer for caching features and labels.
            Larger values provide more representative samples but use more memory.
        metrics: Dictionary of metrics to compute during validation. Keys are metric
            names, values are metric instances (e.g., torchmetrics.Accuracy).
        input_dim: Expected dimensionality of input features. Can be int, tuple/list
            (will be flattened to product), or None to accept any dimension.
        target_dim: Expected dimensionality of targets. None accepts any dimension.
        num_classes: Total number of classes in the dataset. If ``None`` (default),
            the class count is inferred from the maximum label observed in the
            queue and current batch. **Always pass this explicitly when possible**:
            inference can produce a count smaller than the true number of classes
            when the queue has not yet seen every class (early training, small
            queue, many classes), which causes the prediction tensor to be
            narrower than the metric expects (e.g., ``torchmetrics.MulticlassAccuracy(10)``
            crashes if predictions are shape ``(B, 7)`` instead of ``(B, 10)``).
        k: Number of nearest neighbors to consider for voting. Default is 5.
        temperature: Temperature parameter for distance weighting. Lower values give
            more weight to closer neighbors. Default is 0.07.
        chunk_size: Batch size for memory-efficient distance computation. Set to -1
            to compute all distances at once. Default is -1.
        distance_metric: Distance metric for finding nearest neighbors. Options are
            'euclidean', 'squared_euclidean', 'cosine', 'manhattan'. Default is 'euclidean'.
        verbose: If ``True``, log extra per-step detail. ``None`` inherits the
            global ``spt`` verbosity setting.
        multi_label: Set to ``True`` when the targets are multi-hot vectors of shape
            ``[B, num_classes]`` (0/1, any dtype). Requires ``num_classes``. The
            prediction for each class is then the distance-weighted fraction of
            neighbors that have it, in ``[0, 1]``, and the metrics receive integer
            targets, as torchmetrics' multilabel metrics expect.

    Raises:
        ValueError: If k <= 0, temperature <= 0, or chunk_size is invalid, or if
            ``multi_label=True`` without ``num_classes``.

    Note:
        - The callback automatically handles distributed training by gathering data
        - Mixed precision is supported through automatic dtype conversion
        - Predictions are stored in batch dict with key '{name}_preds'
        - Metrics are logged with prefix 'eval/{name}_'
    """

    def __init__(
        self,
        name: str,
        input: str,
        target: str,
        queue_length: int,
        metrics: Dict,
        input_dim: Optional[Union[Tuple[int, ...], List[int], int]] = None,
        target_dim: Optional[int] = None,
        num_classes: Optional[int] = None,
        k: int = 5,
        temperature: float = 0.07,
        chunk_size: int = -1,
        distance_metric: Literal[
            "euclidean", "squared_euclidean", "cosine", "manhattan"
        ] = "euclidean",
        verbose: bool = None,
        multi_label: bool = False,
    ) -> None:
        super().__init__()

        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if chunk_size == 0 or chunk_size < -1:
            raise ValueError(f"chunk_size must be positive or -1, got {chunk_size}")
        if num_classes is not None and num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if multi_label and num_classes is None:
            raise ValueError("You must provide `num_classes` when `multi_label=True`.")

        if input_dim is not None and isinstance(input_dim, (list, tuple)):
            input_dim = int(np.prod(input_dim))

        self.name = name
        self.input = input
        self.target = target
        self.queue_length = queue_length
        self.input_dim = input_dim
        self.target_dim = target_dim
        self.num_classes = num_classes
        self.multi_label = multi_label
        self.k = k
        self.temperature = temperature
        self.chunk_size = chunk_size
        self.distance_metric = distance_metric
        self.metrics = metrics
        from .utils import resolve_verbose

        self.verbose = resolve_verbose(verbose)

        self._input_queue = None
        self._target_queue = None
        # Latch for the inference warning so we only emit it once per callback.
        self._warned_inferred_num_classes = False

    @property
    def state_key(self) -> str:
        """Unique identifier for this callback's state during checkpointing."""
        return f"OnlineKNN[name={self.name}]"

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Find or create queue callbacks and setup metrics."""
        log_header("OnlineKNN")
        logging.info(f"  name: {self.name}")
        if self._input_queue is None or self._target_queue is None:
            self._input_queue = find_or_create_queue_callback(
                trainer,
                self.input,
                self.queue_length,
                self.input_dim,
                torch.float32 if self.input_dim is not None else None,
                gather_distributed=True,
                create_if_missing=True,
            )
            logging.info(f"  input queue: {self.input}")

            self._target_queue = find_or_create_queue_callback(
                trainer,
                self.target,
                self.queue_length,
                self.target_dim,
                torch.long if self.target_dim is not None else None,
                gather_distributed=True,
                create_if_missing=True,
            )
            logging.info(f"  target queue: {self.target}")

            logging.info("  setting up metrics")
            pl_module.callbacks_metrics[self.name] = format_metrics_as_dict(
                self.metrics
            )

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Dict,
        batch: Dict,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Compute KNN predictions during validation."""
        input_data = get_data_from_batch_or_outputs(
            self.input, batch, outputs, caller_name=self.name
        )
        if input_data is None:
            return

        target_data = get_data_from_batch_or_outputs(
            self.target, batch, outputs, caller_name=self.name
        )
        if target_data is None:
            return

        cached_features = self._input_queue.data
        cached_labels = self._target_queue.data

        if cached_features is None or cached_labels is None:
            logging.warning(
                f"! {self.name}: queue data not available (not in validation?)"
            )
            return

        if cached_features.numel() == 0 or cached_labels.numel() == 0:
            logging.warning(
                f"! {self.name}: queue data is empty, skipping KNN computation"
            )
            return

        predictions = self._compute_knn_predictions(
            input_data, cached_features, cached_labels, target_data
        )

        if predictions is not None:
            prediction_key = f"{self.name}_preds"
            if prediction_key in batch:
                raise ValueError(f"Key '{prediction_key}' already exists in batch")
            batch[prediction_key] = predictions

            if self.multi_label:
                target_data = target_data.long()
            self._log_metrics(pl_module, predictions, target_data)

    @torch.no_grad()
    def _compute_knn_predictions(
        self,
        features: Tensor,
        cached_features: Tensor,
        cached_labels: Tensor,
        current_targets: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        """Compute KNN predictions."""
        batch_size = features.size(0)
        if self.multi_label:
            self._check_multi_hot(cached_labels)
            if current_targets is not None:
                self._check_multi_hot(current_targets)
        else:
            num_classes = self._resolve_num_classes(cached_labels, current_targets)

        if cached_features.device != features.device:
            cached_features = cached_features.to(features.device)
            cached_labels = cached_labels.to(features.device)

        k_actual = min(self.k, cached_features.size(0))

        if cached_features.dtype != features.dtype:
            cached_features = cached_features.float()
            features = features.float()

        chunk_size = batch_size if self.chunk_size == -1 else self.chunk_size
        dist_matrix = compute_pairwise_distances_chunked(
            cached_features,
            features,
            metric=self.distance_metric,
            chunk_size=chunk_size,
        )

        dist_weight, sim_indices = dist_matrix.topk(k=k_actual, dim=0, largest=False)

        dist_weight = 1 / dist_weight.add_(self.temperature)

        if self.multi_label:
            votes = cached_labels[sim_indices].to(dist_weight.dtype)
            weights = dist_weight.unsqueeze(-1)
            return (weights * votes).sum(0) / weights.sum(0)

        labels_1d = (
            cached_labels.squeeze(-1) if cached_labels.dim() > 1 else cached_labels
        )
        selected_labels = labels_1d[sim_indices].long()
        one_hot_labels = F.one_hot(selected_labels, num_classes=num_classes)

        predictions = (dist_weight.unsqueeze(-1) * one_hot_labels).sum(0)
        return predictions

    def _check_multi_hot(self, labels: Tensor) -> None:
        """Check that multi-label targets have shape ``[B, num_classes]``."""
        if labels.dim() != 2 or labels.size(1) != self.num_classes:
            raise ValueError(
                f"OnlineKNN[{self.name}]: multi_label=True expects multi-hot targets "
                f"of shape [B, {self.num_classes}], got {tuple(labels.shape)}."
            )

    def _resolve_num_classes(
        self,
        cached_labels: Tensor,
        current_targets: Optional[Tensor] = None,
    ) -> int:
        """Return the class count for one-hot prediction allocation (#373).

        When ``self.num_classes`` is set, it is honored — and we validate that
        all observed labels fit. When it is ``None``, we infer from
        ``max(cached_labels, current_targets) + 1`` and emit a one-time warning
        explaining the risk (the queue may not yet contain every class, in
        which case the prediction width can be smaller than the metric's
        ``num_classes`` argument and trigger a shape mismatch).
        """
        observed_max = int(cached_labels.max().item())
        if current_targets is not None and current_targets.numel() > 0:
            observed_max = max(observed_max, int(current_targets.max().item()))

        if self.num_classes is not None:
            if observed_max >= self.num_classes:
                raise ValueError(
                    f"OnlineKNN[{self.name}]: configured num_classes="
                    f"{self.num_classes} but observed label {observed_max} "
                    f">= num_classes. Increase num_classes to at least "
                    f"{observed_max + 1}."
                )
            return self.num_classes

        inferred = observed_max + 1
        if not self._warned_inferred_num_classes:
            logging.warning(
                f"OnlineKNN[{self.name}]: inferring num_classes={inferred} "
                f"from observed labels (max={observed_max}). This may not "
                f"match the true class count if the queue has not yet seen "
                f"every class — pass num_classes=<int> explicitly to avoid "
                f"a shape mismatch with metrics like MulticlassAccuracy."
            )
            self._warned_inferred_num_classes = True
        return inferred

    def _log_metrics(
        self, pl_module: LightningModule, predictions: Tensor, targets: Tensor
    ) -> None:
        """Compute and log validation metrics."""
        logs = {}
        for metric_name, metric in pl_module.callbacks_metrics[self.name][
            "_val"
        ].items():
            metric(predictions, targets)
            logs[f"eval/{self.name}_{metric_name}"] = metric

        pl_module.log_dict(logs, on_step=False, on_epoch=True)
