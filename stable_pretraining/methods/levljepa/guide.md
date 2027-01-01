# LeVLJEPA integration and validation

This implementation adds **LeVLJEPA: End-to-End Vision-Language Pretraining
Without Negatives** as a reusable method and composable forward function.
It follows the [official implementation](https://github.com/MLO-lab/LeVLJEPA)
at revision `1fd6545c38407f0ab98af3e59070df483914e92b`.

## Objective and gradients

For image/text encoder outputs, separate pre-projection heads produce `v` and
`t`. The vision predictor `p_v(v)` has the width of `t`, and the text predictor
`p_t(t)` has the width of `v`:

```text
prediction = (MSE(p_v(v), stopgrad(t)) + MSE(p_t(t), stopgrad(v))) / 2
loss = (1 - lambda_vision - lambda_text) * prediction
       + lambda_vision * SIGReg(v) + lambda_text * SIGReg(t)
```

The default weights are 0.02 per modality. An optional cosine alignment uses
the reference's `2 - 2*cos(prediction, target)` formula. Targets are detached
only for prediction; SIGReg continues to train both encoders. No negative
pairs, temperature, teacher, or EMA update is introduced.

The text encoder must return `[B, L, D]` hidden states (tensor, dictionary or
HuggingFace output). Pooling selects the last unmasked position, including
left-padded input. The example explicitly appends EOS before padding. Empty
text masks fail clearly instead of pooling padding.

SIGReg uses random unit directions, a 17-point grid on `[0, 3]`, Gaussian
characteristic-function weighting, and the two-sided trapezoidal statistic
from the reference. It runs in fp32 under mixed precision; explicit half/bfloat16
module conversions reconstruct quadrature constants in fp32 rather than
upcasting already-rounded constants. The random sequence
counter is checkpointed, advances during training only, and does not depend on
unrelated calls to the process RNG.

Under DDP, all ranks share directions and differentiably sum characteristic
function moments before forming the statistic. Global moments are normalized
by the true global count. The statistic is scaled by `global_count/world_size`,
matching the reference's local-batch scale for equal batches. Use equal batch
sizes on all ranks (`drop_last=True`) for the full objective's local means and
DDP gradient averaging. Gradient accumulation averages microbatch objectives;
it does not enlarge the batch used to estimate each SIGReg statistic.
All ranks must enter paired loss evaluation together;
use `stage="predict"` for inference without loss collectives.

The existing `methods.lejepa.SlicedEppsPulley` is not changed. It scales the
statistic by the global batch and advances its slice counter on every call; a
private regularizer keeps the reference's local-batch scale and advances its
counter only in training mode.

The implementation uses the framework MLP for the marginal and predictor heads.
Predictor dropout defaults to zero and can be set independently of the marginal heads.
The prediction term follows the pinned reference code’s elementwise-mean MSE.

## API

```python
import stable_pretraining as spt

model = spt.LeVLJEPA(
    vision_encoder=vision_encoder,  # returns [B, vision_dim]
    text_encoder=text_encoder,      # returns last_hidden_state [B, L, text_dim]
    vision_dim=192,
    text_dim=192,
    embedding_dim=192,
)
model.optim = {"optimizer": {"type": "AdamW", "lr": 2e-4}}  # optional override
output = model(batch, stage="fit")
output["loss"].backward()
```

The model returns a dict preserving batch metadata. `embedding` is the raw
vision feature for probes; `image_embedding` and `text_embedding` are the
regularized spaces. `image_prediction` means prediction **from image to text**,
and `text_prediction` means prediction **from text to image**. Loss components
are separately available. Supported stages are `fit`/`train`, `validate`/`val`,
`test`, and `predict`. Call `model.eval()` for inference, as usual.

To compose `spt.Module` directly, use `forward=spt.forward.levljepa` and attach
`vision_encoder`, `text_encoder`, `vision_pre_proj`, `text_pre_proj`,
`projector_vision`, `projector_text`, and `levljepa_loss` as attributes.

## Flickr8k example

The reduced example trains randomly initialized ViT and GPT-2 encoders through
`spt.Manager`. It draws seeded subsets from the train and validation splits of
`jxie/flickr8k` at revision `56f58c967835f7c508d684f36bd7897cca9d7634`.
For the paired CLIP control, use `--method clip` with the same seed and a fresh
output directory. Both methods share the encoder and marginal projection
architecture. CLIP uses the framework's `CLIPLoss` at temperature 0.07.
LeVLJEPA adds two cross-modal predictors.

```bash
python examples/levljepa_flickr8k.py \
  --train-samples 1024 --val-samples 256 --epochs 30 --seed 42 \
  --accelerator cpu --output runs/levljepa-flickr8k-seed42
```

The first run downloads the dataset and GPT-2 tokenizer. `--train-parquet` and `--val-parquet` accept already downloaded Flickr8k
shards with the same schema; `--train-parquet` can take multiple shard paths.
`--tokenizer` also accepts a local directory.

By default, training uses `caption_0`. With `--caption-mode random`, each
training image uses one of its five captions per epoch, seeded by the run seed,
epoch and image index. Caption choices are independent of model RNG consumption
and repeat across objectives for identical image ordering. Validation keeps
`caption_0`; image identity, rather than caption rows, defines the data split.

The example computes R@1, R@5 and R@10 on the validation gallery before and
after training. Each query has one positive identified by the paired image.
LeVLJEPA scores predictions against opposite-modality embeddings, and CLIP
scores image against text embeddings. The example writes metrics to
`results.json` and saves a resumable `final.ckpt`.

To continue an interrupted run, repeat its training command with the same data,
preprocessing and learning-rate schedule. Set `--resume` to the checkpoint and
give `--output` a fresh directory. The original protocol, results and checkpoint
stay in their original directory. The example checks the total number of
updates, warmup length and learning rates before training. A checkpoint that
has reached its update budget has no remaining steps to resume.

The checkpoint carries the initial retrieval metrics and epoch history into the
new report. For older `final.ckpt` files the example can recover these from the
matching original `results.json`. If the earlier history is unavailable,
`history_start_step` identifies the checkpoint step where the new measurements
begin. Resuming restores the optimizer and scheduler. The shuffled data loader
can visit samples in a different order after a restart.

## Paired CC12M benchmarks

From the repository root, follow `benchmarks/levljepa/README.md` to prepare the
pinned CC12M subsets, train either method and evaluate the final checkpoints.
The README lists the exact commands and recorded values for ADE20K segmentation,
Oxford-IIIT Pets and FGVC-Aircraft linear probes, and development-set retrieval.
The two 128k runs use pretraining seeds 42 and 44. The 1M runs use seed 42
with separate 5,000- and 10,000-update schedules.

The benchmark runs the same public example with `--profile base` and
`--manifest-root`. This selects ViT-B/16 at 224 pixels, 12-layer GPT-2,
77 text tokens, 768-dimensional embeddings and 4,096 SIGReg directions.
The data loader verifies image checksums and rejects overlap between the
training and development splits. A separate random generator controls
shuffling, and the run seed, epoch and sample index determine augmentation.
Each training command checks the shared encoder and projection initializer
before the first update. The full benchmark requires a BF16-capable CUDA GPU.

With the 128k recipe, LeVLJEPA scored higher than the paired CLIP control on
ADE20K at both seeds. CLIP scored higher on ADE20K with the 1M/5,000 recipe,
on both 128k seed-42 classification probes, and on 1M/10,000 development
retrieval. The recipes change data volume, batch size and update count together.
The segmentation protocol approximates the paper's evaluation.

## Reproducible frozen ADE20K probe

`examples/levljepa_ade20k.py` reads an existing ADEChallengeData2016 directory
and a saved vision checkpoint; it never downloads datasets or model weights.
It uses the native `Module`/`Manager` path, a frozen timm ViT, a single linear
1×1 head and existing AdamW/cosine configuration. It does not introduce a new
training framework or a stopping/checkpoint callback.

Prepare the original structure outside the repository:

```text
ADEChallengeData2016/
  images/training/*.jpg
  images/validation/*.jpg
  annotations/training/*.png
  annotations/validation/*.png
```

For a native reduced width-192/depth-4, 96px/patch-8 checkpoint:

```bash
python examples/levljepa_ade20k.py \
  --data /data/ADEChallengeData2016 \
  --checkpoint /checkpoints/final.ckpt \
  --output /results/ade-native-seed42 --seed 42
```

For a custom ViT, match `--width`, `--depth`, `--heads`, `--image-size` and
`--patch-size` to the training configuration. Strict loading checks parameter
names and tensor shapes. Different attention-head counts can use identical
projection shapes while splitting the features differently. Read the original
head count from the training configuration and pass it as `--heads`. When
using `--timm-model`, the named timm architecture supplies the head count.
The CLIP control's native checkpoint uses the same `vision_encoder.*` prefix.
For a random encoder use `--format random` without a checkpoint and retain the
same architecture and seed.

A released author ViT-B/16 encoder can be used as an **evaluation positive
control**, separately from our trained results:

```bash
python examples/levljepa_ade20k.py \
  --data /data/ADEChallengeData2016 \
  --checkpoint /checkpoints/vision_encoder.safetensors --format author \
  --timm-model vit_base_patch16_224 --image-size 224 \
  --max-cache-gib 12 --output /results/ade-author-seed42
```

This example uses ImageNet normalization and deterministic square resizing;
it is a fixed diagnostic choice, not an assertion of the paper's unpublished
segmentation preprocessing details. Backbone features are cached as fp16 in
host RAM, subject to `--max-cache-gib`; no feature dataset is copied to disk.
The head trains for 20 epochs at default lr=0.001, weight_decay=0.0001, batch
size 32, with step-wise cosine decay to zero. Both training and inference
use fp32 arithmetic. Architecture and head configuration remain identical
across matched controls.

Training masks use nearest-neighbor resizing. Original labels 1..150 map to
0..149; original labels 0 and 255 are ignored. At evaluation, logits are
bilinearly resized to each original annotation size, with class chunks
limiting memory. Confusion counts determine pixel accuracy and class mIoU
over classes with nonzero union; the output includes the full confusion
matrix for independent recomputation. This evaluates official validation,
not hidden test labels.

`results.json` records the complete configuration, image counts, optimizer
steps, frozen encoder hash, initial head hash and final metrics. Frozen state
and expected update count are checked. A separate head checkpoint is saved.
Use a fresh output directory per run; existing results are not overwritten.
`--limit-train`, `--limit-val`, `--epochs`, `--device cpu` and `--workers 0`
support a bounded smoke check, which is not a full-data result.

## Verification

Run tests from a disposable working directory: repository test fixtures may
delete `outputs/` relative to their current directory. Retained experiment
artifacts must be kept elsewhere.

```bash
LEV_REPO=/absolute/path/stable-pretraining
cd "$(mktemp -d)"
PYTHONPATH="$LEV_REPO" python -m pytest \
  "$LEV_REPO/stable_pretraining/tests/methods/levljepa/test_levljepa.py" \
  "$LEV_REPO/stable_pretraining/tests/methods/levljepa/test_levljepa_ade20k.py" \
  "$LEV_REPO/stable_pretraining/tests/unit/test_clip_loss.py" \
  "$LEV_REPO/stable_pretraining/tests/methods/levljepa/test_levljepa_training.py" -q

# On a machine with two CUDA GPUs:
PYTHONPATH="$LEV_REPO" python -m pytest \
  "$LEV_REPO/stable_pretraining/tests/methods/levljepa/test_levljepa_training.py" \
  -m gpu -k nccl -q
```

The tests cover detached targets, formula/gradient agreement, half/bfloat16
quadrature constants, padding, composable/native parity, full-state resume,
real CPU gloo, MPS and two-GPU NCCL/SyncBatchNorm where available. ADE checks
independently verify label mapping, void exclusion and perfect native-mask
confusion counts.

## Sources

- [Pinned author implementation](https://github.com/MLO-lab/LeVLJEPA/tree/1fd6545c38407f0ab98af3e59070df483914e92b)
- [Paper](https://arxiv.org/html/2607.00784v1)
- [Flickr8k mirror revision](https://huggingface.co/datasets/jxie/flickr8k/tree/56f58c967835f7c508d684f36bd7897cca9d7634)
- [ADE20K dataset and download reference](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/download_ADE20K.sh)
