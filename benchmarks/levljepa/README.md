# Paired LeVLJEPA and CLIP benchmarks

Run from the repository root with the package and example dependencies installed.
Each pretraining or probe command uses one CUDA GPU. The archived 10,000-step
run used torch 2.14.0+cu126, Lightning 2.6.6 and timm 1.0.30. Supply a GPT-2
tokenizer or let the example load the standard GPT-2 tokenizer.

## Prepare CC12M

Use the tar shards of Hugging Face dataset `pixparse/cc12m-wds` at revision
`796118f2eabdb9984f23f7f15d1e74d388612fc6`. Install Pillow 12.3.0 for
the original JPEG conversion. The compressed JSON index contains the exact
ordered per-shard key selections (compressed membership bitmaps), source checksums and ordered image/caption checksums.
The 1M split extends the 128k training set; both use the same 1,000-item
development gallery. Only identifiers and checksums are distributed.
List the required shard names with:

```sh
gzip -dc benchmarks/levljepa/selection.json.gz | python -c 'import json,sys; print(*json.load(sys.stdin)["shards"], sep="\n")'
python benchmarks/levljepa/prepare.py --size 128k --shards /data/cc12m-shards --output /data/cc128
python benchmarks/levljepa/prepare.py --size 1m --shards /data/cc12m-shards --output /data/cc1m
```

## Train and evaluate

Use a fresh output directory for each method, seed and recipe. For example:

```sh
for method in levljepa clip; do
  for seed in 42 44; do
    python benchmarks/levljepa/train.py --recipe 128k --method "$method" --seed "$seed" --data /data/cc128 --output "runs/128k-$seed-$method"
  done
  for steps in 5000 10000; do
    python benchmarks/levljepa/train.py --recipe "1m-$steps" --method "$method" --seed 42 --data /data/cc1m --output "runs/1m-$steps-$method"
  done
done
```

Each run starts from random initialization and checks the shared encoder/head
initializer. The 128k recipe uses batch 32, 50,000 updates, 1,000 warmup
steps from 2e-6, peak LR 1e-4 (LeVLJEPA) or 5e-5 (CLIP). The 1M recipes
use batch 256, 500 warmup steps from 1% of peak, and peak LR 2e-4 or 5e-5.
All use AdamW, weight decay 0.01, gradient clipping 1, and cosine decay to
10% of peak at the specified horizon. The separate 5,000-step run ends its
own schedule; it is not a midpoint checkpoint of the longer run.

Evaluate the four 128k checkpoints and both 1M/5,000 checkpoints on
ADEChallengeData2016 (20,210 training and 2,000 validation images):

```sh
for method in levljepa clip; do
  for prefix in 128k-42 128k-44 1m-5000; do
    run="runs/$prefix-$method"
    python examples/levljepa_ade20k.py --data /data/ADEChallengeData2016 \
      --output "$run/ade" --checkpoint "$run/final.ckpt" --format native \
      --timm-model vit_base_patch16_224 --image-size 224 --epochs 20 --workers 2 \
      --max-cache-gib 10 --batch-size 32 --lr 0.001 --weight-decay 0.0001 --seed 42
  done
done
```

For classification, place the torchvision OxfordIIITPet and FGVCAircraft
datasets under a common root. Use the 128k seed-42 final checkpoints. The probe fits a bias-free linear
classifier on frozen CLS features using each official trainval split, then
reports top-1 accuracy on the test split. Both methods use seed 42, batch
4,096, AdamW with constant LR 0.1 and weight decay 1e-4 for 50 epochs:

```sh
python benchmarks/levljepa/linear_probe.py --data /data/classification --output runs/cls --levljepa runs/128k-42-levljepa/final.ckpt --clip runs/128k-42-clip/final.ckpt
```

The 1M/10,000 pretraining command also computes retrieval on the fixed
1,000-pair development gallery. Random R@1 is 0.1% in either direction.

| Recorded endpoint (percent) | LeVLJEPA | CLIP | Output |
|---|---:|---:|---|
| ADE20K mIoU, 128k seed 42 | 3.25 | 2.44 | ade/results.json, miou × 100 |
| ADE20K mIoU, 128k seed 44 | 3.38 | 2.84 | same |
| ADE20K mIoU, 1M / 5,000 | 3.74 | 4.74 | same |
| Pets top-1, 128k seed 42 | 18.21 | 23.93 | cls/RESULTS.json, top1_percent |
| Aircraft top-1, 128k seed 42 | 7.80 | 10.20 | same |
| 1M / 10,000 development R@1, image→text / text→image | 7.3 / 7.9 | 16.5 / 17.2 | results.json, after.image_to_text_r1 / after.text_to_image_r1 × 100 |

These are historical measurements. The portable launcher uses the repository
training example; the historical 128k driver also ran intermittent diagnostics
and checkpoint backups. Numerical identity across driver versions, hardware
and library versions has not been established. The paper's ADE scores are
external reference values.
