# Prototypical Contrastive Learning on CIFAR-10

Run these commands from the repository root in Bash after installing
`stable-pretraining`. Download CIFAR-10 once before training or evaluation.

```bash
python -c 'from torchvision.datasets import CIFAR10; CIFAR10("./data", download=True)'
```

Each loop trains PCL and a matched instance-only ablation, then evaluates each
final checkpoint with a frozen momentum backbone and weighted k-NN (k=20) on
the CIFAR-10 test set. The neighbor bank uses the full training split and the
voting temperature is 0.07. Both recipes train on all 50,000 images and step
the cosine annealing schedule after each optimizer update.

We ran each configuration once at commit `0cf3899` with seed 42 on one
NVIDIA L40S GPU. The results below are weighted k-NN top-1 accuracies
on all 10,000 test images.

## ResNet-50, 200 epochs

PCL reached 79.06% versus 77.93% for the instance-only ablation, a gain of
1.13 percentage points.

```bash
for objective in pcl instance-only; do
    extra=()
    if [[ "$objective" == pcl ]]; then
        extra+=(--num-clusters 256 512 --warmup-epochs 20 --num-proto-negatives 2)
    else
        extra+=(--instance-only)
    fi
    run_dir="checkpoints/cifar10/resnet50-$objective"

    python benchmarks/cifar10/pcl_train.py \
        --data-root ./data --accelerator gpu --backbone resnet50 \
        --subset-size 50000 --epochs 200 --batch-size 128 --cluster-batch-size 32 \
        --learning-rate 0.03 --momentum 0.9 --weight-decay 0.0001 \
        --queue-length 4096 --seed 42 --num-workers 4 --cluster-num-workers 4 \
        --checkpoint-dir "$run_dir" --checkpoint-every 10 "${extra[@]}" &&
    python benchmarks/cifar10/pcl_knn.py \
        --data-root ./data --backbone resnet50 --queue-length 4096 \
        --checkpoint "$run_dir/last.ckpt" --batch-size 128 --num-workers 4 --k 20
done
```

## ResNet-18, 50 epochs

PCL reached 44.64% versus 43.44% for the instance-only ablation, a gain of
1.20 percentage points.

```bash
for objective in pcl instance-only; do
    extra=()
    if [[ "$objective" == pcl ]]; then
        extra+=(--num-clusters 256 512 --warmup-epochs 5 --num-proto-negatives 2)
    else
        extra+=(--instance-only)
    fi
    run_dir="checkpoints/cifar10/resnet18-$objective"

    python benchmarks/cifar10/pcl_train.py \
        --data-root ./data --accelerator gpu --backbone resnet18 \
        --subset-size 50000 --epochs 50 --batch-size 128 --cluster-batch-size 32 \
        --learning-rate 0.01 --momentum 0 --weight-decay 0 \
        --queue-length 4096 --seed 42 --num-workers 4 --cluster-num-workers 0 \
        --checkpoint-dir "$run_dir" --checkpoint-every 5 "${extra[@]}" &&
    python benchmarks/cifar10/pcl_knn.py \
        --data-root ./data --backbone resnet18 --queue-length 4096 \
        --checkpoint "$run_dir/last.ckpt" --batch-size 256 --num-workers 4 --k 20
done
```
