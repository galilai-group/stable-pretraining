"""PCL on CIFAR-10
===============

Train a ResNet-18 on 128 images for two epochs to check the transition
from instance learning to prototype supervision at two clustering resolutions.
"""  # noqa: D205, D415 - Sphinx-Gallery requires an underlined title.

import os

import lightning as pl
import stable_pretraining as spt
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class IndexedCIFAR10(Dataset):
    """Provide paired views and stable indices for a small CIFAR-10 subset.

    Args:
        root: Directory where torchvision stores CIFAR-10.
        subset_size: Number of training images to sample with a fixed seed.
    """

    def __init__(self, root: str = "./data", subset_size: int = 128) -> None:
        self.dataset = datasets.CIFAR10(
            root=root,
            train=True,
            download=True,
        )

        if not 0 < subset_size <= len(self.dataset):
            raise ValueError("Invalid subset size")

        generator = torch.Generator().manual_seed(42)
        self.indices = torch.randperm(len(self.dataset), generator=generator)[
            :subset_size
        ].tolist()

        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

        self.augment = transforms.Compose(
            [
                transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply(
                    [transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )

        self.cluster_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                normalize,
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, _ = self.dataset[self.indices[index]]

        return {
            "image": self.cluster_transform(image),
            "view1": self.augment(image),
            "view2": self.augment(image),
            "indices": torch.tensor(index, dtype=torch.long),
        }


def main() -> None:
    """Run one epoch of instance training and one with prototype supervision."""
    pl.seed_everything(42)

    dataset = IndexedCIFAR10(subset_size=128)

    train_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0,
    )

    cluster_loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )

    model = spt.PCL(
        encoder_name="resnet18",
        low_resolution=True,
        projector_dims=(512, 128),
        queue_length=256,
        temperature=0.2,
    )

    model.optim = {"optimizer": {"type": "SGD", "lr": 0.01}}

    trainer = pl.Trainer(
        max_epochs=2,
        accelerator=os.environ.get("PCL_ACCELERATOR", "cpu"),
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[
            spt.TeacherStudentCallback(verbose=False),
            spt.methods.PCLClusteringCallback(
                dataloader=cluster_loader,
                num_clusters=(32, 64),
                warmup_epochs=1,
                seed=42,
            ),
        ],
    )

    trainer.fit(model, train_dataloaders=train_loader)

    print("PCL CIFAR-10 smoke test completed.")
    print("Optimizer steps:", trainer.global_step)
    print("Clustering levels:", 1 + len(model.additional_clusterings))


if __name__ == "__main__":
    main()
