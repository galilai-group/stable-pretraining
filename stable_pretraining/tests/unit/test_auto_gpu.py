"""Augmentations split between the workers and the GPU give the same images."""

from types import SimpleNamespace

import lightning as pl
import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import stable_pretraining as spt
from stable_pretraining.data import transforms as T
from stable_pretraining.data.auto_gpu import (
    TOLERANCE,
    ApplyDrawn,
    _split_transform,
    pack,
    split_dataset,
    unpack,
)

pytestmark = pytest.mark.unit
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def picture(seed, size=(90, 70)):
    """A smooth colorful image, as noise would exaggerate rounding."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8))
    return small.resize(size, Image.BICUBIC)


class Pictures(torch.utils.data.Dataset):
    """Sixteen labeled pictures."""

    def __len__(self):
        return 16

    def __getitem__(self, i):
        return picture(i), i % 4


def last():
    return T.ToImage(mean=MEAN, std=STD)


def strong(size=64, blur=0.5, solarize=0.3):
    return T.Compose(
        T.RGB(),
        T.RandomResizedCrop(size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.RandomGrayscale(p=0.2),
        T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=blur),
        T.RandomSolarize(threshold=128, p=solarize),
        last(),
    )


def two_views():
    return T.MultiViewTransform([strong(), strong()])


def crops():
    return T.MultiViewTransform(
        {"global_0": strong(64), "global_1": strong(64, 0.1), "local_0": strong(32)}
    )


def only(*ops):
    return T.Compose(T.CenterCrop(64), *ops, last())


PIPELINES = {
    "two_views": two_views,
    "crops": crops,
    "one_chain": strong,
    "eval": lambda: only(),
    "prefix": lambda: T.Compose(T.RGB(), two_views()),
    "jitter": lambda: only(T.ColorJitter(0.8, 0.8, 0.8, 0.2)),
    "blur": lambda: only(T.GaussianBlur(23, (0.1, 2.0))),
    "blur_not_square": lambda: only(T.GaussianBlur((9, 23), (1.0, 2.0))),
    "pil_blur": lambda: only(T.PILGaussianBlur()),
    "gray": lambda: only(T.RandomGrayscale(1.0)),
    "solarize": lambda: only(T.RandomSolarize(128, 1.0)),
    "flip": lambda: only(T.RandomHorizontalFlip(1.0)),
    "twice": lambda: only(
        T.RandomHorizontalFlip(0.5), T.RandomHorizontalFlip(0.5), T.RandomGrayscale(0.5)
    ),
}


def dataset(transform, **kwargs):
    return spt.data.FromTorchDataset(
        Pictures(), names=["image", "label"], transform=transform, **kwargs
    )


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, (*path, k))
    elif isinstance(x, list):
        for k, v in enumerate(x):
            yield from leaves(v, (*path, k))
    else:
        yield path, x


@pytest.mark.parametrize("name", PIPELINES)
def test_same_images_and_same_random_choices(name):
    transform = PIPELINES[name]()
    ds = dataset(transform)
    collate = torch.utils.data.default_collate
    torch.manual_seed(0)
    expected = collate([ds[i] for i in range(16)])
    split, paths = _split_transform(transform)
    ds.transform = split
    torch.manual_seed(0)
    batch = collate([ds[i] for i in range(16)])
    views = [(path, chain.view()) for path, chain in paths.items()]
    got = dict(leaves(ApplyDrawn(views, compile=False)(batch)))
    expected = dict(leaves(expected))
    assert got.keys() == expected.keys()
    for path, value in expected.items():
        if path[-1] == "image":
            assert got[path].dtype == value.dtype == torch.float32
            scale = torch.tensor(STD)[:, None, None]
            error = ((got[path] - value) * scale).abs().mean((1, 2, 3))
            assert error.max() < TOLERANCE, (name, path, error)
        else:
            torch.testing.assert_close(got[path], value)


def fake_trainer(device="cuda", precision="bf16-mixed", module=None):
    module = module or spt.Module(forward=lambda self, batch, stage: batch, optim=None)
    strategy = SimpleNamespace(root_device=torch.device(device))
    return SimpleNamespace(
        lightning_module=module,
        strategy=strategy,
        precision=precision,
        world_size=1,
        global_step=0,
        current_epoch=0,
    )


def run(loader, trainer=None, datamodule=None):
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        out = split_dataset(
            loader, trainer or fake_trainer(), datamodule or pl.LightningDataModule()
        )
    finally:
        logger.remove(sink)
    return out, "".join(messages)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("subset", [False, True])
def test_split_leaves_the_users_objects_alone(workers, subset):
    transform = two_views()
    ds = dataset(transform)
    given = spt.data.Subset(ds, [3, 1, 2, 0]) if subset else ds
    loader = torch.utils.data.DataLoader(given, batch_size=4, num_workers=workers)
    torch.manual_seed(5)
    out, text = run(loader)
    assert torch.initial_seed() == 5
    assert "on the GPU" in text and "jitter" in text
    assert loader.dataset is given and ds.transform is transform
    assert ds.gpu_transform is None
    batch = unpack(next(iter(out)))
    assert batch["views"][0]["image"].dtype == torch.uint8
    split = out.dataset.dataset if subset else out.dataset
    assert split.gpu_transform(batch)["views"][1]["image"].dtype == torch.float32


class OwnFlip(T.RandomHorizontalFlip):
    """A subclass, which could do anything."""


class Brighter(T.Transform):
    """A custom transform."""

    def __call__(self, x):
        x["image"] = x["image"] + 1
        return x


class HookedModule(spt.Module):
    """A model that handles the batches itself."""

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return batch


class HookedData(pl.LightningDataModule):
    """Data that handles the batches itself."""

    def on_before_batch_transfer(self, batch, dataloader_idx):
        return batch


@pytest.mark.parametrize(
    "reason, make",
    [
        ("last transform is Brighter", lambda: dict(transform=only(Brighter()).args)),
        ("only automatic when", lambda: dict(trainer=fake_trainer("cpu"))),
        ("precision 64", lambda: dict(trainer=fake_trainer(precision="64-true"))),
        (
            "model overrides",
            lambda: dict(trainer=fake_trainer(module=HookedModule(forward=print))),
        ),
        ("DataModule overrides", lambda: dict(datamodule=HookedData())),
        ("own batching", lambda: dict(collate_fn=lambda x: x)),
        ("you chose a gpu_transform", lambda: dict(gpu_transform=torch.nn.Identity())),
        ("not float32", lambda: dict(transform=T.ToImage(dtype=torch.float16))),
    ],
)
def test_everything_else_stays_in_the_workers(reason, make):
    options = make()
    transform = options.pop("transform", None) or two_views()
    if isinstance(transform, tuple):
        transform = T.Compose(*transform, Brighter())
    if reason == "not float32":
        reason = "does not make float32"
    ds = dataset(transform, gpu_transform=options.pop("gpu_transform", None))
    loader = torch.utils.data.DataLoader(
        ds, batch_size=4, collate_fn=options.pop("collate_fn", None)
    )
    out, text = run(loader, **options)
    assert out is loader
    assert reason in text


def test_different_images_are_detected(monkeypatch):
    """If the GPU version was wrong, the check on real samples must reject it."""
    from stable_pretraining.data import auto_gpu

    apply = auto_gpu._apply_steps
    monkeypatch.setattr(
        auto_gpu, "_apply_steps", lambda *args: apply(*args).flip(-2) * 0.8
    )
    loader = torch.utils.data.DataLoader(dataset(two_views()), batch_size=4)
    out, text = run(loader)
    assert out is loader
    assert "images would differ" in text


def test_a_subclass_or_custom_transform_stays_with_what_precedes_it():
    transform = only(T.ColorJitter(0.4, 0.4, 0.2, 0.1), OwnFlip(), T.RandomGrayscale())
    _, paths = _split_transform(transform)
    (chain,) = paths.values()
    assert [type(op) for op in chain.moved] == [T.RandomGrayscale]
    assert type(chain.kept[-1]) is OwnFlip


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_training_run_gets_the_same_images(tmp_path, monkeypatch):
    monkeypatch.setattr(spt.get_config(), "_cache_dir", str(tmp_path))
    seen = {}

    def forward(self, batch, stage):
        views = [v["image"] for v in batch["views"]]
        seen.setdefault(run_name, []).append(torch.stack(views).float().cpu())
        return {"loss": self.net(views[0].mean((2, 3))).square().mean()}

    for run_name, fast in (("gpu", True), ("cpu", False)):
        monkeypatch.setattr(spt.get_config(), "_auto_speedup", fast)
        module = spt.Module(
            forward=forward,
            net=torch.nn.Linear(3, 3),
            optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
        )
        loader = torch.utils.data.DataLoader(
            dataset(two_views()), batch_size=6, num_workers=2, pin_memory=True
        )
        trainer = pl.Trainer(
            max_epochs=2,
            limit_val_batches=0,
            logger=False,
            enable_checkpointing=False,
            accelerator="gpu",
            devices=1,
        )
        data = spt.data.DataModule(train=loader)
        spt.Manager(trainer=trainer, module=module, data=data, seed=0)()
    assert len(seen["gpu"]) == len(seen["cpu"]) == 6
    for a, b in zip(seen["gpu"], seen["cpu"]):
        assert (a - b).abs().mean() < TOLERANCE / 0.22


def test_packed_batches_are_what_default_collate_returns():
    def sample(i):
        view = {"image": torch.full((3, 4, 4), i, dtype=torch.uint8), "flip": i > 1}
        return {
            "views": [dict(view, sigma=torch.rand(2)) for _ in range(3)],
            "label": i,
            "weight": i / 2,
            "name": f"image {i}",
            "array": np.arange(3) + i,
            "pair": (i, i + 1),
        }

    samples = [sample(i) for i in range(4)]
    packed = pack(samples)
    assert len(packed["_packed"]) < 10
    got = unpack(packed)
    expected = torch.utils.data.default_collate(samples)
    assert got.keys() == expected.keys()
    for (path, a), (expected_path, b) in zip(leaves(got), leaves(expected)):
        assert path == expected_path and type(a) is type(b)
        if torch.is_tensor(a):
            assert a.dtype == b.dtype
            torch.testing.assert_close(a, b)
        else:
            assert a == b
    assert unpack(expected) is expected


def test_samples_with_different_keys_are_refused():
    with pytest.raises(ValueError, match="different structures"):
        pack([{"a": 1}, {"a": 1, "b": 2}])


def test_a_replaced_transform_is_not_normalized_twice():
    transform = two_views()
    loader = torch.utils.data.DataLoader(dataset(transform), batch_size=4)
    out, _ = run(loader)
    out.dataset.transform = transform
    with pytest.raises(RuntimeError, match="replaced the transform"):
        out.dataset.gpu_transform(next(iter(out)))
