"""Run the pixel work of CPU augmentations on the GPU, with the same random choices.

The transforms of :mod:`stable_pretraining.data.transforms` write what they drew (crop
box, jitter factors, blur sigma, ...) into the sample. The data workers can therefore
keep decoding, cropping and *drawing* everything as before, but leave the images in
uint8, and the GPU then *applies* what was drawn to the whole batch.

This is on by default when it is known to give the same images: :func:`split_dataset`
compares both versions on real samples first, and otherwise changes nothing.
"""

import copy
import math

import lightning as pl
import torch
import torch.nn as nn
from loguru import logger as logging
from torch.utils.data import DataLoader, default_collate
from torchvision.transforms import v2

from ..utils.safe_compile import compile_or_fall_back
from . import transforms as T
from .datasets import FromTorchDataset, HFMapDataset, Subset

# Mean difference allowed between both versions of an image with values in [0, 1].
# PIL rounds to uint8 after every transform, the GPU does not.
TOLERANCE = 0.02
HOOKS = ("on_before_batch_transfer", "transfer_batch_to_device")


def _same_image(image, *args):
    return image


def _draw_only(op):
    """Copy of ``op`` that draws and records its random choices, and does no more."""
    op = copy.copy(op)
    name = "transform" if isinstance(op, (T.ColorJitter, T.GaussianBlur)) else "_pixels"
    setattr(op, name, _same_image)
    return op


class _KeepUint8:
    """What is left of ``ToImage`` in the workers: a uint8 tensor."""

    def __init__(self, op):
        self.key = op.source
        self.rgb = v2.RGB() if op.rgb else _same_image

    def __call__(self, x):
        image = self.rgb(T.to_image(x[self.key])).as_subclass(torch.Tensor)
        if image.dtype != torch.uint8:
            raise TypeError(f"images are {image.dtype}, not uint8")
        x[self.key] = image
        return x


def _leaves(x, path=()):
    """Yield ``(path, value)`` for everything inside nested dicts and lists."""
    if type(x) in (dict, list):
        for key, value in x.items() if type(x) is dict else enumerate(x):
            yield from _leaves(value, (*path, key))
    else:
        yield path, x


def pack(samples):
    """Collate samples into a few large tensors, which :func:`unpack` cuts again.

    Several views with their recorded values make up to a hundred tensors per batch.
    Sending each of them from a worker, pinning it and copying it to the GPU takes
    longer than small models take to train on the batch.
    """
    columns = [[value for _, value in _leaves(sample)] for sample in samples]
    paths = [path for path, _ in _leaves(samples[0])]
    if any(len(column) != len(paths) for column in columns):
        raise ValueError("the samples of a batch have different structures")
    groups = {}
    for i, value in enumerate(columns[0]):
        if type(value) is torch.Tensor:
            kind = (value.dtype, tuple(value.shape))
        elif type(value) in (bool, int, float):
            kind = type(value)
        else:
            kind = i  # e.g. strings: on their own
        groups.setdefault(kind, []).append(i)
    packed = []
    for kind, members in groups.items():
        values = [column[i] for i in members for column in columns]
        packed.append(([paths[i] for i in members], default_collate(values)))
    return {"_packed": packed, "_empty": _containers(samples[0])}


def _containers(x):
    """Copy the dicts and lists of ``x``, without their values."""
    if type(x) is dict:
        return {k: _containers(v) for k, v in x.items()}
    if type(x) is list:
        return [_containers(v) for v in x]
    return None


def unpack(batch):
    """Undo :func:`pack`: the result is what ``default_collate`` returns."""
    if "_packed" not in batch:
        return batch
    out = _containers(batch["_empty"])
    for paths, values in batch["_packed"]:
        if torch.is_tensor(values):
            parts = values.chunk(len(paths))
        else:
            parts = [values]
        for path, part in zip(paths, parts):
            inside = out
            for key in path[:-1]:
                inside = inside[key]
            inside[path[-1]] = part
    return out


def _step(op):
    """``(name, constant)`` telling :func:`_apply_steps` how to do ``op``."""
    kind = type(op)
    if kind is T.ColorJitter:
        return "jitter", op.hue is not None and any(op.hue)
    if kind is T.GaussianBlur:
        return "blur", tuple(op.kernel_size)[::-1]  # to (rows, columns)
    if kind is T.PILGaussianBlur:
        return "blur", (2 * math.ceil(4 * max(op.sigma)) + 1,) * 2
    if kind is T.RandomSolarize:
        return "solarize", op.threshold
    return {T.RandomGrayscale: "gray", T.RandomHorizontalFlip: "flip"}[kind], None


_MOVABLE = (
    T.ColorJitter,
    T.GaussianBlur,
    T.PILGaussianBlur,
    T.RandomSolarize,
    T.RandomGrayscale,
    T.RandomHorizontalFlip,
)


def _apply_steps(x, drawn, steps, mean, std):
    """Apply to uint8 images what was drawn for each of them, then normalize."""
    from .gpu_transforms import _batched_gaussian_blur, _color_jitter, rgb_to_grayscale

    x = x.float() / 255
    for (name, constant), values in zip(steps, drawn):
        if name == "jitter":
            done = values[:, 4:].sum(1) > 0
            hue = values[:, 3:4] * (2 * math.pi)  # from turns to radians
            factors = torch.cat([values[:, :3], hue], 1).T
            out = _color_jitter(x, factors, values[:, 4:].long(), constant)
        elif name == "blur":
            done = values[:, 0] > 0
            out = _batched_gaussian_blur(x, values[:, 0].clamp(min=1e-2), constant)
        elif name == "solarize":
            done = values
            out = torch.where((x * 255).round() >= constant, 1 - x, x)
        elif name == "gray":
            done = values
            out = rgb_to_grayscale(x).expand_as(x) if x.shape[1] == 3 else x
        else:
            done, out = values, x.flip(-1)
        x = torch.where(done[:, None, None, None], out, x)
    return (x - mean) / std


class ApplyDrawn(nn.Module):
    """Batch transform that applies what the data workers drew.

    Views with the same steps and size are processed together.

    Args:
        views: For each view, where it is in the batch (a tuple of keys) and its
            ``(key, steps, names, mean, std)``, ``names`` being where each step
            recorded its values.
        compile: Whether to use ``torch.compile``, going back to plain PyTorch if it
            fails.
    """

    def __init__(self, views, compile: bool = True):
        super().__init__()
        self.views = views
        self.register_buffer("_device", torch.zeros(()), persistent=False)
        self._apply_steps = _apply_steps
        if compile:
            self._apply_steps = compile_or_fall_back(_apply_steps, "the augmentations")
        self._constants = {}

    def _constant(self, values, device):
        if (values, device) not in self._constants:
            tensor = torch.tensor(values, dtype=torch.float32, device=device)
            self._constants[values, device] = tensor[:, None, None]
        return self._constants[values, device]

    @torch.no_grad()
    def forward(self, batch):
        batch = unpack(batch)
        groups = {}
        for path, (key, steps, names, mean, std) in self.views:
            view = batch
            for part in path:
                view = view[part]
            if view[key].dtype != torch.uint8:
                raise RuntimeError(
                    f"expected uint8 images from the data workers, got {view[key].dtype}"
                    ". If you replaced the transform of the dataset during training, "
                    "call spt.set(auto_speedup=False) first."
                )
            recipe = (steps, mean, std, view[key].shape[1:])
            groups.setdefault(recipe, []).append((view, key, names))
        for (steps, mean, std, _), views in groups.items():
            images = torch.cat([view[key] for view, key, _ in views])
            drawn = [
                torch.cat([view[names[i]] for view, _, names in views])
                for i in range(len(steps))
            ]
            mean, std = (self._constant(v, images.device) for v in (mean, std))
            with torch.autocast(images.device.type, enabled=False):
                out = self._apply_steps(images, drawn, steps, mean, std)
            sizes = [len(view[key]) for view, key, _ in views]
            for (view, key, _), image in zip(views, out.split(sizes)):
                view[key] = image
        return batch


def _split_chain(transform):
    """Split a chain into its part for the workers and the operations to move."""
    ops, todo = [], [transform]
    while todo:
        op = todo.pop(0)
        if type(op) is T.Compose:
            todo = list(op.args) + todo
        else:
            ops.append(op)
    last = ops[-1]
    if type(last) is not T.ToImage:
        raise ValueError(f"the last transform is {type(last).__name__}, not ToImage")
    key = last.source
    if last.target != key or not isinstance(key, str) or "." in key:
        raise ValueError("ToImage reads and writes different keys")
    if last.dtype != torch.float32 or not last.scale:
        raise ValueError("ToImage does not make float32 images in [0, 1]")
    start = len(ops) - 1
    while start and type(ops[start - 1]) in _MOVABLE:
        op = ops[start - 1]
        if (op.source, op.target) != (key, key):
            break
        start -= 1
    normalize = last.mean is not None and last.std is not None
    mean = tuple(map(float, last.mean)) if normalize else (0.0,)
    std = tuple(map(float, last.std)) if normalize else (1.0,)
    return ops[:start], ops[start:-1], _KeepUint8(last), key, mean, std


class _WorkerChain:
    """The part of one chain that stays in the data workers."""

    def __init__(self, transform):
        self.kept, moved, self.keep_uint8, key, mean, std = _split_chain(transform)
        self.moved = [_draw_only(op) for op in moved]
        self.recipe = (key, tuple(_step(op) for op in moved), mean, std)
        self.names = None  # where each moved operation records what it drew

    def __call__(self, x):
        for op in self.kept:
            x = op(x)
        names = []
        for op in self.moved:
            before = set(x) if self.names is None else ()
            x = op(x)
            if self.names is None:
                names += set(x) - before
        if self.names is None:
            self.names = tuple(names)
        return self.keep_uint8(x)

    def view(self):
        """What :class:`ApplyDrawn` needs to know, once a sample was loaded."""
        key, steps, mean, std = self.recipe
        return key, steps, self.names, mean, std


def _split_transform(transform):
    """Return the transform for the workers and ``{path: _WorkerChain}``."""
    ops = list(transform.args) if type(transform) is T.Compose else [transform]
    multi = ops[-1]
    if type(multi) is not T.MultiViewTransform:
        chain = _WorkerChain(transform)
        return chain, {(): chain}
    named = multi.is_keys_specified
    items = multi.transforms.items() if named else enumerate(multi.transforms)
    chains = {key: _WorkerChain(chain) for key, chain in items}
    split = T.MultiViewTransform(chains if named else list(chains.values()))
    paths = {(k,) if named else ("views", k): chain for k, chain in chains.items()}
    return T.Compose(*ops[:-1], split), paths


class _Compare(torch.utils.data.Dataset):
    """Compare both versions on a few samples, in the process that loads the data."""

    def __init__(self, dataset, split, paths, indices):
        self.dataset, self.split, self.paths = dataset, split, paths
        self.indices = indices

    def __len__(self):
        return 1

    def __getitem__(self, _):
        try:
            return self._compare()
        except Exception as error:
            reason = (str(error).strip() or type(error).__name__).splitlines()[0]
            return {"error": reason}

    def _compare(self):
        raw = copy.copy(self.dataset)
        raw.transform = None
        worst = 0.0
        for index in self.indices:
            torch.manual_seed(index)
            expected = default_collate([self.dataset.transform(raw[index])])
            torch.manual_seed(index)
            got = pack([self.split(raw[index])])
            views = [(path, chain.view()) for path, chain in self.paths.items()]
            got = ApplyDrawn(views, compile=False)(got)
            for path, (key, _, _, _, std) in views:
                a, b = expected, got
                for part in path:
                    a, b = a[part], b[part]
                if set(a) != set(b) or a[key].shape != b[key].shape:
                    raise ValueError("the samples have a different structure")
                scale = torch.tensor(std)[:, None, None]
                worst = max(worst, ((a[key] - b[key]) * scale).abs().mean().item())
        if not worst <= TOLERANCE:
            raise ValueError(f"the images would differ by {worst:.3f} on average")
        return {"views": views, "difference": worst}


def _why_not(loader, trainer, datamodule):
    """Reason to leave the augmentations of ``loader`` in the workers, or ``None``."""
    from .._config import get_config
    from ..module import Module

    if not get_config().auto_speedup:
        return "auto_speedup=False"
    module = getattr(trainer, "lightning_module", None)
    if module is None or trainer.strategy.root_device.type != "cuda":
        return "only automatic when training on CUDA"
    if str(trainer.precision) not in ("32-true", "bf16-mixed", "16-mixed"):
        return f"not automatic with precision {trainer.precision}"
    if not isinstance(module, Module):
        return "the model is not a stable_pretraining Module"
    hooks = (*HOOKS, "on_after_batch_transfer")
    if any(getattr(type(module), h) is not getattr(Module, h) for h in hooks):
        return "the model overrides a batch transfer hook"
    if any(
        getattr(type(datamodule), h) is not getattr(pl.LightningDataModule, h)
        for h in hooks
    ):
        return "the DataModule overrides a batch transfer hook"
    if getattr(datamodule, "gpu_transform", None) is not None:
        return "you chose a gpu_transform"
    if loader.collate_fn is not default_collate or loader.batch_sampler is None:
        return "not automatic with your own batching"
    return None


def split_dataset(loader: DataLoader, trainer, datamodule) -> DataLoader:
    """Move the slow augmentations of ``loader`` to the GPU, if that changes nothing.

    Jitter, blur, grayscale, solarize, flips and normalization at the end of the
    transform move; anything before them, e.g. decoding and cropping, stays.

    Args:
        loader: The loader of a stable-pretraining dataset.
        trainer: The trainer that will use it.
        datamodule: The datamodule that made it.

    Returns:
        A copy of ``loader`` with a split dataset, or ``loader`` itself if there is a
        reason to keep everything in the workers, which is then logged.
    """
    reason = _why_not(loader, trainer, datamodule)
    wrappers, dataset = [], loader.dataset
    while type(dataset) in (Subset, torch.utils.data.Subset):
        wrappers.append(dataset)
        dataset = dataset.dataset
    if reason is None:
        if type(dataset) not in (HFMapDataset, FromTorchDataset):
            reason = f"not automatic with {type(dataset).__name__}"
        elif dataset.gpu_transform is not None:
            reason = "you chose a gpu_transform"
        elif dataset.transform is None:
            reason = "the dataset has no transform"
    if reason is None:
        rng = torch.get_rng_state()
        try:
            split, paths = _split_transform(dataset.transform)
            count = len(dataset)
            indices = sorted({0, count // 3, 2 * count // 3, count - 1})
            # Where the data is loaded: opening files here may not be fork-safe.
            check = DataLoader(
                _Compare(dataset, split, paths, indices),
                batch_size=None,
                collate_fn=_same_image,
                num_workers=min(1, loader.num_workers),
                multiprocessing_context=loader.multiprocessing_context,
                timeout=120 if loader.num_workers else 0,
            )
            (result,) = check
            reason = result.get("error")
        except Exception as error:
            reason = (str(error).strip() or type(error).__name__).splitlines()[0]
        finally:
            torch.set_rng_state(rng)
    if reason is not None:
        logging.info(f"  augmentations: all in the data workers ({reason})")
        return loader
    dataset = copy.copy(dataset)
    dataset.transform = split
    dataset.gpu_transform = ApplyDrawn(result["views"])
    for wrapper in reversed(wrappers):
        wrapper = copy.copy(wrapper)
        wrapper.dataset = dataset
        dataset = wrapper
    loader = copy.copy(loader)
    object.__setattr__(loader, "_iterator", None)
    object.__setattr__(loader, "dataset", dataset)
    loader.collate_fn = pack
    steps = {name: None for _, view in result["views"] for name, _ in view[1]}
    logging.info(
        f"  augmentations: {', '.join([*steps, 'normalize'])} on the GPU, the rest in "
        f"the data workers (same images: they differ by {result['difference']:.4f} on "
        "average, in [0, 1])"
    )
    return loader
