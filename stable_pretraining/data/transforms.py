import math
from itertools import islice
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import torch
import torchvision
from PIL import ImageFilter
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.functional import InterpolationMode
from torchvision.transforms.v2 import functional as F
from torchvision.transforms.v2._utils import query_chw
from PIL import Image

from stable_pretraining.data.masking import multi_block_mask


class Transform(v2.Transform):
    """Base transform class extending torchvision v2.Transform with nested data handling."""

    def single_nested_get(self, v, name):
        if name == "":
            return v
        i = name.split(".")
        if i[0].isnumeric():
            i[0] = int(i[0])
        return self.single_nested_get(v[i[0]], ".".join(i[1:]))

    def nested_get(self, v, name):
        if type(name) in [list, tuple]:
            return [self.single_nested_get(v, n) for n in name]
        return self.single_nested_get(v, name)

    def single_nested_set(self, original, value, name):
        if "." not in name:
            if name.isnumeric():
                name = int(name)
            original[name] = value
        else:
            i = name.split(".")
            if i[0].isnumeric():
                i[0] = int(i[0])
            self.single_nested_set(original[i[0]], value, ".".join(i[1:]))

    def nested_set(self, original, value, name):
        if type(name) in [list, tuple]:
            assert type(value) in [list, tuple]
            assert len(value) == len(name)
            return [self.single_nested_set(original, v, n) for v, n in zip(value, name)]
        return self.single_nested_set(original, value, name)

    def get_name(self, x):
        base = self.name
        assert "_" not in base
        if base not in x:
            return base
        ctr = 0
        while f"{base}_{ctr}" in x:
            ctr += 1
        return f"{base}_{ctr}"

    @property
    def name(self):
        return self.__class__.__name__


@torch.jit.unused
def to_image(
    input: Union[torch.Tensor, PIL.Image.Image, np.ndarray],
) -> tv_tensors.Image:
    """See :class:`~torchvision.transforms.v2.ToImage` for details."""
    if isinstance(input, np.ndarray):
        output = torch.from_numpy(np.atleast_3d(input)).movedim(-1, -3).contiguous()
    elif isinstance(input, PIL.Image.Image):
        output = torchvision.transforms.functional.pil_to_tensor(input)
    elif isinstance(input, torch.Tensor):
        output = input
    else:
        raise TypeError(
            f"Input can either be a pure Tensor, a numpy array, or a PIL image, but got {type(input)} instead."
        )
    return tv_tensors.Image(output)


class ToImage(Transform):
    """Convert input to image tensor with optional RGB conversion and normalization.

    Args:
        dtype: Target tensor dtype (default ``torch.float32``).
        scale: If ``True``, scale uint8 inputs to ``[0, 1]`` after dtype cast.
        mean: Per-channel mean for optional normalization. Pass with ``std``.
        std:  Per-channel std for optional normalization. Pass with ``mean``.
        rgb:  If ``True``, ensure 3-channel RGB output (grayscale/RGBA inputs
            get converted). Default ``False`` — input is left as-is.
        source: Source key in the sample dict (default ``"image"``).
        target: Target key in the sample dict (default ``"image"``).
    """

    def __init__(
        self,
        dtype=torch.float32,
        scale=True,
        mean=None,
        std=None,
        rgb: bool = False,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__()
        t = [to_image]
        if rgb:
            t.append(v2.RGB())
        t.append(v2.ToDtype(dtype, scale=scale))
        if mean is not None and std is not None:
            t.append(v2.Normalize(mean=mean, std=std))
        self.t = v2.Compose(t)
        self.dtype, self.scale, self.rgb = dtype, scale, rgb
        self.mean, self.std = mean, std
        self.source = source
        self.target = target

    def __call__(self, x):
        self.nested_set(x, self.t(self.nested_get(x, self.source)), self.target)
        return x


class RandomGrayscale(Transform, v2.RandomGrayscale):
    """Randomly convert image to grayscale with given probability."""

    def __init__(self, p=0.1, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def _get_params(self, inp: List[Any]) -> Dict[str, Any]:
        num_input_channels, *_ = query_chw([inp])
        return dict(num_input_channels=num_input_channels)

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = False
            self.nested_set(x, self.nested_get(x, self.source), self.target)
            return x
        self.nested_set(x, self._pixels(self.nested_get(x, self.source)), self.target)
        x[self.get_name(x)] = True
        return x

    @staticmethod
    def _pixels(image):
        channels, *_ = query_chw([image])
        return F.rgb_to_grayscale(image, num_output_channels=channels)


class Lambda(Transform):
    """Applies a lambda callable to target key and store it in source."""

    def __init__(self, lambd, source: str = "image", target: str = "image"):
        super().__init__()
        self.source = source
        self.target = target
        self.lambd = lambd

    def __call__(self, x) -> Any:
        self.nested_set(x, self.lambd(x), self.target)
        return x


class RoutingTransform(Transform):
    """Applies a routing callable to conditionally apply a transform from many candidates."""

    def __init__(self, router: callable, transforms: Union[list, tuple, dict]):
        super().__init__()
        self.router = router
        self.transforms = transforms

    def __call__(self, x) -> Any:
        route = self.router(x)
        return self.transforms[route](x)


class WrapTorchTransform(Transform, v2.Lambda):
    """Applies a lambda callable to target key and store it in source."""

    def __init__(self, transform, source: str = "image", target: str = "image"):
        super().__init__(transform)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        self.nested_set(
            x, super().__call__(self.nested_get(x, self.source)), self.target
        )
        return x


class RandomSolarize(Transform, v2.RandomSolarize):
    """Randomly solarize image by inverting pixel values above threshold.

    ``threshold`` is in the input's pixel range: e.g. ``128`` for PIL or uint8
    images, ``0.5`` for float tensors in [0, 1].
    """

    def __init__(self, threshold, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(threshold, p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = False
            return x
        self.nested_set(x, self._pixels(self.nested_get(x, self.source)), self.target)
        x[self.get_name(x)] = True
        return x

    def _pixels(self, image):
        return F.solarize(image, self.threshold)


class RandomAutocontrast(Transform, v2.RandomAutocontrast):
    """Randomly apply autocontrast to the image."""

    def __init__(self, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = False
            return x
        self.nested_set(x, F.autocontrast(self.nested_get(x, self.source)), self.target)
        x[self.get_name(x)] = True
        return x


class RandomEqualize(Transform, v2.RandomEqualize):
    """Randomly equalize the histogram of the image."""

    def __init__(self, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = False
            return x
        self.nested_set(x, F.equalize(self.nested_get(x, self.source)), self.target)
        x[self.get_name(x)] = True
        return x


class RandomInvert(Transform, v2.RandomInvert):
    """Randomly invert the colors of the image."""

    def __init__(self, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = False
            return x
        self.nested_set(x, F.invert(self.nested_get(x, self.source)), self.target)
        x[self.get_name(x)] = True
        return x


class RandomPosterize(Transform, v2.RandomPosterize):
    """Randomly posterize the image by reducing bits per channel."""

    def __init__(self, bits, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(bits, p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.Tensor([0])
            return x
        self.nested_set(
            x, F.posterize(self.nested_get(x, self.source), self.bits), self.target
        )
        x[self.get_name(x)] = torch.Tensor([self.bits])
        return x


class RandomAdjustSharpness(Transform, v2.RandomAdjustSharpness):
    """Randomly adjust the sharpness of the image."""

    def __init__(
        self, sharpness_factor, p=0.5, source: str = "image", target: str = "image"
    ):
        super().__init__(sharpness_factor, p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.Tensor([0.0])
            return x
        self.nested_set(
            x,
            F.adjust_sharpness(self.nested_get(x, self.source), self.sharpness_factor),
            self.target,
        )
        x[self.get_name(x)] = torch.Tensor([self.sharpness_factor])
        return x


class RandomVerticalFlip(Transform, v2.RandomVerticalFlip):
    """Vertically flip the given image randomly with a given probability."""

    def __init__(self, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p > 0 and torch.rand(1) < self.p:
            candidates = self.nested_get(x, self.source)
            if type(candidates) in [tuple, list]:
                out = [F.vertical_flip(c) for c in candidates]
                self.nested_set(x, out, self.target)
            else:
                self.nested_set(x, F.vertical_flip(candidates), self.target)
            x[self.get_name(x)] = True
        else:
            self.nested_set(x, self.nested_get(x, self.source), self.target)
            x[self.get_name(x)] = False
        return x


class RandomErasing(Transform, v2.RandomErasing):
    """Randomly erase a rectangular region in the image."""

    _NAMES = ["i", "j", "h", "w"]

    def __init__(
        self,
        p=0.5,
        scale=(0.02, 0.33),
        ratio=(0.3, 3.3),
        value=0,
        inplace=False,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(p, scale, ratio, value, inplace)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.zeros(4)
            return x
        params = self.make_params([self.nested_get(x, self.source)])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        x[self.get_name(x)] = torch.Tensor(
            [params["i"], params["j"], params["h"], params["w"]]
        )
        return x


class RandomAffine(Transform, v2.RandomAffine):
    """Randomly apply affine transformation to the image."""

    _NAMES = ["angle", "translate_x", "translate_y", "scale", "shear_x", "shear_y"]

    def __init__(
        self,
        degrees,
        translate=None,
        scale=None,
        shear=None,
        interpolation=InterpolationMode.NEAREST,
        fill=0,
        center=None,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(degrees, translate, scale, shear, interpolation, fill, center)
        self.source = source
        self.target = target

    def __call__(self, x):
        params = self.make_params([self.nested_get(x, self.source)])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        x[self.get_name(x)] = torch.Tensor(
            [
                params["angle"],
                *params["translate"],
                params["scale"],
                *params["shear"],
            ]
        )
        return x


class RandomPerspective(Transform, v2.RandomPerspective):
    """Randomly apply perspective transformation to the image."""

    def __init__(
        self,
        distortion_scale=0.5,
        p=0.5,
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(distortion_scale, p, interpolation, fill)
        self.source = source
        self.target = target

    def __call__(self, x):
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.zeros(8)
            return x
        params = self.make_params([self.nested_get(x, self.source)])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        coeffs = params["coefficients"]
        x[self.get_name(x)] = torch.Tensor(coeffs)
        return x


class GaussianNoise(Transform, v2.GaussianNoise):
    """Add Gaussian noise to the image (torchvision implementation)."""

    def __init__(
        self, mean=0.0, sigma=0.1, p=0.5, source: str = "image", target: str = "image"
    ):
        super().__init__(mean, sigma)
        self.p = p
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.Tensor([0.0, 0.0])
            return x
        params = self.make_params([self.nested_get(x, self.source)])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        x[self.get_name(x)] = torch.Tensor([self.mean, self.sigma])
        return x


def _blur_matrix(size: int, kernel_size: int, sigma: float) -> torch.Tensor:
    """Matrix applying a 1D Gaussian blur with reflect padding to ``size`` pixels."""
    half = kernel_size // 2
    offsets = torch.arange(-half, half + 1)
    weights = torch.exp(-0.5 * (offsets / sigma) ** 2)
    weights = weights / weights.sum()
    index = (torch.arange(size)[:, None] + offsets).abs()
    index = torch.where(index >= size, 2 * (size - 1) - index, index)
    matrix = torch.zeros(size, size)
    return matrix.scatter_add_(1, index, weights.expand_as(index).contiguous())


def _separable_gaussian_blur(image, kernel_size, sigma):
    """Blur rows, then columns, of a uint8 image: same result, far less work.

    torchvision convolves with the full 2D kernel, i.e. 529 products per pixel for
    a 23x23 kernel. Results agree up to float rounding (at most 1/255).
    """
    is_pil = isinstance(image, Image.Image)
    pixels = F.pil_to_tensor(image) if is_pil else image
    height, width = pixels.shape[-2:]
    rows = _blur_matrix(height, kernel_size[1], sigma[1])
    columns = _blur_matrix(width, kernel_size[0], sigma[0])
    blurred = rows @ (pixels.float() @ columns.T)
    blurred = blurred.round_().clamp_(0, 255).to(torch.uint8)
    return F.to_pil_image(blurred, mode=image.mode) if is_pil else blurred


class GaussianBlur(Transform, v2.GaussianBlur):
    """Apply Gaussian blur to image with random sigma values."""

    # Below this, torchvision's 2D convolution is as fast.
    _MIN_SEPARABLE_KERNEL = 7

    _NAMES = ["sigma_x", "sigma_y"]

    def __init__(
        self,
        kernel_size,
        sigma=(0.1, 2.0),
        p=1,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(kernel_size, sigma)
        self.p = p
        self.source = source
        self.target = target

    def transform(self, image, params):
        kernel = self.kernel_size
        if min(kernel) >= self._MIN_SEPARABLE_KERNEL:
            if isinstance(image, Image.Image) and image.mode in ("RGB", "L"):
                size = image.size
            elif type(image) is torch.Tensor and image.dtype == torch.uint8:
                size = image.shape[:-3:-1] if image.device.type == "cpu" else (0, 0)
            else:
                size = (0, 0)
            # Reflect padding needs an image larger than half the kernel.
            if size[0] > kernel[0] // 2 and size[1] > kernel[1] // 2:
                return _separable_gaussian_blur(image, kernel, params["sigma"])
        return super().transform(image, params)

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.zeros((2,))
            return x
        params = self.make_params([])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        x[self.get_name(x)] = torch.Tensor(params["sigma"])
        return x


class PILGaussianBlur(Transform):
    """PIL-based Gaussian blur transform with random sigma sampling."""

    _NAMES = ["sigma_x", "sigma_y"]

    def __init__(self, sigma=None, p=1, source: str = "image", target: str = "image"):
        """Gaussian blur as a callable object.

        Args:
            sigma (Sequence[float]): range to sample the radius of the gaussian blur filter.
                Defaults to [0.1, 2.0].
            p (float): probability of applying the transform.
            source (str): source key in the data dictionary.
            target (str): target key in the data dictionary.
        """
        if sigma is None:
            sigma = [0.1, 2.0]

        self.sigma = sigma
        self.p = p
        self.source = source
        self.target = target

    def __call__(self, x):
        """Applies gaussian blur to an input image.

        Args:
            x (dict): Data dictionary containing the image to transform.

        Returns:
            dict: Data dictionary with blurred image.
        """
        if self.p < 1 and torch.rand(1) >= self.p:
            x[self.get_name(x)] = torch.zeros((1,))
            return x
        sigma = torch.rand((1,)) * (self.sigma[1] - self.sigma[0]) + self.sigma[0]
        x[self.get_name(x)] = sigma
        image = self._pixels(self.nested_get(x, self.source), sigma)
        self.nested_set(x, image, self.target)
        return x

    @staticmethod
    def _pixels(image, sigma):
        return image.filter(ImageFilter.GaussianBlur(radius=sigma.item()))


class UniformTemporalSubsample(Transform):
    """Select evenly spaced frames along the specified temporal dimension."""

    def __init__(
        self,
        num_samples: int,
        temporal_dim: int = -3,
        source: str = "video",
        target: str = "video",
    ):
        super().__init__()
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.num_samples = num_samples
        self.temporal_dim = temporal_dim
        self.source = source
        self.target = target

    def forward(self, x: dict) -> dict:
        video = self.nested_get(x, self.source)
        count = video.shape[self.temporal_dim]
        if count == 0:
            raise ValueError("Cannot sample a video with no frames")
        indices = torch.linspace(
            0, count - 1, self.num_samples, device=video.device
        ).long()
        self.nested_set(x, video.index_select(self.temporal_dim, indices), self.target)
        return x


class RandomContiguousTemporalSampler(Transform):
    """Randomly sample contiguous frames from a video sequence."""

    def __init__(self, source, target, num_frames, frame_subsampling: int = 1):
        super().__init__()
        if num_frames < 1 or frame_subsampling < 1:
            raise ValueError("num_frames and frame_subsampling must be positive")
        self.source = source
        self.target = target
        self.num_frames = num_frames
        self.frame_subsampling = frame_subsampling

    def __call__(self, x):
        metadata = self.nested_get(x, self.source).get_metadata()
        T = int(metadata["video"]["duration"][0] * metadata["video"]["fps"][0])
        covering = (self.num_frames - 1) * self.frame_subsampling + 1
        if T < covering:
            raise ValueError(f"Video has {T} frames but sampling requires {covering}")
        start = torch.randint(low=0, high=T - covering + 1, size=(1,)).item()
        video_frames = []  # video frame buffer

        # Seek and return frames
        count = 0
        for frame in islice(
            self.nested_get(x, self.source).seek(start / metadata["video"]["fps"][0]),
            covering,
        ):
            if count % self.frame_subsampling == 0:
                video_frames.append(frame["data"])
            count += 1
        # Stack it into a tensor
        self.nested_set(x, torch.stack(video_frames, 0), self.target)
        x[self.get_name(x)] = start
        return x


class RGB(Transform, v2.RGB):
    """Convert image to RGB format."""

    def __init__(self, source: str = "image", target: str = "image"):
        super().__init__()
        self.source = source
        self.target = target

    def __call__(self, x):
        self.nested_set(
            x, F.grayscale_to_rgb(self.nested_get(x, self.source)), self.target
        )
        return x


class Resize(Transform, v2.Resize):
    """Resize image to specified size."""

    def __init__(
        self,
        size,
        interpolation=2,
        max_size=None,
        antialias=True,
        source="image",
        target="image",
    ) -> None:
        super().__init__(size, interpolation, max_size, antialias)
        self.source = source
        self.target = target

    def __call__(self, x):
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), []), self.target
        )
        return x


class ColorJitter(Transform, v2.ColorJitter):
    """Randomly change brightness, contrast, saturation, and hue of an image."""

    def __init__(
        self,
        brightness=None,
        contrast=None,
        saturation=None,
        hue=None,
        p=1,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(brightness, contrast, saturation, hue)
        self.p = p
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p < 1 and torch.rand(1) > self.p:
            self.nested_set(x, self.nested_get(x, self.source), self.target)
            x[self.get_name(x)] = torch.zeros(8)
            return x
        params = self.make_params([])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        brightness_factor = params["brightness_factor"]
        contrast_factor = params["contrast_factor"]
        saturation_factor = params["saturation_factor"]
        hue_factor = params["hue_factor"]
        perm = params["fn_idx"].tolist()
        x[self.get_name(x)] = torch.Tensor(
            [brightness_factor, contrast_factor, saturation_factor, hue_factor] + perm
        )
        return x


class RandomRotation(Transform, v2.RandomRotation):
    """Rotate image by random angle within specified degrees range."""

    def __init__(
        self,
        degrees,
        interpolation=InterpolationMode.NEAREST,
        expand=False,
        center=None,
        fill=0,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(degrees, interpolation, expand, center, fill)
        self.source = source
        self.target = target

    def __call__(self, x):
        angle = self.make_params([])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), angle), self.target
        )
        x[self.get_name(x)] = angle
        return x


class RandomChannelPermutation(Transform, v2.RandomChannelPermutation):
    """Randomly permute the channels of an image."""

    def __init__(self, source: str = "image", target: str = "image"):
        super().__init__()
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        num_channels, *_ = query_chw([self.nested_get(x, self.source)])
        perm = torch.randperm(num_channels)
        self.nested_set(
            x, F.permute_channels(self.nested_get(x, self.source), perm), self.target
        )
        x[self.get_name(x)] = perm
        return x


class RandomCrop(Transform, v2.RandomCrop):
    """Crop a random portion of image and resize it to given size."""

    _NAMES = ["needs_crop", "top", "left", "height", "width", "needs_pad", "padding"]

    def __init__(
        self,
        size,
        padding=None,
        pad_if_needed=False,
        fill=0,
        padding_mode="constant",
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(size, padding, pad_if_needed, fill, padding_mode)
        self.source = source
        self.target = target

    def __call__(self, x):
        params = self.make_params([self.nested_get(x, self.source)])
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), params), self.target
        )
        values = []
        values.append(params["needs_crop"])
        values.append(params["top"])
        values.append(params["left"])
        values.append(params["height"])
        values.append(params["width"])
        values.append(params["needs_pad"])
        values.extend(params["padding"])
        x[self.get_name(x)] = torch.Tensor(values)
        return x


class RandomHorizontalFlip(Transform, v2.RandomHorizontalFlip):
    """Horizontally flip the given image randomly with a given probability."""

    def __init__(self, p=0.5, source: str = "image", target: str = "image"):
        super().__init__(p)
        self.source = source
        self.target = target

    def __call__(self, x) -> Any:
        if self.p > 0 and torch.rand(1) < self.p:
            candidates = self.nested_get(x, self.source)
            if type(candidates) in [tuple, list]:
                out = [self._pixels(c) for c in candidates]
                self.nested_set(x, out, self.target)
            else:
                self.nested_set(x, self._pixels(candidates), self.target)
            x[self.get_name(x)] = True
        else:
            self.nested_set(x, self.nested_get(x, self.source), self.target)
            x[self.get_name(x)] = False
        return x

    @staticmethod
    def _pixels(image):
        return F.horizontal_flip(image)


class RandomResizedCrop(Transform, v2.RandomResizedCrop):
    """Crop a random portion of image and resize it to given size."""

    _NAMES = ["top", "left", "height", "width"]

    def __init__(
        self,
        size: Union[int, Sequence[int]],
        scale: Tuple[float, float] = (0.08, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        interpolation: Union[InterpolationMode, int] = InterpolationMode.BILINEAR,
        antialias: Optional[bool] = True,
        source: str = "image",
        target: str = "image",
    ):
        super().__init__(size, scale, ratio, interpolation, antialias)
        self.source = source
        self.target = target

    def __call__(self, x):
        candidates = self.nested_get(x, self.source)
        params = self.make_params(
            list(candidates) if isinstance(candidates, (tuple, list)) else [candidates]
        )
        if type(candidates) in [tuple, list]:
            out = [self.transform(c, params) for c in candidates]
            self.nested_set(x, out, self.target)
        else:
            self.nested_set(
                x, self.transform(self.nested_get(x, self.source), params), self.target
            )
        values = []
        values.append(params["top"])
        values.append(params["left"])
        values.append(params["height"])
        values.append(params["width"])
        x[self.get_name(x)] = torch.Tensor(values)
        return x


class PatchMasking(Transform):
    """Randomly masks square patches in an image, similar to patch masking used in Masked Signal Encoding (MSE) tasks.

    This transform operates on a dictionary input, applies patch masking to the image found at the specified `source` key,
    and writes the masked image to the `target` key. It also saves a boolean mask matrix (one entry per patch) to the
    `mask_key` in the dictionary, indicating which patches were masked (False) or kept (True).
    The output image remains in the same format as the input (PIL Image or Tensor), and the masking is performed efficiently
    for both input types.

    Args:
        patch_size (int): The size (in pixels) of each square patch to be masked.
        drop_ratio (float): The exact fraction of patches to randomly mask (set to the mask value).
        source (str): The key in the input dictionary from which to read the image.
        target (str): The key in the output dictionary to which the masked image will be written.
        mask_key (str): The key in the output dictionary to which the boolean patch mask will be written.
        fill_value (float, optional): The value to use for masked patches. If None, defaults to 0.0 for float tensors,
            and 128/255.0 for PIL images (mid-gray). Can be set to any float in [0,1] for normalized images.
    """

    def __init__(
        self,
        patch_size: int = 16,
        drop_ratio: float = 0.5,
        source: str = "image",
        target: str = "image",
        fill_value: float = None,
        mask_key: str = "patch_mask",
    ):
        super().__init__()
        if not 0.0 <= drop_ratio <= 1.0:
            raise ValueError(f"drop_ratio must be in [0, 1], got {drop_ratio}")
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        self.mask_key = mask_key
        self.patch_size = patch_size
        self.drop_ratio = drop_ratio
        self.source = source
        self.target = target
        self.fill_value = fill_value

    def __call__(self, x):
        img = self.nested_get(x, self.source)
        img_tensor = self._to_tensor(img)
        C, H, W = img_tensor.shape

        # Compute number of patches
        n_patches_h = H // self.patch_size
        n_patches_w = W // self.patch_size
        total_patches = n_patches_h * n_patches_w

        # Generate mask with EXACT drop ratio (not probabilistic)
        n_masked = int(total_patches * self.drop_ratio)
        perm = torch.randperm(total_patches)
        mask_flat = torch.ones(total_patches, dtype=torch.bool)
        mask_flat[perm[:n_masked]] = False  # False = masked
        mask = mask_flat.reshape(n_patches_h, n_patches_w)

        # Determine fill value
        fill_value = self.fill_value if self.fill_value is not None else 0.0
        fill = torch.tensor(
            fill_value, dtype=img_tensor.dtype, device=img_tensor.device
        )

        # Efficient masking via reshape + broadcast (no full-resolution mask needed)
        ps = self.patch_size
        ph, pw = n_patches_h * ps, n_patches_w * ps
        # Reshape patchable region to (C, n_h, ps, n_w, ps) and broadcast small mask
        patches = img_tensor[:, :ph, :pw].reshape(C, n_patches_h, ps, n_patches_w, ps)
        patch_mask = mask[None, :, None, :, None]  # (1, n_h, 1, n_w, 1)
        masked_patches = torch.where(patch_mask, patches, fill)

        # Reconstruct image (keep remainder pixels unchanged)
        if ph == H and pw == W:
            masked_img_out = masked_patches.reshape(C, H, W)
        else:
            masked_img_out = img_tensor.clone()
            masked_img_out[:, :ph, :pw] = masked_patches.reshape(C, ph, pw)

        self.nested_set(x, masked_img_out, self.target)
        self.nested_set(x, mask, self.mask_key)
        return x

    @staticmethod
    def _to_tensor(img):
        if isinstance(img, torch.Tensor):
            if img.dtype == torch.uint8:
                img = img.float() / 255.0
            if img.ndim == 3:
                return img
            elif img.ndim == 2:
                return img.unsqueeze(0)
        elif isinstance(img, Image.Image):
            return F.pil_to_tensor(img).float() / 255.0
        else:
            raise TypeError("Unsupported image type")


class CenterCrop(Transform, v2.CenterCrop):
    """Crop the center of an image to the given size."""

    _NAMES = []

    def __init__(self, size, source: str = "image", target: str = "image"):
        super().__init__(size)
        self.source = source
        self.target = target

    def __call__(self, x):
        self.nested_set(
            x, self.transform(self.nested_get(x, self.source), []), self.target
        )
        return x


class random_seed:
    """Context manager that forks the torch RNG, seeds it, and restores on exit.

    Only forks the torch RNG since all transforms use torch random ops.
    Avoids the overhead of saving/restoring Python and NumPy RNG states
    (~7.5KB copied per call previously).
    """

    def __init__(self, seed):
        self.seed = int(seed)
        self._fork = torch.random.fork_rng(enabled=True)

    def __enter__(self):
        self._fork.__enter__()
        torch.manual_seed(self.seed)
        return self

    def __exit__(self, *args):
        return self._fork.__exit__(*args)


class ControlledTransform(Transform):
    """Face Landmarks dataset."""

    def __init__(
        self, transform: callable, seed_offset: int = 0, key: Optional[str] = "idx"
    ):
        super().__init__()
        self.seed_offset = seed_offset
        self._transform = transform
        self.key = key

    def __call__(self, x):
        with random_seed(x["idx"] + self.seed_offset):
            x = self._transform(x)
        return x


class Conditional(Transform):
    """Apply transform conditionally based on a data dictionary key."""

    def __init__(self, transform, condition_key, apply_on_true=True):
        super().__init__()
        self._transform = transform
        self.condition_key = condition_key
        self.apply_on_true = apply_on_true

    def __call__(self, x):
        if x[self.condition_key] and self.apply_on_true:
            return self._transform(x)
        elif not x[self.condition_key] and not self.apply_on_true:
            return self._transform(x)
        # if the transform is not applied we still inform the user
        # otherwise collate_fn will complain
        x[self._transform.get_name(x)] = self._transform.BYPASS_VALUE
        return x


class AdditiveGaussian(Transform):
    """Add Gaussian noise to input data."""

    BYPASS_VALUE = False

    def __init__(self, sigma, p=1):
        super().__init__()
        if not torch.is_tensor(sigma):
            sigma = torch.Tensor([sigma])[0]
        self.sigma = sigma
        self.p = p

    def __call__(self, x):
        if self.p == 0 or self.p < torch.rand(1):
            x[self.get_name(x)] = self.BYPASS_VALUE
            return x
        x[self.get_name(x)] = True
        out = torch.randn_like(x["image"]).mul_(self.sigma)
        x["image"] = x["image"].add_(out)
        return x


class Compose(v2.Transform):
    """Compose multiple transforms together in sequence."""

    def __init__(self, *args):
        super().__init__()
        self.args = args

    def __call__(self, sample):
        for a in self.args:
            sample = a(sample)
        return sample


class RoundRobinMultiViewTransform(v2.Transform):
    """Round-robin multi-view transform that cycles through transforms using a counter.

    IMPORTANT: This transform is designed to work with RepeatedRandomSampler, where
    each image index appears multiple times consecutively in the batch. It uses an
    internal counter to apply different augmentations to each repeated occurrence.

    BATCH SIZE NOTE: When using this with RepeatedRandomSampler, the batch_size
    parameter refers to the total number of augmented samples, NOT the number of
    unique images. For example, with batch_size=256 and n_views=2, you get 128
    unique images, each appearing twice with different augmentations.

    How it works:
    1. RepeatedRandomSampler produces indices like [0,0,1,1,2,2,...] (for n_views=2)
    2. DataLoader loads the same image multiple times
    3. This transform applies a different augmentation each time using round-robin

    Args:
        transforms: List of transforms, one for each view. The counter cycles
                   through these transforms in order.

    Example:
        # With RepeatedRandomSampler(dataset, n_views=2)
        transform = RoundRobinMultiViewTransform([
            strong_augmentation,  # Applied to 1st occurrence of each image
            weak_augmentation,    # Applied to 2nd occurrence of each image
        ])

    Warning: The internal counter makes this transform stateful and not thread-safe.
    """

    def __init__(self, transforms):
        super().__init__()
        self.transforms = transforms
        self.n_transforms = len(transforms)
        self.counter = 0

    def __call__(self, sample):
        # Use round-robin to apply transforms
        transform_idx = self.counter % self.n_transforms
        self.counter += 1
        return self.transforms[transform_idx](sample)


class MultiViewTransform(v2.Transform):
    """Creates multiple views from one sample by applying different transforms.

    Takes a single sample and applies different transforms to create multiple
    views, returning a list of complete sample dicts. Preserves all modifications
    each transform makes (masks, augmentation params, metadata, etc.).

    Implementation Note:
        This transform uses shallow copy (dict.copy()) for the input sample before
        applying each transform. This is efficient and safe because:
        - The shallow copy shares references to the original tensors/objects
        - Standard transforms create NEW tensors (e.g., through mul(), resize(),
          crop()) rather than modifying inputs in-place
        - The original sample remains unchanged

    Consequences of shallow copy:
        - Memory efficient: Original tensors are not duplicated unnecessarily
        - Safe with torchvision transforms: All torchvision transforms and our
          custom transforms follow the pattern of creating new tensors
        - Caution: If using custom transforms that modify tensors in-place (using
          operations like mul_(), add_() with underscore), views may interfere with
          each other. Always use non-in-place operations in custom transforms.

    Args:
        transforms: Either a list or dict of transforms.
                   - List: Returns a list of views in the same order
                   - Dict: Returns a dict of views with the same keys

    Returns:
        Dict[str, Union[Dict, List[Dict]]:
            - If transforms is a list: Returns a dict mapping the key "views" to a list of transformed sample dicts
            - If transforms is a dict: Returns a dict of transformed sample dicts with the corresponding keys mapping to the samples.
            Each dict contains NEW tensors, not references to the original.

    Example:
    # List input - returns dict with key "views" mapping to a list of views
    transform = MultiViewTransform([
        strong_augmentation,  # Creates first view with strong aug
        weak_augmentation,    # Creates second view with weak aug
    ])
    # Input: {"image": img, "label": 0}
    # Output: {"views": [{"image": img_strong, "label": 0}, {"image": img_weak, "label": 0}]}

    # Dict input - returns dict of named views
    transform = MultiViewTransform({
        "student": strong_augmentation,
        "teacher": weak_augmentation,
    })
    # Input: {"image": img, "label": 0}
    # Output: {"student": {"image": img_strong, "label": 0},
    #          "teacher": {"image": img_weak, "label": 0}}
    """

    def __init__(self, transforms):
        super().__init__()
        self.transforms = transforms
        self.is_keys_specified = isinstance(transforms, dict)

    def __call__(self, sample):
        """Create multiple views by applying different transforms to the sample."""
        if self.is_keys_specified:
            # Dict input - return dict of views
            views = {}
            for key, transform in self.transforms.items():
                # Copy to avoid transforms modifying the original
                sample_copy = sample.copy()
                # Apply transform to entire dict
                transformed = transform(sample_copy)
                views[key] = transformed
        else:
            # List input - return list of views
            views_list = []
            for transform in self.transforms:
                # Copy to avoid transforms modifying the original
                sample_copy = sample.copy()
                # Apply transform to entire dict
                transformed = transform(sample_copy)
                views_list.append(transformed)

            views = {"views": views_list}

        return views


class ContextTargetsMultiBlockMask(Transform):
    """Transform that adds multi-block masks to batch, with multiple target blocks and one disjoint context block.

    Args:
        patch_size: Size of the patch in patches
        num_blocks: Number of blocks to sample
        context_scale: Scale of the context block
        aspect_ratio: Aspect ratio of the blocks
        min_keep: Minimum number of patches that must be in the block

    """

    def __init__(
        self,
        patch_size=16,
        context_scale=(0.85, 1.0),
        context_aspect_ratio=(1.0, 1.0),
        target_scales=((0.15, 0.2),) * 4,
        target_aspect_ratios=((0.75, 1.5),) * 4,
        min_keep=10,
        source: str = "image",
        target_context: str = "mask_context",
        target_targets: str = "masks_target",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.context_scale = context_scale
        self.context_aspect_ratio = context_aspect_ratio
        self.target_scales = target_scales
        self.target_aspect_ratios = target_aspect_ratios
        self.source = source
        self.target_context = target_context
        self.target_targets = target_targets
        if len(target_scales) != len(target_aspect_ratios):
            raise ValueError(
                "Each scale must have its associated aspect ratio and vice versa.",
                f"Received {len(target_scales)=} {len(target_aspect_ratios)=}",
            )

        self.min_keep = min_keep

    def __call__(self, x):
        source = self.nested_get(x, self.source)
        if isinstance(source, PIL.Image.Image):
            W, H = source.size  # PIL is W,H
        elif isinstance(source, torch.Tensor):
            # assumes H W
            H, W = source.shape[-2:]
        else:
            raise ValueError(
                f"Source must be a PIL.Image.Image or a torch.Tensor, but got {type(source)} instead."
            )

        scales = [self.context_scale, *self.target_scales]
        aspect_ratios = [self.context_aspect_ratio, *self.target_aspect_ratios]
        context_mask, *target_masks = multi_block_mask(
            H // self.patch_size,
            W // self.patch_size,
            block_scales=scales,
            aspect_ratios=aspect_ratios,
            min_keep=self.min_keep,
        )
        # makes targets disjoint with context
        for mask in target_masks:
            context_mask &= ~mask

        x[self.target_context] = torch.nonzero(context_mask.flatten()).squeeze()
        x[self.target_targets] = [
            torch.nonzero(mask.flatten()).squeeze() for mask in target_masks
        ]
        x[self.get_name(x)] = torch.tensor([scales, aspect_ratios])
        return x


class IWMAction(Transform):
    """Encode the photometric action mapping a source view to a target view.

    Image World Models (Garrido et al. 2024) condition their predictor on the
    transformation ``a_{x->y}`` between views. Reads the parameters recorded by
    :class:`ColorJitter` in both views, and by :class:`RandomGrayscale`,
    :class:`GaussianBlur` and :class:`RandomSolarize` in the source, and writes::

        [brightness, contrast, saturation, hue, grayscale, blur, solarize]

    Brightness, contrast and saturation are multiplicative, so they are encoded
    as target / source factor ratios; hue is additive, so as target - source
    (matching the actions shown in the paper's Fig. 1). A skipped or absent
    jitter counts as the identity and an absent destructive augmentation as not
    applied, so ``[1, 1, 1, 0, 0, 0, 0]`` means no transformation. The random
    order in which ColorJitter applies its four adjustments is not encoded.

    Args:
        source_view: Key of the source view.
        target_view: Key of the target view.
        target: Key the action is written to.
    """

    _IDENTITY_JITTER = (1.0, 1.0, 1.0, 0.0)

    def __init__(
        self,
        source_view: str = "source",
        target_view: str = "target",
        target: str = "action",
    ):
        super().__init__()
        self.source_view = source_view
        self.target_view = target_view
        self.target = target

    def _jitter(self, view):
        params = view.get("ColorJitter")
        if params is None or not params.any():
            return torch.tensor(self._IDENTITY_JITTER)
        return params[:4]

    def __call__(self, x):
        source = self.nested_get(x, self.source_view)
        target = self.nested_get(x, self.target_view)
        jitter_s, jitter_t = self._jitter(source), self._jitter(target)
        blur = source.get("GaussianBlur")
        destructive = torch.tensor(
            [
                float(source.get("RandomGrayscale", False)),
                float(blur is not None and bool(blur.any())),
                float(source.get("RandomSolarize", False)),
            ]
        )
        x[self.target] = torch.cat(
            [jitter_t[:3] / jitter_s[:3], jitter_t[3:] - jitter_s[3:], destructive]
        )
        return x


class RandomMask(Transform):
    r"""Creates a random MAE-style mask for an image.

    This transform generates a random permutation of all patch indices for an
    input image. It then splits these indices into two disjoint sets:
    'visible' and 'masked', according to the specified `mask_ratio`.

    It also provides an `ids_restore` tensor, which can un-shuffle a sequence
    of patches back to its original 2D grid order. All outputs are added as
    new keys to the sample dictionary.

    Example:
        >>> # xdoctest: +SKIP
        >>> transform = RandomMask(patch_size=16, mask_ratio=0.75)
        >>> sample = {"image": torch.randn(3, 224, 224)}
        >>> result = transform(sample)
        >>> sorted(result.keys())
        ['image', 'ids_restore', 'len_keep', 'mask_masked', 'mask_visible']
        >>> result["len_keep"]
        49
        >>> result["mask_visible"].shape
        torch.Size([49])

    Args:
        patch_size (int): The height and width of each square patch.
        mask_ratio (float): The fraction of patches to be masked (e.g., 0.75).
        source (str): The key in the sample dict for the source image tensor.
        target_visible (str): The key to use when storing visible patch indices.
        target_masked (str): The key to use when storing masked patch indices.
        target_ids_restore (str): The key to use for the restoration indices.
        target_len_keep (str): The key to use for the count of visible patches.
    """

    def __init__(
        self,
        patch_size=16,
        mask_ratio=0.75,
        source: str = "image",
        target_visible: str = "mask_visible",
        target_masked: str = "mask_masked",
        target_ids_restore: str = "ids_restore",
        target_len_keep: str = "len_keep",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.source = source
        self.target_visible = target_visible
        self.target_masked = target_masked
        self.target_ids_restore = target_ids_restore
        self.target_len_keep = target_len_keep

    def __call__(self, x):
        source = self.nested_get(x, self.source)
        if isinstance(source, PIL.Image.Image):
            W, H = source.size  # PIL is W,H
        elif isinstance(source, torch.Tensor):
            # NOTE assumes _HW
            H, W = source.shape[-2:]
        else:
            raise ValueError(
                f"Source must be a PIL.Image.Image or a torch.Tensor, but got {type(source)} instead."
            )

        num_patches = (H // self.patch_size) * (W // self.patch_size)
        len_keep = int(num_patches * (1 - self.mask_ratio))

        # Generate random noise and shuffle indices (like MAE)
        noise = torch.rand(num_patches)
        ids_shuffle = torch.argsort(noise)
        ids_restore = torch.argsort(ids_shuffle)  # inverse permutation

        # Split into visible and masked
        mask_visible = ids_shuffle[:len_keep]  # first len_keep are visible
        mask_masked = ids_shuffle[len_keep:]  # rest are masked

        # Add to sample
        x[self.target_visible] = mask_visible
        x[self.target_masked] = mask_masked
        x[self.target_ids_restore] = (
            ids_restore  # NEW: for reconstructing full sequence
        )
        x[self.target_len_keep] = len_keep

        return x


def _rgb_to_lab(image: torch.Tensor) -> torch.Tensor:
    """Convert a float RGB tensor in [0, 1] to CIE Lab space.

    Args:
        image: Tensor of shape ``(..., 3, H, W)`` with values in ``[0, 1]``
            (sRGB, D65 white point).

    Returns:
        Tensor of the same shape with channel 0 = L (``[0, 100]``) and
        channels 1, 2 = a, b (roughly ``[-128, 127]``).
    """
    r, g, b = image[..., 0:1, :, :], image[..., 1:2, :, :], image[..., 2:3, :, :]

    def _linearize(c):
        return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055).pow(2.4))

    r, g, b = _linearize(r), _linearize(g), _linearize(b)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    delta = 6.0 / 29.0

    def _f(t):
        return torch.where(
            t > delta**3,
            t.clamp(min=1e-8).pow(1.0 / 3.0),
            t / (3 * delta**2) + 4.0 / 29.0,
        )

    fx, fy, fz = _f(x), _f(y), _f(z)
    light = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return torch.cat([light, a, b_chan], dim=-3)


class RGBToLabViews(Transform):
    """Split an RGB image into CMC's luminance (L) and chrominance (ab) views.

    Converts the image at ``source`` to CIE Lab space and emits it as two
    views sharing the same spatial content: a single-channel L view and a
    two-channel ab view, each roughly normalized to ``[-1, 1]``. This lets
    CMC :cite:`tian2020contrastive` treat different color-space channels of
    one augmented crop as the two "views" to contrast, instead of two
    independently augmented images. Apply this as the *last* step of the
    transform chain, after any spatial augmentation (crop/flip) — color
    jitter should be avoided since it would corrupt the ab signal.

    Used by :func:`stable_pretraining.forward.cmc`.

    Args:
        source: Key of the RGB image tensor in the sample dict (default ``"image"``).

    Example:
        ::

            from stable_pretraining.data import transforms

            train_transform = transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(),
                transforms.RGBToLabViews(),
            )
    """

    def __init__(self, source: str = "image"):
        super().__init__()
        self.source = source

    def __call__(self, x) -> Any:
        lab = _rgb_to_lab(self.nested_get(x, self.source))
        l_view = x.copy()
        l_view[self.source] = lab[0:1] / 50.0 - 1.0
        ab_view = x.copy()
        ab_view[self.source] = lab[1:3] / 110.0
        return {"views": [l_view, ab_view]}


# class RandomClassSwitch(v2.Transform):
#     def __init__(
#         self,
#         label_key: str,
#         new_key: str,
#         p: float,
#         low: int = -2147483648,
#         high: int = 0,
#     ):
#         super().__init__()
#         self.p = p
#         self.label_key = label_key
#         self.new_key = new_key
#         self.low = low
#         self.high = high

#     def __call__(self, sample: dict):
#         assert type(sample) is dict
#         assert self.label_key in sample
#         assert self.new_key not in sample
#         if self.p > 0 and torch.rand(1) < self.p:
#             if torch.is_tensor(sample[self.label_key]):
#                 sample[self.new_key] = torch.randint(
#                     low=self.low, high=self.high, size=()
#                 )
#             else:
#                 sample[self.new_key] = np.random.randint(low=self.low, high=self.high)
#         else:
#             sample[self.new_key] = sample[self.label_key]
#         return sample


class AlignedMultiCrop(Transform):
    """Square crops of one image whose patches fall on a shared grid.

    The image is cropped once (random aspect ratio, as large as it allows),
    resized to a square whose side is a multiple of ``patch_size`` and flipped
    half of the time. Every view is then cut from that square at a random
    position on the patch grid, without resizing, so that where two views
    overlap their patches cover the same pixels. This is the view construction
    of JEM (Seitzer et al., 2026).

    Args:
        sizes: Side in pixels of each view by name; ``"teacher"`` is required
            and every side is a multiple of ``patch_size``.
        transform: Applied to each view on its own, after the crop (e.g.
            photometric augmentations and ``ToImage``).
        patch_size: Side of a patch in pixels.
        scale: Range of the share of the cropped image that the teacher view covers.
        ratio: Range of the aspect ratio of the crop taken from the image.
        min_overlap: Least share of a view's patches that lies in the teacher view.

    Returns:
        Dict of views by name. Each is a copy of the sample with its own
        ``"image"`` and with ``"offset"``, the patch row and column of the
        view's top left corner on the grid.
    """

    def __init__(
        self,
        sizes: dict[str, int],
        transform=None,
        patch_size: int = 16,
        scale: Tuple[float, float] = (0.32, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        min_overlap: float = 0.1,
    ):
        super().__init__()
        if "teacher" not in sizes or any(s % patch_size for s in sizes.values()):
            raise ValueError(
                f"sizes needs a 'teacher' view and multiples of {patch_size}, got {sizes}"
            )
        self.sizes = sizes
        self.view_transform = transform
        self.patch_size = patch_size
        self.scale = scale
        self.ratio = ratio
        self.min_overlap = min_overlap

    def __call__(self, x):
        image = x["image"]
        _, height, width = query_chw([image])
        patch, teacher = self.patch_size, self.sizes["teacher"]

        aspect = math.exp(torch.empty(1).uniform_(*map(math.log, self.ratio)).item())
        crop_width = min(width, round(height * aspect))
        crop_height = min(height, round(crop_width / aspect))
        top = torch.randint(height - crop_height + 1, (1,)).item()
        left = torch.randint(width - crop_width + 1, (1,)).item()
        share = torch.empty(1).uniform_(*self.scale).item()
        side = max(teacher, round(teacher / math.sqrt(share) / patch) * patch)
        image = F.resized_crop(
            image, top, left, crop_height, crop_width, [side, side], antialias=True
        )
        if torch.rand(1) < 0.5:
            image = F.horizontal_flip(image)

        def place(size: int) -> torch.Tensor:
            return torch.randint((side - size) // patch + 1, (2,))

        offsets = {"teacher": place(teacher)}
        teacher_end = offsets["teacher"] + teacher // patch
        for name, size in self.sizes.items():
            while name not in offsets:
                offset = place(size)
                shared = torch.minimum(offset + size // patch, teacher_end)
                shared = (shared - torch.maximum(offset, offsets["teacher"])).clamp(0)
                if shared.prod() >= self.min_overlap * (size // patch) ** 2:
                    offsets[name] = offset

        views = {}
        for name, offset in offsets.items():
            top, left = (offset * patch).tolist()
            size = self.sizes[name]
            view = {
                **x,
                "image": F.crop(image, top, left, size, size),
                "offset": offset,
            }
            views[name] = self.view_transform(view) if self.view_transform else view
        return views
