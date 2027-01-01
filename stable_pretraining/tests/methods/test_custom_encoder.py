"""LeJEPA and VISReg with custom (non-timm) encoders and ``embed_dim``."""

import pytest
import torch
import torch.nn as nn

from stable_pretraining.methods import LeJEPA, VISReg

pytestmark = pytest.mark.unit

OUT_DIM = 16


class _Encoder(nn.Module):
    """Convolutional encoder without an ``.embed_dim`` attribute."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(2).mean(-1)


ENCODERS = {
    "3d": (nn.Conv3d, (1, 8, 8, 8)),
    "1-channel": (nn.Conv2d, (1, 16, 16)),
}


def _build(method, **kwargs):
    return method(projector=nn.Linear(OUT_DIM, 8), **kwargs)


@pytest.mark.parametrize("method", [LeJEPA, VISReg])
@pytest.mark.parametrize("kind", ENCODERS)
def test_custom_encoder_trains_and_embeds(method, kind):
    conv, shape = ENCODERS[kind]
    encoder = _Encoder(conv(1, OUT_DIM, kernel_size=4, stride=4))
    model = _build(method, encoder_name=encoder, embed_dim=OUT_DIM)
    assert model.backbone is encoder

    views = [torch.randn(4, *shape) for _ in range(2)]
    model.train()
    out = model(global_views=views, local_views=views)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert encoder.conv.weight.grad is not None

    model.eval()
    assert model(images=views[0]).embedding.shape == (4, OUT_DIM)


@pytest.mark.parametrize("method", [LeJEPA, VISReg])
def test_embed_dim_read_from_encoder(method):
    encoder = _Encoder(nn.Conv2d(1, OUT_DIM, kernel_size=4))
    encoder.embed_dim = OUT_DIM
    assert _build(method, encoder_name=encoder).embed_dim == OUT_DIM


@pytest.mark.parametrize("method", [LeJEPA, VISReg])
def test_missing_embed_dim_raises(method):
    encoder = _Encoder(nn.Conv2d(1, OUT_DIM, kernel_size=4))
    with pytest.raises(ValueError, match="pass `embed_dim=`"):
        _build(method, encoder_name=encoder)


@pytest.mark.parametrize("method", [LeJEPA, VISReg])
def test_invalid_encoder_type_raises(method):
    with pytest.raises(TypeError, match="timm model name or an nn.Module"):
        _build(method, encoder_name=123)
