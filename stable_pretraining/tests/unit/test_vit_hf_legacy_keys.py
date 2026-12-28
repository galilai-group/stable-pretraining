"""``vit_hf`` loads state dicts saved before transformers 5.9 renamed the ViT modules."""

import copy

import pytest
import torch
from torch import nn

from stable_pretraining.backbone.utils import vit_hf

pytestmark = pytest.mark.unit

# Current name -> name used up to transformers 5.8, spelled out here rather than
# derived from the implementation.
LEGACY_NAMES = {
    ".attention.q_proj.": ".attention.attention.query.",
    ".attention.k_proj.": ".attention.attention.key.",
    ".attention.v_proj.": ".attention.attention.value.",
    ".attention.o_proj.": ".attention.output.dense.",
    ".mlp.fc1.": ".intermediate.dense.",
    ".mlp.fc2.": ".output.dense.",
}


@pytest.fixture(autouse=True)
def _isolate_rng():
    with torch.random.fork_rng(devices=[]):
        yield


class Wrapper(nn.Module):
    """Holds the ViT under a prefix, next to a module that uses the legacy names."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.vit = vit_hf(
            "tiny",
            patch_size=16,
            image_size=32,
            num_hidden_layers=2,
            hidden_size=24,
            intermediate_size=48,
        )
        self.other = nn.ModuleDict(
            {"encoder": nn.ModuleDict({"layer": nn.ModuleList([nn.Linear(2, 2)])})}
        )


def to_legacy(state_dict, prefix="vit."):
    legacy = {}
    for key, value in state_dict.items():
        key = key.replace(f"{prefix}layers.", f"{prefix}encoder.layer.", 1)
        for new, old in LEGACY_NAMES.items():
            key = key.replace(new, old)
        legacy[key] = value
    return legacy


def assert_same_weights(model, expected):
    actual = model.state_dict()
    assert list(actual) == list(expected)
    for key, value in expected.items():
        assert torch.equal(actual[key], value), key


@pytest.mark.parametrize("convert", [to_legacy, dict], ids=["legacy", "current"])
@pytest.mark.parametrize("copied", [False, True], ids=["original", "deepcopy"])
def test_state_dict_round_trip(convert, copied):
    source, target = Wrapper(0).eval(), Wrapper(1).eval()
    if copied:  # TeacherStudentWrapper deep-copies its backbone
        target = copy.deepcopy(target)
    checkpoint = convert(source.state_dict())
    keys = list(checkpoint)

    target.load_state_dict(checkpoint, strict=True)

    assert list(checkpoint) == keys
    assert_same_weights(target, source.state_dict())
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(
            target.vit(images).last_hidden_state,
            source.vit(images).last_hidden_state,
            rtol=0,
            atol=0,
        )


def test_legacy_layout_is_the_one_transformers_used():
    legacy = to_legacy(Wrapper(0).state_dict())
    names = {
        key.removeprefix("vit.encoder.layer.1.").rsplit(".", 1)[0]
        for key in legacy
        if key.startswith("vit.encoder.layer.1.")
    }
    assert names == {
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
        "layernorm_before",
        "layernorm_after",
    }


def test_legacy_state_dict_loads_into_a_bare_vit():
    source, target = Wrapper(0).vit, Wrapper(1).vit
    checkpoint = to_legacy(source.state_dict(), prefix="")
    target.load_state_dict(checkpoint, strict=True)
    assert_same_weights(target, source.state_dict())


def test_only_the_missing_legacy_key_is_reported():
    checkpoint = to_legacy(Wrapper(0).state_dict())
    del checkpoint["vit.encoder.layer.1.output.dense.weight"]
    target = Wrapper(1)
    result = target.load_state_dict(checkpoint, strict=False)
    expected = (
        "vit.layers.1.mlp.fc2.weight"
        if hasattr(target.vit, "layers")
        else "vit.encoder.layer.1.output.dense.weight"
    )
    assert result.missing_keys == [expected]
    assert result.unexpected_keys == []


def test_current_weights_win_over_a_legacy_duplicate():
    source, target = Wrapper(0), Wrapper(1)
    checkpoint = source.state_dict()
    legacy_key = "vit.encoder.layer.0.output.dense.bias"
    if legacy_key in checkpoint:
        pytest.skip("the installed transformers still uses the legacy names")
    checkpoint[legacy_key] = torch.full_like(
        checkpoint["vit.layers.0.mlp.fc2.bias"], 7.0
    )
    result = target.load_state_dict(checkpoint, strict=False)
    assert result.unexpected_keys == [legacy_key]
    assert_same_weights(target, source.state_dict())
    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_state_dict(checkpoint, strict=True)


def test_unknown_and_hybrid_keys_keep_their_original_names():
    target = Wrapper(0)
    if not hasattr(target.vit, "layers"):
        pytest.skip("the installed transformers still uses the legacy names")
    checkpoint = target.state_dict()
    current = "vit.layers.0.attention.q_proj.weight"
    hybrid = "vit.encoder.layer.0.attention.q_proj.weight"
    unknown = "vit.encoder.layer.0.attention.attention.typo.weight"
    out_of_range = "vit.encoder.layer.9.output.dense.weight"
    unknown_suffix = "vit.encoder.layer.0.output.dense.scale"
    checkpoint[hybrid] = checkpoint.pop(current)
    checkpoint[unknown] = checkpoint[hybrid]
    checkpoint[out_of_range] = checkpoint["vit.layers.0.mlp.fc2.weight"]
    checkpoint[unknown_suffix] = checkpoint["vit.layers.0.mlp.fc2.bias"]

    result = target.load_state_dict(checkpoint, strict=False)
    assert result.missing_keys == [current]
    assert set(result.unexpected_keys) == {
        hybrid,
        unknown,
        out_of_range,
        unknown_suffix,
    }
