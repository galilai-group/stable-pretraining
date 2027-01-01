"""``vit_hf`` loads state dicts saved before transformers 5.9 renamed the ViT modules."""

import copy

import pytest
import torch
from torch import nn

from stable_pretraining.backbone.utils import remap_vit_adamw_state, vit_hf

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


@pytest.mark.parametrize("with_names", [False, True])
def test_adamw_resume_preserves_moments_and_next_step(with_names):
    model = Wrapper(0)
    params = dict(model.named_parameters())
    order = list(reversed(params))
    source = torch.optim.AdamW([params[name] for name in order], amsgrad=True)
    for i, param in enumerate(model.parameters()):
        param.grad = torch.full_like(param, (i + 1) / 100)
    source.step()
    saved = source.state_dict()
    names = list(to_legacy(dict.fromkeys(order)))
    if with_names:
        saved["param_groups"][0]["param_names"] = names
    target = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(target.parameters())
    aligned = remap_vit_adamw_state(
        target, saved, saved_param_names=None if with_names else iter(names)
    )
    assert saved["param_groups"][0]["params"] == list(range(len(names)))
    optimizer.load_state_dict(copy.deepcopy(aligned))
    for old, new in zip(model.parameters(), target.parameters(), strict=True):
        assert source.state[old].keys() == optimizer.state[new].keys()
        for key, tensor in source.state[old].items():
            assert torch.equal(tensor, optimizer.state[new][key])
        old.grad = torch.ones_like(old)
        new.grad = torch.ones_like(new)
    source.step()
    optimizer.step()
    assert_same_weights(target, model.state_dict())


def test_adamw_second_resume_uses_names_saved_after_migration(tmp_path):
    reference = Wrapper(0)
    params = dict(reference.named_parameters())
    order = list(reversed(params))
    legacy_names = list(to_legacy(dict.fromkeys(order)))
    source = torch.optim.AdamW([params[name] for name in order])

    def step(model, optimizer, number):
        for i, param in enumerate(model.parameters()):
            # Leave one counter behind, then reverse the gradient after reloading.
            if number == 2 and i == 0:
                param.grad = None
            else:
                scale = -1 if number == 3 else 1
                param.grad = torch.full_like(param, scale * (i + 1) / 100)
        optimizer.step()

    step(reference, source, 1)
    first = Wrapper(1)
    first.load_state_dict(to_legacy(reference.state_dict()), strict=True)
    optimizer = torch.optim.AdamW(first.parameters())
    aligned = remap_vit_adamw_state(
        first, source.state_dict(), saved_param_names=legacy_names
    )
    optimizer.load_state_dict(copy.deepcopy(aligned))
    step(reference, source, 2)
    step(first, optimizer, 2)

    # A new checkpoint should carry its own names in the current optimizer order.
    path = tmp_path / "resumed.pt"
    torch.save((first.state_dict(), optimizer.state_dict()), path)
    weights, saved = torch.load(path, weights_only=True)
    assert saved["param_groups"][0]["param_names"] == list(params)
    second = Wrapper(2)
    second.load_state_dict(weights, strict=True)
    with pytest.raises(ValueError, match="Conflicting"):
        remap_vit_adamw_state(second, saved, saved_param_names=legacy_names)
    resumed = torch.optim.AdamW(second.parameters())
    resumed.load_state_dict(remap_vit_adamw_state(second, saved))

    for old, new in zip(reference.parameters(), second.parameters(), strict=True):
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(source.state[old][key], resumed.state[new][key])
    step(reference, source, 3)
    step(second, resumed, 3)
    assert_same_weights(second, reference.state_dict())


def test_adamw_resume_rejects_ambiguous_or_incompatible_state():
    model = Wrapper(0)
    saved = torch.optim.AdamW(model.parameters()).state_dict()
    names = list(dict(model.named_parameters()))
    with pytest.raises(ValueError, match="saved_param_names"):
        remap_vit_adamw_state(model, saved)
    with pytest.raises(ValueError, match="Duplicate"):
        remap_vit_adamw_state(model, saved, saved_param_names=[names[1], *names[1:]])
    with pytest.raises(ValueError, match="match all"):
        remap_vit_adamw_state(model, saved, saved_param_names=["unknown", *names[1:]])
    with pytest.raises(ValueError, match="single"):
        remap_vit_adamw_state(
            model, dict(saved, param_groups=saved["param_groups"] * 2)
        )
    saved["state"][0] = {"exp_avg": torch.ones(3)}
    with pytest.raises(ValueError, match="exp_avg"):
        remap_vit_adamw_state(model, saved, saved_param_names=names)


def test_adamw_resume_rejects_orphan_state_but_allows_unused_parameters():
    model = Wrapper(0)
    names = list(dict(model.named_parameters()))
    source = torch.optim.AdamW(model.parameters())
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    source.step()
    saved = source.state_dict()
    aligned = remap_vit_adamw_state(model, saved, saved_param_names=names)
    target = torch.optim.AdamW(model.parameters())
    target.load_state_dict(aligned)
    assert aligned["state"][0] is not saved["state"][0]
    assert list(target.state) == [first]
    assert torch.equal(target.state[first]["exp_avg"], source.state[first]["exp_avg"])

    saved["param_groups"][0]["params"][0] = len(names)
    with pytest.raises(ValueError, match="outside"):
        remap_vit_adamw_state(model, saved, saved_param_names=names)


def test_adamw_resume_follows_custom_parameters_order():
    class Reversed(nn.Module):
        def parameters(self, recurse=True):
            return reversed(list(super().parameters(recurse)))

    model = Reversed()
    model.left = nn.Parameter(torch.zeros(2))
    model.right = nn.Parameter(torch.zeros(2))
    source = torch.optim.AdamW([model.left, model.right])
    model.left.grad = torch.ones(2)
    model.right.grad = torch.full((2,), 2.0)
    source.step()
    aligned = remap_vit_adamw_state(
        model, source.state_dict(), saved_param_names=["left", "right"]
    )
    target = torch.optim.AdamW(model.parameters())
    target.load_state_dict(aligned)
    for param in model.parameters():
        assert torch.equal(
            target.state[param]["exp_avg"], source.state[param]["exp_avg"]
        )
    assert target.param_groups[0]["param_names"] == ["right", "left"]


def test_adamw_resume_rejects_filtered_target_parameters():
    class Filtered(nn.Linear):
        def parameters(self, recurse=True):
            return iter([self.weight])

    model = Filtered(2, 2)
    saved = torch.optim.AdamW([model.weight, model.bias]).state_dict()
    with pytest.raises(ValueError, match="exactly once"):
        remap_vit_adamw_state(model, saved, saved_param_names=["weight", "bias"])


def test_adamw_resume_rejects_other_optimizers_and_partial_moments():
    model = Wrapper(0).vit
    names = list(dict(model.named_parameters()))
    sgd = torch.optim.SGD(model.parameters(), lr=0.1).state_dict()
    with pytest.raises(ValueError, match="AdamW"):
        remap_vit_adamw_state(model, sgd, saved_param_names=names)
    opt = torch.optim.AdamW(model.parameters(), amsgrad=True)
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    opt.step()
    saved = opt.state_dict()
    del saved["state"][0]["max_exp_avg_sq"]
    with pytest.raises(ValueError, match="max_exp_avg_sq"):
        remap_vit_adamw_state(model, saved, saved_param_names=names)


def test_adamw_resume_bare_vit_validates_names_and_ids():
    model = Wrapper(0).vit
    params = dict(model.named_parameters())
    names = list(to_legacy(params, prefix=""))
    saved = torch.optim.AdamW(model.parameters()).state_dict()
    group = saved["param_groups"][0]
    group["param_names"] = names
    aligned = remap_vit_adamw_state(model, saved)
    assert aligned["param_groups"][0]["param_names"] == list(params)
    with pytest.raises(ValueError, match="Conflicting"):
        remap_vit_adamw_state(model, saved, saved_param_names=reversed(names))
    group["params"][1] = group["params"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        remap_vit_adamw_state(model, saved)


@pytest.mark.parametrize("with_names", [False, True])
def test_adamw_resume_with_online_probe(with_names):
    import stable_pretraining as spt

    prefixes = ("callbacks_modules.", "callbacks_metrics.")

    def make_module(seed):
        module = spt.Module(vit=Wrapper(seed).vit)
        module.register_buffer("example_buffer", torch.zeros(2))
        probe = spt.callbacks.OnlineProbe(
            module,
            name="probe",
            input="embedding",
            target="label",
            probe=nn.Linear(24, 2),
            loss=nn.CrossEntropyLoss(),
            optimizer={"type": "AdamW", "lr": 1e-3, "exclude_bias_norm": False},
        )
        module.configure_model()
        # Exercise the metrics namespace too, including a trainable parameter.
        module.callbacks_metrics["test_metric"] = nn.Linear(2, 2)
        return module, probe

    source, source_probe = make_module(0)
    target, target_probe = make_module(1)
    source_params = dict(source.named_parameters(with_callbacks=False))
    original_order = list(reversed(source_params))
    source_opt = torch.optim.AdamW([source_params[name] for name in original_order])
    probe_opt = source_probe.setup_optimizer(source)
    for i, param in enumerate(source_params.values()):
        param.grad = torch.full_like(param, (i + 1) / 100)
    for param in source_probe.module.parameters():
        param.grad = torch.ones_like(param)
    source_opt.step()
    probe_opt.step()

    # Simulate the legacy state_dict order matching the original optimizer,
    # retaining callbacks and a buffer with a parameter-like shape.
    weights = source.state_dict()
    ordered_weights = {name: weights[name] for name in original_order}
    ordered_weights.update(
        {name: value for name, value in weights.items() if name not in source_params}
    )
    checkpoint = {
        "state_dict": to_legacy(ordered_weights),
        "optimizer_states": [source_opt.state_dict(), probe_opt.state_dict()],
    }
    legacy_names = list(to_legacy(dict.fromkeys(original_order)))
    saved = checkpoint["optimizer_states"][0]
    if with_names:
        saved["param_groups"][0]["param_names"] = legacy_names
    before_ids = list(saved["param_groups"][0]["params"])
    probe_checkpoint = copy.deepcopy(checkpoint["optimizer_states"][1])
    target.load_state_dict(checkpoint["state_dict"], strict=True)

    # Reconstruct only when the old state_dict order is known to match
    # the main optimizer and buffer names are unchanged.
    buffer_names = set(dict(target.named_buffers()))
    names = [
        name
        for name in checkpoint["state_dict"]
        if not name.startswith(prefixes) and name not in buffer_names
    ]
    assert names == legacy_names
    assert any(name.startswith(prefixes[0]) for name, _ in target.named_parameters())
    assert any(name.startswith(prefixes[1]) for name, _ in target.named_parameters())
    aligned = remap_vit_adamw_state(
        target, saved, saved_param_names=None if with_names else names
    )
    assert saved["param_groups"][0]["params"] == before_ids
    assert aligned["param_groups"][0]["param_names"] == list(source_params)
    assert not any(
        name.startswith(prefixes) for name in aligned["param_groups"][0]["param_names"]
    )

    target_opt = torch.optim.AdamW(target.parameters(with_callbacks=False))
    target_opt.load_state_dict(copy.deepcopy(aligned))
    target_probe_opt = target_probe.setup_optimizer(target)
    target_probe_opt.load_state_dict(checkpoint["optimizer_states"][1])

    # The migration must not change the separate probe optimizer checkpoint.
    assert (
        checkpoint["optimizer_states"][1]["param_groups"]
        == probe_checkpoint["param_groups"]
    )
    for key, state in probe_checkpoint["state"].items():
        for field, value in state.items():
            assert torch.equal(
                checkpoint["optimizer_states"][1]["state"][key][field], value
            )

    target_params = dict(target.named_parameters(with_callbacks=False))
    for name, old in source_params.items():
        new = target_params[name]
        for field in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(
                source_opt.state[old][field], target_opt.state[new][field]
            )
        old.grad = torch.full_like(old, -0.013)
        new.grad = torch.full_like(new, -0.013)

    source_opt.step()
    target_opt.step()
    assert_same_weights(target, source.state_dict())
    for old, new in zip(
        source_probe.module.parameters(), target_probe.module.parameters(), strict=True
    ):
        for field in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(
                probe_opt.state[old][field], target_probe_opt.state[new][field]
            )
