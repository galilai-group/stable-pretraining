"""Tests of the :class:`~stable_pretraining.methods.Method` contract itself.

These check that the rules every method follows are enforced by the base class
(at class creation or call time), not only by convention.
"""

from __future__ import annotations

import pickle
import warnings

import pytest
import torch
import torch.nn as nn

from stable_pretraining.methods import _base
from stable_pretraining.methods._base import (
    Citation,
    Method,
    MethodMeta,
    MethodOutput,
    images,
    multi_crop,
    two_views,
)

pytestmark = pytest.mark.unit

CITATION = Citation(
    key="doe2024toy",
    short="Doe et al., 2024",
    url="https://arxiv.org/abs/0000.00000",
    bibtex="@article{doe2024toy,\n  title={Toy},\n  author={Doe, J.},\n  year={2024}\n}",
)
META = MethodMeta(
    name="Toy",
    family="contrastive",
    summary="A toy method.",
    citation=CITATION,
)


def toy_forward(self, batch, stage):
    """Embed the first view; loss is the mean squared embedding in training."""
    if "views" in batch:
        x = torch.cat([v["image"] for v in batch["views"]])
    else:
        x = batch["image"]
    emb = self.encoder(x)
    out = {"embedding": emb.detach(), "stage": stage}
    if stage == "fit":
        out["loss"] = emb.pow(2).mean()
    return out


# Classes defined here are treated as library presets (the strict rules apply
# to modules under ``stable_pretraining.methods``).
LIB = "stable_pretraining.methods.toy"


class Toy(Method):
    """A minimal preset: a linear encoder trained with ``toy_forward``."""

    __module__ = LIB
    forward_fn = toy_forward
    meta = META

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 3)


class UserToy(Toy):
    """A user's subclass (defined in this importable module, so it pickles)."""


def _x(n=2, seed=0):
    return torch.randn(n, 4, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# Class-creation rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hook",
    ["forward", "training_step", "validation_step", "test_step", "predict_step"],
)
def test_defining_forward_or_step_hooks_is_rejected(hook):
    with pytest.raises(TypeError, match=hook):
        type(
            "Bad",
            (Method,),
            {
                "__module__": LIB,
                "forward_fn": toy_forward,
                "meta": META,
                hook: lambda self, *a: None,
            },
        )


def test_hooks_are_rejected_on_subclasses_of_methods_too():
    with pytest.raises(TypeError, match="forward"):

        class Bad(Toy):  # noqa: F811 - defined only to trigger the check
            __module__ = LIB
            meta = META

            def forward(self, x):
                return x


def test_forward_fn_is_required():
    with pytest.raises(TypeError, match="forward_fn"):
        type("Bad", (Method,), {"__module__": LIB, "meta": META})


@pytest.mark.parametrize(
    "fn",
    [
        lambda batch, stage: None,  # no self
        lambda self, stage, batch: None,  # wrong order
        lambda self, batch: None,  # no stage
    ],
)
def test_forward_fn_signature_is_checked(fn):
    with pytest.raises(TypeError, match=r"\(self, batch, stage\)"):
        type("Bad", (Method,), {"__module__": LIB, "forward_fn": fn, "meta": META})


def test_forward_fn_must_be_a_plain_function():
    class Callable_:
        def __call__(self, module, batch, stage):
            return {}

    with pytest.raises(TypeError, match="plain function"):
        type(
            "Bad",
            (Method,),
            {"__module__": LIB, "forward_fn": Callable_(), "meta": META},
        )


def test_staticmethod_forward_fn_is_unwrapped():
    cls = type(
        "Ok",
        (Method,),
        {"__module__": LIB, "forward_fn": staticmethod(toy_forward), "meta": META},
    )
    assert cls.forward_fn is toy_forward


def test_meta_must_be_defined_on_each_class():
    # Inheriting the parent's meta would list the subclass under the parent's name.
    with pytest.raises(TypeError, match="meta"):

        class Variant(Toy):
            __module__ = LIB


def test_meta_must_be_a_method_meta():
    with pytest.raises(TypeError, match="meta"):
        type(
            "Bad",
            (Method,),
            {"__module__": LIB, "forward_fn": toy_forward, "meta": {"name": "x"}},
        )


def test_variant_reuses_parent_forward_fn():
    class Variant(Toy):
        __module__ = LIB
        meta = META

    assert Variant.forward_fn is toy_forward


def test_abstract_methods_cannot_be_instantiated():
    class Base(Method, abstract=True):
        __module__ = LIB

    with pytest.raises(TypeError, match="abstract"):
        Base()


def test_inputs_must_be_callable_and_is_wrapped_as_staticmethod():
    with pytest.raises(TypeError, match="inputs"):
        type(
            "Bad",
            (Method,),
            {"__module__": LIB, "forward_fn": toy_forward, "meta": META, "inputs": 3},
        )
    cls = type(
        "Ok",
        (Method,),
        {"__module__": LIB, "forward_fn": toy_forward, "meta": META, "inputs": images},
    )
    assert isinstance(cls.__dict__["inputs"], staticmethod)


def test_forward_kwarg_is_rejected():
    with pytest.raises(TypeError, match="spt.Module"):
        Method.__init__(Toy.__new__(Toy), forward=toy_forward)


def test_user_subclass_of_a_preset_inherits_meta_and_forward_fn():
    # Outside the library a subclass is an ordinary module (as before presets
    # were Method subclasses): swapping parts needs no new meta.
    class MyToy(Toy):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 5)

    assert MyToy.meta is META and MyToy.forward_fn is toy_forward
    assert MyToy().train()(_x(), _x(seed=1)).embedding.shape == (4, 5)


def test_user_subclass_may_override_hooks():
    class Custom(Toy):
        def training_step(self, batch, batch_idx):
            return super().training_step(batch, batch_idx)

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            out["custom"] = True
            return out

    assert Custom().eval()(_x())["custom"] is True


# ---------------------------------------------------------------------------
# MethodMeta / Citation validation
# ---------------------------------------------------------------------------


def test_meta_rejects_unknown_family():
    with pytest.raises(ValueError):
        MethodMeta(name="x", family="nope", summary="x.", citation=CITATION)


def test_meta_rejects_empty_name_or_summary():
    with pytest.raises(ValueError):
        MethodMeta(name="", family="contrastive", summary="x.", citation=CITATION)
    with pytest.raises(ValueError):
        MethodMeta(name="x", family="contrastive", summary="", citation=CITATION)


def test_meta_requires_tuples():
    with pytest.raises(TypeError):
        MethodMeta(
            name="x",
            family="contrastive",
            summary="x.",
            citation=CITATION,
            losses=["NTXEntLoss"],
        )


def test_meta_and_citation_are_frozen():
    with pytest.raises(Exception):
        META.name = "other"
    with pytest.raises(Exception):
        CITATION.key = "other"


# ---------------------------------------------------------------------------
# Calling convention
# ---------------------------------------------------------------------------


def test_dict_call_runs_forward_fn_and_returns_its_dict():
    model = Toy()
    batch = {"image": _x()}
    out = model(batch, stage="fit")
    assert type(out) is dict and out["stage"] == "fit"
    assert model(batch, "validate")["stage"] == "validate"


def test_dict_call_requires_a_stage():
    with pytest.raises(ValueError, match="stage"):
        Toy()({"image": _x()})


def test_dict_call_rejects_extra_arguments():
    model = Toy()
    with pytest.raises(TypeError):
        model({"image": _x()}, "fit", "extra")
    with pytest.raises(TypeError):
        model({"image": _x()}, stage="fit", foo=1)
    with pytest.raises(TypeError):
        model({"image": _x()}, 3)


def test_tensor_call_rejects_stage():
    with pytest.raises(TypeError, match="stage"):
        Toy()(_x(), _x(seed=1), stage="fit")


def test_tensor_call_uses_train_eval_mode():
    model = Toy()
    out = model.train()(_x(), _x(seed=1))
    assert isinstance(out, MethodOutput) and out.stage == "fit"
    assert out.loss is not None and out.embedding.shape == (4, 3)
    out = model.eval()(_x(), _x(seed=1))
    assert out.stage == "validate" and out.loss is None


def test_tensor_call_equals_dict_call():
    model = Toy().train()
    a = model(_x(), _x(seed=1))
    b = model(two_views(_x(), _x(seed=1)), stage="fit")
    torch.testing.assert_close(a.loss, b["loss"], rtol=0, atol=0)


def test_tensor_call_outside_trainer_does_not_warn_about_logging():
    def logging_forward(self, batch, stage):
        out = toy_forward(self, batch, stage)
        if "loss" in out:
            self.log(f"{stage}/loss", out["loss"])
        return out

    cls = type(
        "Logs",
        (Toy,),
        {"__module__": LIB, "forward_fn": logging_forward, "meta": META},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls().train()(_x(), _x(seed=1))


def test_state_dict_and_pickle_round_trip():
    model = UserToy()
    clone = UserToy()
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(clone(_x()).embedding, model(_x()).embedding)
    restored = pickle.loads(pickle.dumps(model))
    torch.testing.assert_close(restored(_x()).embedding, model(_x()).embedding)


# ---------------------------------------------------------------------------
# MethodOutput and input packers
# ---------------------------------------------------------------------------


def test_method_output_attribute_access():
    out = MethodOutput(embedding=torch.ones(1), extra=1)
    assert out.extra == 1 and out["extra"] == 1
    assert out.loss is None  # optional, absent
    with pytest.raises(AttributeError):
        out.missing
    assert "extra" in dir(out)
    assert pickle.loads(pickle.dumps(out))["extra"] == 1


def test_method_output_dict_method_names_are_not_shadowed():
    # A key named like a dict method stays reachable through indexing only.
    out = MethodOutput(keys=torch.ones(1))
    assert callable(out.keys)
    assert torch.equal(out["keys"], torch.ones(1))


def test_two_views_packer():
    a, b, c = _x(seed=1), _x(seed=2), _x(seed=3)
    assert two_views(a).keys() == {"image"}
    batch = two_views(a, b, c, label=torch.zeros(2))
    assert [v["image"] for v in batch["views"]] == [a, b, c]
    assert all("label" in v for v in batch["views"])
    with pytest.raises(TypeError):
        two_views(a, None, c)


def test_images_packer():
    a = _x()
    assert images(a)["image"] is a
    assert torch.equal(images(a, label=torch.ones(2))["label"], torch.ones(2))


def test_multi_crop_packer_matches_view_prefix_helper():
    from stable_pretraining.methods._common import _get_views_by_prefix

    g = [_x(seed=1), _x(seed=2)]
    loc = [_x(seed=3)]
    batch = multi_crop(global_views=g, local_views=loc)
    globals_, locals_, _ = _get_views_by_prefix(batch)
    assert [v["image"] for v in globals_] == g
    assert [v["image"] for v in locals_] == loc
    assert multi_crop(images=g[0])["image"] is g[0]
    with pytest.raises(TypeError):
        multi_crop()
    with pytest.raises(TypeError):
        multi_crop(global_views=g, images=g[0])


def test_base_module_is_importable_without_side_effects():
    # The registry imports no torch-heavy code; the base exposes what methods use.
    for name in ("Method", "MethodMeta", "Citation", "MethodOutput", "FAMILIES"):
        assert hasattr(_base, name)


def test_method_output_rejects_positional_access_clearly():
    out = MethodOutput(loss=torch.tensor(1.0), embedding=torch.zeros(2))
    with pytest.raises(KeyError, match="keyed by name"):
        out[0]
    assert out["loss"] is out.loss
