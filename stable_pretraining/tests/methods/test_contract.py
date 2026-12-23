"""Contract every method folder must satisfy.

Runs over every package discovered in ``stable_pretraining/methods``. A new method
only has to add its folder (and ``tests/methods/<name>/smoke.py``); these tests
then check it is wired the same way as every other method.
"""

from __future__ import annotations

import ast
import copy
import sys
import importlib
import inspect
import re
from pathlib import Path

import pytest
import torch

import stable_pretraining as spt
from stable_pretraining import forward as spt_forward
from stable_pretraining import losses as spt_losses
from stable_pretraining.methods import _registry
from stable_pretraining.methods._base import FAMILIES, Method, MethodMeta, MethodOutput

pytestmark = pytest.mark.unit

PACKAGES = _registry.package_names()
TESTS_DIR = Path(__file__).resolve().parent
ALLOWED_SUBMODULES = {"forward", "method", "loss", "callbacks", "modules", "meta"}
_BIBTEX_KEY = re.compile(r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,", re.S)


def _method_classes(package: str) -> list[type]:
    module = _registry.import_package(package)
    sources = _registry.export_sources(package)
    return [
        getattr(module, n)
        for n, src in sources.items()
        if src == "method"
        and isinstance(getattr(module, n), type)
        and issubclass(getattr(module, n), Method)
    ]


def _smoke(package: str):
    try:
        return importlib.import_module(
            f"stable_pretraining.tests.methods.{package}.smoke"
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - reported by the test
        pytest.fail(
            f"methods/{package} has no tests/methods/{package}/smoke.py "
            f"(needed by the contract tests): {exc}"
        )


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def test_packages_found():
    assert PACKAGES, "no method packages discovered"


def test_every_method_folder_is_discovered():
    # A folder under methods/ without meta.py or __init__.py would silently
    # escape the registry, the generated docs and every contract test here.
    root = Path(_registry.__file__).parent
    folders = sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and any(p.glob("*.py"))
    )
    missing = [f for f in folders if f not in PACKAGES]
    assert not missing, (
        f"method folders not discovered (need __init__.py + meta.py): {missing}"
    )


def test_every_method_class_lives_in_a_registered_package():
    import stable_pretraining.methods as methods_pkg

    for package in PACKAGES:
        _registry.import_package(package)
    stack, seen = list(methods_pkg.Method.__subclasses__()), set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if getattr(cls, "_abstract_method", False):
            continue
        if (
            not cls.__module__.startswith("stable_pretraining.methods.")
            or cls.__module__ not in sys.modules
        ):
            continue  # user subclasses, or test classes claiming a library module
        package = cls.__module__.split(".")[2]
        assert package in PACKAGES, f"{cls.__qualname__} is in unregistered {package}"
        assert cls.__name__ in _registry.method_class_names(), cls.__qualname__
    tests = Path(__file__).parent
    no_tests = [p for p in PACKAGES if not (tests / p / "smoke.py").exists()]
    assert not no_tests, (
        f"method packages without tests/methods/<name>/smoke.py: {no_tests}"
    )


def test_public_names_unique_and_not_shadowing_core():
    index = _registry.export_index()  # raises on duplicates across packages
    core_forward = {n for n in vars(spt_forward) if not n.startswith("_")}
    for name, package in index.items():
        source = _registry.export_sources(package)[name]
        if source == "forward":
            obj = getattr(_registry.import_package(package), name)
            assert getattr(spt_forward, name) is obj, name
            assert name not in core_forward or vars(spt_forward)[name] is obj, name


@pytest.mark.parametrize("package", PACKAGES)
def test_package_layout(package):
    root = _registry.METHODS_DIR / package
    sources = _registry.export_sources(package)
    assert set(sources.values()) <= ALLOWED_SUBMODULES, sources
    if (root / "forward.py").is_file():
        assert "forward" in sources.values(), (
            "forward.py must export its forward function"
        )
    else:
        # A variant reusing another method's forward function (e.g. RINCE runs
        # forward.simclr with a different loss) has no forward.py of its own.
        (cls,) = _method_classes(package)
        assert cls.forward_fn.__module__ != f"{_registry.PACKAGE}.{package}.forward"
    assert (root / "method.py").is_file(), "every method has method.py"
    assert (root / "meta.py").is_file(), "every method has meta.py"
    module = _registry.import_package(package)
    for name in sources:
        assert hasattr(module, name), f"{package}.__all__ names a missing {name!r}"
    # Re-exported where users look for them.
    for name, src in sources.items():
        obj = getattr(module, name)
        if src == "forward":
            assert getattr(spt_forward, name) is obj
        elif src == "loss":
            assert getattr(spt_losses, name) is obj
        elif src == "method" and isinstance(obj, type) and issubclass(obj, Method):
            assert _registry.method_class_names()[name] == package
            assert getattr(spt, name) is obj
            assert getattr(spt.methods, name) is obj
            assert name in spt.__all__ and name in spt.methods.__all__


@pytest.mark.parametrize("package", PACKAGES)
def test_meta(package):
    meta_module = importlib.import_module(f"stable_pretraining.methods.{package}.meta")
    meta = meta_module.META
    assert isinstance(meta, MethodMeta)
    assert meta.family in FAMILIES
    assert meta.summary.endswith("."), "summary is one sentence ending with a period"
    if meta.citation is not None:
        c = meta.citation
        match = _BIBTEX_KEY.match(c.bibtex)
        assert match, "citation.bibtex must be a BibTeX entry"
        assert match.group(1) == c.key, "bibtex key must equal citation.key"
        assert c.url.startswith("https://"), c.url
        assert re.search(r"\b(19|20)\d\d\b", c.short), c.short
    for loss in meta.losses:
        assert hasattr(spt_losses, loss), f"meta.losses names unknown loss {loss!r}"
    if meta.notice is not None:
        assert (_registry.METHODS_DIR / package / meta.notice).is_file()


def test_citation_keys_unique():
    keys = {}
    for package in PACKAGES:
        meta = importlib.import_module(
            f"stable_pretraining.methods.{package}.meta"
        ).META
        if meta.citation is not None:
            other = keys.setdefault(meta.citation.key, package)
            assert other == package, (
                f"citation key {meta.citation.key!r} used by {other} and {package}"
            )


@pytest.mark.parametrize("package", PACKAGES)
def test_method_class(package):
    classes = _method_classes(package)
    assert len(classes) == 1, f"expected one Method subclass, got {classes}"
    cls = classes[0]
    meta = importlib.import_module(f"stable_pretraining.methods.{package}.meta").META
    assert cls.meta is meta
    for hook in (
        "forward",
        "training_step",
        "validation_step",
        "test_step",
        "predict_step",
    ):
        assert hook not in cls.__dict__, hook
    fn = cls.forward_fn
    assert inspect.isfunction(fn)
    assert list(inspect.signature(fn).parameters)[:3] == ["self", "batch", "stage"]
    # The forward function is a public forward function of some method folder.
    assert getattr(spt_forward, fn.__name__) is fn
    assert "optim" not in inspect.signature(cls.__init__).parameters, (
        "the default optimizer is set as self.optim, not a constructor argument"
    )
    doc = inspect.getdoc(cls) or ""
    assert doc, "method class needs a docstring"
    if meta.citation is not None:
        assert f":cite:`{meta.citation.key}`" in (doc + (inspect.getdoc(fn) or "")), (
            "class or forward docstring must cite the paper with :cite:`<key>`"
        )


@pytest.mark.parametrize("package", PACKAGES)
def test_no_logic_imports_from_other_method_folders(package):
    """A method folder may import another folder's public API, never its privates."""
    root = _registry.METHODS_DIR / package
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if node.level == 0 and mod.startswith("stable_pretraining.methods."):
                    other = mod.split(".")[2]
                    if other != package and not other.startswith("_"):
                        for alias in node.names:
                            assert not alias.name.startswith("_"), (
                                f"{path.name} imports private {alias.name} from {mod}"
                            )


# ---------------------------------------------------------------------------
# Behavioural checks on a tiny CPU instance (built by tests/methods/<pkg>/smoke.py)
# ---------------------------------------------------------------------------


def _loss(out):
    loss = out["loss"]
    assert isinstance(loss, torch.Tensor) and loss.ndim == 0, loss
    assert torch.isfinite(loss), loss
    return loss


def _assert_same(a, b):
    assert set(a) == set(b), (sorted(a), sorted(b))
    for key in a:
        if isinstance(a[key], torch.Tensor):
            torch.testing.assert_close(a[key], b[key], rtol=1e-6, atol=1e-6, msg=key)


def _run(model, batch, stage, seed=0):
    torch.manual_seed(seed)
    return model(copy.copy(batch), stage=stage)


@pytest.mark.parametrize("package", PACKAGES)
def test_smoke_train_eval(package):
    smoke = _smoke(package)
    model = smoke.build()
    assert isinstance(model, Method)
    model.train()
    out = _run(copy.deepcopy(model), smoke.make_batch("fit"), "fit")
    assert isinstance(out, dict) and not isinstance(out, MethodOutput)
    loss = _loss(out)
    loss.backward()
    model.eval()
    with torch.no_grad():
        out = _run(model, smoke.make_batch("validate"), "validate")
    assert isinstance(out, dict)
    assert "embedding" in out, "validation must return an embedding for probes"


@pytest.mark.parametrize("package", PACKAGES)
def test_gradients_reach_parameters(package):
    smoke = _smoke(package)
    model = smoke.build().train()
    out = _run(model, smoke.make_batch("fit"), "fit")
    _loss(out).backward()
    grads = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("package", PACKAGES)
def test_batch_dict_needs_stage(package):
    smoke = _smoke(package)
    model = smoke.build()
    batch = smoke.make_batch("fit")
    with pytest.raises(ValueError, match="needs a stage"):
        model(batch)
    with pytest.raises(TypeError):
        model(batch, stage="fit", extra=1)


@pytest.mark.parametrize("package", PACKAGES)
def test_positional_stage_equals_keyword(package):
    smoke = _smoke(package)
    model = smoke.build().train()
    batch = smoke.make_batch("fit")
    a = copy.deepcopy(model)
    torch.manual_seed(0)
    out_kw = a(copy.copy(batch), stage="fit")
    b = copy.deepcopy(model)
    torch.manual_seed(0)
    out_pos = b(copy.copy(batch), "fit")
    _assert_same(out_kw, out_pos)


@pytest.mark.parametrize("package", PACKAGES)
def test_class_equals_module_with_forward_fn(package):
    """The preset and spt.Module(forward=forward_fn, same parts) run the same code."""
    smoke = _smoke(package)
    model = smoke.build().train()
    batch = smoke.make_batch("fit")
    reference = copy.deepcopy(model)
    torch.manual_seed(0)
    expected = reference(copy.copy(batch), stage="fit")

    clone = copy.deepcopy(model)
    parts = {k: v for k, v in vars(clone).items() if not k.startswith("_")}
    parts.update(dict(clone.named_children()))
    for k in (
        "training",
        "hparams",
        "metrics",
        "callbacks_modules",
        "callbacks_metrics",
    ):
        parts.pop(k, None)
    module = spt.Module(forward=type(model).forward_fn, **parts)
    # Parameters and buffers held directly by the method (e.g. ``logit_scale``).
    for name, param in clone.named_parameters(recurse=False):
        module.register_parameter(name, param)
    for name, buf in clone.named_buffers(recurse=False):
        module.register_buffer(name, buf)
    # State a preset keeps in callbacks_modules (e.g. DenseCL's key queues).
    module.callbacks_modules.update(clone.callbacks_modules)
    module.load_state_dict(clone.state_dict())
    # Parts a preset exposes as properties (e.g. COSTAR's ``encoder``, the
    # student of its ``backbone``) are plain attributes of the composable module.
    for cls in type(clone).__mro__[: type(clone).__mro__.index(Method)]:
        for name, attr in vars(cls).items():
            if isinstance(attr, property):
                value = getattr(clone, name)
                if isinstance(value, torch.nn.Module):
                    setattr(module, name, value)
    module.train()
    torch.manual_seed(0)
    got = module(copy.copy(batch), stage="fit")
    _assert_same(expected, got)


@pytest.mark.parametrize("package", PACKAGES)
def test_tensor_call_equals_batch_dict(package):
    smoke = _smoke(package)
    tensor_args = getattr(smoke, "tensor_inputs", None)
    if tensor_args is None:
        pytest.skip(f"{package} has no tensor-call form")
    model = smoke.build().train()
    args, kwargs = tensor_args()
    predicate = getattr(type(model).inputs, "trains_when", None)
    assert predicate is None or predicate(*args, **kwargs), (
        "smoke.tensor_inputs() must be a training call for the packer's trains_when"
    )
    batch = type(model).inputs(*args, **kwargs)
    a = copy.deepcopy(model)
    torch.manual_seed(0)
    expected = a(copy.copy(batch), stage="fit")
    b = copy.deepcopy(model)
    torch.manual_seed(0)
    got = b(*args, **kwargs)
    assert isinstance(got, MethodOutput)
    _assert_same(expected, dict(got))
    assert got.loss is got["loss"]


_RUNNING_STATS = ("running_mean", "running_var", "num_batches_tracked")


@pytest.mark.parametrize("package", PACKAGES)
def test_single_input_tensor_call_only_embeds(package):
    """``model(x)`` on a multi-input method embeds, even in train mode.

    Uses ``smoke.single_tensor_input()`` when defined, else the first argument
    of ``smoke.tensor_inputs()``.

    When the packer declares ``trains_when`` and a call does not satisfy it (e.g.
    one view for a two-view method), the call must compute no loss and change no
    state other than normalisation statistics: no queue, memory bank, prototype
    or step-counter update.
    """
    smoke = _smoke(package)
    tensor_args = getattr(smoke, "tensor_inputs", None)
    if tensor_args is None:
        pytest.skip(f"{package} has no tensor-call form")
    model = smoke.build().train()
    packer = type(model).inputs
    predicate = getattr(packer, "trains_when", None)
    if hasattr(smoke, "single_tensor_input"):
        # For packers whose single input is not the first training argument.
        args, kwargs = smoke.single_tensor_input()
    else:
        args, kwargs = tensor_args()
        args = args[:1]
    if predicate is None or predicate(*args, **kwargs):
        pytest.skip(f"{package}: a single input is a training call")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    modes = [m.training for m in model.modules()]
    with torch.no_grad():
        out = model(*args, **kwargs)
    assert isinstance(out, MethodOutput)
    assert out.loss is None or float(out.loss.detach().abs().sum()) == 0.0
    assert out.embedding is not None
    assert [m.training for m in model.modules()] == modes, "train/eval modes changed"
    after = model.state_dict()
    changed = [
        k
        for k, v in before.items()
        if not k.endswith(_RUNNING_STATS)
        and (after[k].shape != v.shape or not torch.equal(after[k], v))
    ]
    assert not changed, f"an embed-only call changed state: {changed}"


@pytest.mark.parametrize("package", PACKAGES)
def test_state_dict_round_trip(package):
    smoke = _smoke(package)
    model = smoke.build().eval()
    batch = smoke.make_batch("validate")
    with torch.no_grad():
        torch.manual_seed(0)
        expected = model(copy.copy(batch), stage="validate")
    torch.manual_seed(1)
    fresh = smoke.build().eval()
    fresh.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.manual_seed(0)
        got = fresh(copy.copy(batch), stage="validate")
    _assert_same(expected, got)
