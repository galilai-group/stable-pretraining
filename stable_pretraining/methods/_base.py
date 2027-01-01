"""Base class and metadata shared by every method in :mod:`stable_pretraining.methods`.

Each method lives in its own folder, ``stable_pretraining/methods/<name>/``, and has
exactly one implementation of its training logic: the *forward function*
``fn(self, batch, stage) -> dict`` in ``<name>/forward.py``. The method class in
``<name>/method.py`` is a thin preset: it builds the components with the paper's
defaults and points :attr:`Method.forward_fn` at the forward function. A method
class cannot define its own ``forward``; this is enforced when the class is created.

The two entry points therefore always run the same code::

    import stable_pretraining as spt

    model = spt.methods.SimCLR()                        # preset with paper defaults
    module = spt.Module(forward=spt.forward.simclr, ...)  # same logic, own components
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

from stable_pretraining.module import Module

__all__ = [
    "FAMILIES",
    "Citation",
    "Method",
    "MethodMeta",
    "MethodOutput",
    "images",
    "multi_crop",
    "trains_when",
    "two_views",
]

#: Method families, in the order they appear in the documentation.
FAMILIES: dict[str, str] = {
    "contrastive": "Contrastive",
    "redundancy_reduction": "Feature Redundancy Reduction",
    "self_distillation": "Self-Distillation and Clustering",
    "masked_modeling": "Masked Image Modeling",
    "language_image": "Language-Image Pretraining",
    "world_model": "World Models",
    "other": "Other",
}

_LIBRARY_PREFIX = "stable_pretraining.methods."

_STEP_METHODS = (
    "forward",
    "training_step",
    "validation_step",
    "test_step",
    "predict_step",
)


@dataclass(frozen=True)
class Citation:
    """Reference to the paper that introduced a method.

    Args:
        key: BibTeX key, unique across the library (used by ``:cite:`` in docs).
        short: Short in-text form, e.g. ``"Chen et al., 2020"``.
        url: Canonical link to the paper (arXiv abstract page when available).
        bibtex: Full BibTeX entry whose key equals ``key``.
    """

    key: str
    short: str
    url: str
    bibtex: str


@dataclass(frozen=True)
class MethodMeta:
    """Catalog information for a method, used to generate docs and indexes.

    Args:
        name: Display name, e.g. ``"SimCLR"`` or ``"λ-JEPA"``.
        family: One of the keys of :data:`FAMILIES`.
        summary: One sentence describing the method, ending with a period.
        citation: The paper that introduced the method, or ``None`` when there is
            no paper (the summary must then say where the method comes from).
        losses: Names of the loss classes the method uses, resolvable through
            :mod:`stable_pretraining.losses`.
        callbacks: Callbacks needed when training through the forward function
            (e.g. ``("TeacherStudentCallback",)``); the class wires them itself.
        notice: File name of third-party license text shipped in the method
            folder (e.g. ``"NOTICE"``), or ``None``.
    """

    name: str
    family: str
    summary: str
    citation: Optional[Citation]
    losses: tuple[str, ...] = ()
    callbacks: tuple[str, ...] = ()
    notice: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(
                f"MethodMeta.family must be one of {sorted(FAMILIES)}, got {self.family!r}"
            )
        if not self.name or not self.summary:
            raise ValueError("MethodMeta.name and MethodMeta.summary must be non-empty")
        if not isinstance(self.losses, tuple) or not isinstance(self.callbacks, tuple):
            raise TypeError("MethodMeta.losses and MethodMeta.callbacks must be tuples")


class MethodOutput(dict):
    """Result of calling a method class on tensors.

    A ``dict`` (the forward function's output) whose keys are also readable as
    attributes. ``loss`` and ``embedding`` read as ``None`` when the forward
    function did not produce them (e.g. no loss outside training); any other
    missing attribute raises ``AttributeError``.
    """

    _OPTIONAL = ("loss", "embedding")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)) and not isinstance(key, bool):
            # The per-method ``*Output`` classes before the method-folder
            # reorganisation were ``transformers.ModelOutput``s, which allowed
            # positional access; the field at a position is ambiguous now.
            raise KeyError(
                f"{type(self).__name__} is keyed by name, not position: use e.g. "
                f"out.loss or out['embedding'] (available: {sorted(self)})"
            )
        return super().__getitem__(key)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            if name in MethodOutput._OPTIONAL:
                return None
            raise AttributeError(
                f"{type(self).__name__} has no field {name!r}; available: {sorted(self)}"
            ) from None

    def __dir__(self):
        return sorted(set(super().__dir__()) | {k for k in self if isinstance(k, str)})


def trains_when(predicate: Callable[..., bool]) -> Callable:
    """Mark an ``inputs`` packer with the calls that carry what training needs.

    ``predicate`` takes the same arguments as the packer. A tensor call for which
    it returns False (e.g. a single view given to a two-view method) only embeds:
    it runs the forward function with stage ``"validate"`` even in train mode,
    so it computes no loss and updates no queue or memory bank. Packers without
    a predicate always train in train mode (e.g. masked image modeling, which
    trains on one image batch).
    """

    def mark(packer: Callable) -> Callable:
        packer.trains_when = predicate
        return packer

    return mark


@trains_when(lambda view1, view2=None, *more_views, label=None: view2 is not None)
def two_views(view1, view2=None, *more_views, label=None) -> dict:
    """Pack tensors for a joint-embedding method into a batch dict.

    ``model(view1)`` gives ``{"image": view1}`` (one view, embedding only);
    ``model(view1, view2, ...)`` gives ``{"views": [{"image": v}, ...]}``.
    """
    if view2 is None:
        if more_views:
            raise TypeError("view2 is None but further views were given")
        batch = {"image": view1}
        if label is not None:
            batch["label"] = label
        return batch
    views = [{"image": v} for v in (view1, view2, *more_views)]
    if label is not None:
        for v in views:
            v["label"] = label
    return {"views": views}


def images(images, label=None) -> dict:
    """Pack a single image batch (masked-modeling methods) into a batch dict."""
    batch = {"image": images}
    if label is not None:
        batch["label"] = label
    return batch


def multi_crop(global_views=None, local_views=None, images=None) -> dict:
    """Pack multi-crop inputs into named views ``global_<i>`` / ``local_<i>``.

    With only ``images`` the batch is a single view (evaluation).
    """
    if images is not None:
        if global_views or local_views:
            raise TypeError("pass either images or global/local views, not both")
        return {"image": images}
    if not global_views:
        raise TypeError("multi-crop input needs global_views (or images)")
    views = {f"global_{i}": {"image": v} for i, v in enumerate(global_views)}
    views.update({f"local_{i}": {"image": v} for i, v in enumerate(local_views or ())})
    return {"views": views}


def _check_forward_fn(cls: type, fn: Any) -> None:
    if not inspect.isfunction(fn):
        raise TypeError(
            f"{cls.__name__}.forward_fn must be a plain function "
            f"fn(self, batch, stage), got {type(fn).__name__}"
        )
    params = list(inspect.signature(fn).parameters)
    if params[:3] != ["self", "batch", "stage"]:
        raise TypeError(
            f"{cls.__name__}.forward_fn={fn.__qualname__} must take "
            f"(self, batch, stage), got ({', '.join(params)})"
        )


class Method(Module):
    """Base class of every method preset.

    A concrete subclass sets three class attributes and builds its components in
    ``__init__``:

    - ``forward_fn``: the method's forward function ``fn(self, batch, stage) -> dict``
      (the only implementation of the method's logic);
    - ``meta``: a :class:`MethodMeta`;
    - ``inputs`` (optional): packs tensors given to ``model(...)`` into the batch
      dict ``forward_fn`` expects. Defaults to :func:`two_views`.

    Subclasses may not define ``forward`` or the ``*_step`` hooks; this is checked
    when the class is created. Calling the model:

    - ``model(batch, stage="fit")`` (or ``model(batch, "fit")``) runs
      ``forward_fn(self, batch, stage)`` and returns its dict — this is what
      :class:`~stable_pretraining.Module` and the callbacks use;
    - ``model(*tensors)`` packs the tensors with ``inputs`` and runs the forward
      function with stage ``"fit"`` in train mode or ``"validate"`` in eval mode,
      returning a :class:`MethodOutput`. A call that does not carry what training
      needs (see :func:`trains_when`, e.g. ``model(images)`` for a two-view
      method) runs ``"validate"`` in both modes: it only embeds.
    """

    forward_fn: ClassVar[Callable]
    meta: ClassVar[MethodMeta]
    inputs: ClassVar[Callable[..., dict]] = staticmethod(two_views)

    def __init_subclass__(cls, abstract: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        # The rules below define the library's method presets. A user's own
        # subclass of a preset (e.g. to swap a head) is an ordinary module: it
        # inherits ``meta`` and ``forward_fn`` and may override anything.
        library = cls.__module__.startswith(_LIBRARY_PREFIX)
        for name in _STEP_METHODS if library else ():
            if name in cls.__dict__:
                raise TypeError(
                    f"{cls.__name__} must not define {name}(); a method's logic lives "
                    f"only in its forward function (set forward_fn instead)"
                )
        cls._abstract_method = abstract
        if abstract:
            return
        fn = cls.__dict__.get("forward_fn", getattr(cls, "forward_fn", None))
        if fn is None:
            raise TypeError(f"{cls.__name__} must set forward_fn")
        if isinstance(fn, staticmethod):
            fn = fn.__func__
            cls.forward_fn = fn
        _check_forward_fn(cls, fn)
        meta = cls.__dict__.get("meta") if library else getattr(cls, "meta", None)
        if not isinstance(meta, MethodMeta):
            raise TypeError(
                f"{cls.__name__} must define its own meta = MethodMeta(...)"
            )
        inputs = cls.__dict__.get("inputs", None)
        if inputs is not None and not isinstance(inputs, staticmethod):
            if not callable(inputs):
                raise TypeError(f"{cls.__name__}.inputs must be callable")
            cls.inputs = staticmethod(inputs)

    def __init__(self, *args, **kwargs):
        if type(self).__dict__.get("_abstract_method", False):
            raise TypeError(f"{type(self).__name__} is abstract")
        if "forward" in kwargs:
            raise TypeError(
                f"{type(self).__name__} runs {type(self).forward_fn.__qualname__}; "
                "use spt.Module(forward=...) to train a different forward function"
            )
        super().__init__(*args, **kwargs)

    def forward(self, *args, stage: Optional[str] = None, **kwargs):
        """Run the method's forward function (see the class docstring)."""
        fn = type(self).forward_fn
        if args and isinstance(args[0], dict):
            batch, rest = args[0], args[1:]
            if kwargs:
                raise TypeError(
                    f"unexpected keyword arguments with a batch dict: {sorted(kwargs)}"
                )
            if rest:
                if len(rest) == 1 and isinstance(rest[0], str) and stage is None:
                    stage = rest[0]
                else:
                    raise TypeError(
                        "a batch dict call takes only the stage: model(batch, stage='fit')"
                    )
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return fn(self, batch, stage)
        if stage is not None:
            raise TypeError(
                "stage= is only used with a batch dict; tensor calls take the stage "
                "from the train/eval mode"
            )
        packer = type(self).inputs
        batch = packer(*args, **kwargs)
        predicate = getattr(packer, "trains_when", None)
        trains = predicate is None or predicate(*args, **kwargs)
        stage = "fit" if self.training and trains else "validate"
        with warnings.catch_warnings():
            if self._trainer is None:
                # Outside a Trainer, the forward function's ``self.log`` calls
                # are no-ops; silence Lightning's warning about them.
                warnings.filterwarnings(
                    "ignore",
                    message=r".*self\.log\(\)` but the `self\.trainer` reference",
                )
            if self.training and not trains:
                # Embed-only call in train mode: the forward function must not
                # train (some check ``self.training``), while the submodules keep
                # their train-mode behaviour (e.g. BatchNorm statistics).
                self.training = False
                try:
                    return MethodOutput(fn(self, batch, stage))
                finally:
                    self.training = True
            return MethodOutput(fn(self, batch, stage))
