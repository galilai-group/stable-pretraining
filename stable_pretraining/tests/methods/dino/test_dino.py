"""DINO-specific tests (the generic ones live in tests/methods/test_contract.py)."""

import pytest

from .smoke import build, make_batch

pytestmark = pytest.mark.unit


def test_temperature_teacher_warmup_alias_sets_the_starting_teacher_temperature():
    model = build().train()
    assert model.temperature_teacher_warmup == model.warmup_temperature_teacher == 0.04
    model.temperature_teacher_warmup = 0.05
    assert model.warmup_temperature_teacher == 0.05
    assert model.temperature_teacher_warmup == 0.05

    # Outside a Trainer the epoch is 0, so forward.dino uses the starting value.
    temperatures = []
    center = model.dino_loss.softmax_center_teacher

    def record(logits, teacher_temp, **kwargs):
        temperatures.append(teacher_temp)
        return center(logits, teacher_temp=teacher_temp, **kwargs)

    model.dino_loss.softmax_center_teacher = record
    model(make_batch("fit"), stage="fit")
    assert temperatures == [0.05]


def test_model_pickled_before_the_reorganisation_keeps_its_settings():
    # Simulate the state of a DINO pickled on the old flat layout: the warmup
    # temperature under its old name, no ``interpolate_pos_encoding``.
    import copy

    model = build()
    state = copy.copy(model.__dict__)
    state["temperature_teacher_warmup"] = state.pop("warmup_temperature_teacher")
    state["temperature_teacher_warmup"] = 0.03
    del state["interpolate_pos_encoding"]
    restored = type(model).__new__(type(model))
    restored.__setstate__(state)
    assert restored.warmup_temperature_teacher == 0.03
    assert restored.temperature_teacher_warmup == 0.03
    assert restored.interpolate_pos_encoding is False
