"""Views go through the backbone as one batch only when the result cannot change."""

import pytest
import timm
import torch

import stable_pretraining as spt
from stable_pretraining.backbone.utils import TeacherStudentWrapper
from stable_pretraining.methods._common import _embed_views

pytestmark = pytest.mark.unit


class Custom(torch.nn.Module):
    """A layer that mixes the images of a batch."""

    def forward(self, x):
        return x - x.mean(0)


def calls(module):
    """Record the batch sizes that ``module.forward`` receives."""
    seen, forward = [], module.forward
    module.forward = lambda x: (seen.append(len(x)), forward(x))[1]
    return seen


@pytest.fixture
def vit():
    torch.manual_seed(0)
    return timm.create_model("vit_tiny_patch16_224", depth=2, num_classes=0)


def test_vit_is_called_once_with_the_same_result_and_gradients(vit):
    views = [torch.randn(3, 3, 224, 224) for _ in range(2)]
    expected = [vit(v) for v in views]
    sum(e.square().sum() for e in expected).backward()
    grads = [p.grad.clone() for p in vit.parameters()]
    vit.zero_grad()
    seen = calls(vit)
    out = _embed_views(vit, views)
    assert seen == [6]
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)
    sum(e.square().sum() for e in out).backward()
    torch.testing.assert_close(
        [p.grad for p in vit.parameters()], grads, atol=1e-3, rtol=1e-3
    )


def test_views_of_other_sizes_are_grouped():
    model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    seen = calls(model)
    views = [torch.randn(4, 3, s, s) for s in (32, 32, 16, 16, 16)]
    out = _embed_views(model, views)
    assert seen == [8, 12]
    torch.testing.assert_close(out, [v.mean((2, 3)) for v in views])


def test_teacher_and_student_methods(vit):
    wrapper = TeacherStudentWrapper(vit)
    views = [torch.randn(2, 3, 224, 224) for _ in range(2)]
    for method in (wrapper.forward_student, wrapper.forward_teacher):
        out = _embed_views(method, views)
        torch.testing.assert_close(
            out, [method(v) for v in views], atol=1e-5, rtol=1e-4
        )


@pytest.mark.parametrize("kind", ["batchnorm", "custom", "hook", "off"])
def test_one_call_per_view_when_the_result_could_change(monkeypatch, kind):
    layer = {"batchnorm": torch.nn.BatchNorm1d(4), "custom": Custom()}.get(
        kind, torch.nn.Linear(4, 4)
    )
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), layer)
    if kind == "hook":
        layer.register_forward_hook(lambda *_: None)
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", kind != "off")
    seen = calls(model)
    _embed_views(model, [torch.randn(5, 4), torch.randn(5, 4)])
    assert seen == [5, 5]


def test_other_outputs_than_one_tensor_are_returned_per_view():
    model = torch.nn.LSTM(4, 4)  # returns a tuple
    views = [torch.randn(5, 2, 4), torch.randn(5, 2, 4)]
    for _ in range(2):
        out = _embed_views(model, views)
        assert [len(o) for o in out] == [2, 2]
        torch.testing.assert_close(out[1][0], model(views[1])[0])


def test_fast_logging_gives_the_same_values():
    from lightning.pytorch.trainer.connectors.logger_connector import result

    spt.Module  # noqa: B018 - installs the patch
    assert result._ResultMetric.to._spt_fast
    logs = {}
    for name, to in (
        ("fast", result._ResultMetric.to),
        ("original", result._ResultMetric.to.__wrapped__),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(result._ResultMetric, "to", to)
            results = result._ResultCollection(training=True)
            for i in range(4):
                value = torch.tensor(float(i))
                for fx in (torch.mean, torch.max):
                    key = f"x_{fx.__name__}"
                    results.log(
                        "f", key, value, True, True, True, True, fx, batch_size=2
                    )
            logs[name] = [results.metrics(on_step)["log"] for on_step in (True, False)]
    assert logs["fast"] == logs["original"]
    assert logs["fast"][1]["x_mean_epoch"] == 1.5
