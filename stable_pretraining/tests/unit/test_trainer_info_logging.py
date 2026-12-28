"""Logged tables contain real newlines and no ANSI codes outside a TTY."""

import io
import re
import sys
from types import SimpleNamespace

import pytest
import torch
from loguru import logger
from torch import nn

from stable_pretraining.callbacks.trainer_info import LoggingCallback, ModuleSummary

pytestmark = pytest.mark.unit

# The sink prefixes each record, so this only matches a table on its own line.
_TABLE_ON_NEW_LINE = re.compile(r"PREFIX:\n\+-+\+")


class _FakeStdout(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self._tty = tty

    def isatty(self):
        return self._tty


def _metrics_trainer():
    return SimpleNamespace(
        callback_metrics={
            "fit/loss": torch.tensor(0.5),
            "val/acc": torch.tensor(0.75),
        }
    )


@pytest.fixture
def captured_log():
    """Collect formatted log records in a non-TTY sink."""
    sink = io.StringIO()
    handler_id = logger.add(sink, format="PREFIX:{message}", colorize=False)
    yield sink
    logger.remove(handler_id)


def test_tables_have_no_escapes_when_not_a_tty(monkeypatch, captured_log):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=False))

    ModuleSummary().setup(None, nn.Sequential(nn.Linear(4, 2)), "fit")
    summary = captured_log.getvalue()
    LoggingCallback().on_validation_end(_metrics_trainer(), None)
    metrics = captured_log.getvalue()[len(summary) :]

    assert _TABLE_ON_NEW_LINE.search(summary)
    assert _TABLE_ON_NEW_LINE.search(metrics)
    assert "fit/loss" in metrics
    assert "0.5" in metrics
    assert "\x1b" not in summary + metrics


def test_metric_table_colored_on_tty(monkeypatch, captured_log):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=True))

    LoggingCallback().on_validation_end(_metrics_trainer(), None)

    assert "\x1b[0;34;40mfit/loss\x1b[0m" in captured_log.getvalue()


def test_empty_no_color_keeps_colors_on_tty(monkeypatch, captured_log):
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=True))

    LoggingCallback().on_validation_end(_metrics_trainer(), None)

    assert "\x1b[0;34;40mfit/loss\x1b[0m" in captured_log.getvalue()


def test_no_color_disables_colors_on_tty(monkeypatch, captured_log):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(sys, "stdout", _FakeStdout(tty=True))

    LoggingCallback().on_validation_end(_metrics_trainer(), None)

    text = captured_log.getvalue()
    assert "fit/loss" in text
    assert "\x1b" not in text


def _closed_stream():
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.mark.parametrize(
    "stdout", [SimpleNamespace(), _closed_stream()], ids=["no-isatty", "closed"]
)
def test_unusable_stdout_gives_plain_table(monkeypatch, captured_log, stdout):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", stdout)

    LoggingCallback().on_validation_end(_metrics_trainer(), None)

    text = captured_log.getvalue()
    assert "fit/loss" in text
    assert "\x1b" not in text
