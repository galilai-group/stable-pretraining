"""Exercise the ShapeNet55 benchmark with a tiny ZIP and mocked HTTP."""

import importlib
import io
import zipfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import requests
import torch

from stable_pretraining.data import download


pytestmark = pytest.mark.unit


@pytest.fixture
def shapenet55(monkeypatch):
    # Benchmarks are repo-local scripts and are not installed with SPT.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    return importlib.import_module("benchmarks.shapenet55.dataset")


@pytest.fixture
def tiny_zip():
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, direction in (("train-object", 1), ("test-object", -1)):
            array = io.BytesIO()
            np.save(array, np.arange(12, dtype=np.float64).reshape(4, 3) * direction)
            archive.writestr(f"ShapeNet55/shapenet_pc/{name}.npy", array.getvalue())
    return payload.getvalue()


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setenv("STABLE_PRETRAINING_DATA_DIR", str(tmp_path))
    connection = Mock()
    downloads = importlib.import_module(download.__module__)
    monkeypatch.setattr(downloads, "Session", Mock(return_value=connection))
    monkeypatch.setattr(
        downloads, "CachedSession", Mock(side_effect=AssertionError("must stream"))
    )
    return connection


def test_extracts_once_and_loads_batches_without_zip(
    shapenet55, session, tmp_path, tiny_zip
):
    bodies = {
        shapenet55._ARCHIVE_URL: tiny_zip,
        f"{shapenet55._SPLIT_URL}/train.txt": b"train-object.npy\n",
        f"{shapenet55._SPLIT_URL}/test.txt": b"test-object.npy\n",
    }

    def get(url, *, stream):
        assert stream is True
        body = bodies[url]
        response = Mock(headers={"content-length": str(len(body))})
        response.iter_content.return_value = [body]
        return response

    session.get.side_effect = get
    train = shapenet55.ShapeNet55()
    archive = tmp_path / "shapenet55/ShapeNet55.zip"
    assert archive.read_bytes() == tiny_zip
    archive.unlink()
    assert len(train) == 1
    torch.testing.assert_close(
        train[0]["points"], torch.arange(12, dtype=torch.float32).reshape(4, 3)
    )
    loader = shapenet55.build_dataloader("test", batch_size=2, num_points=4)
    batch = next(iter(loader))
    assert batch["points"].shape == (1, 4, 3)
    assert batch["points"].device.type == "cpu"
    assert batch["sample_idx"].tolist() == [0]
    assert batch["points"][0, 0, 0] > 0
    torch.testing.assert_close(batch["points"].norm(dim=-1).max(), torch.tensor(1.0))
    assert len(shapenet55.ShapeNet55()) == 1
    assert [call.args[0] for call in session.get.call_args_list] == list(bodies)


@pytest.mark.parametrize(
    "failure, detail",
    [
        ("http", "403 Forbidden"),
        ("connection", "connection failed"),
        ("html", "response that is not a ZIP"),
    ],
)
def test_drive_failure_tells_user_where_to_place_archive(
    shapenet55, session, tmp_path, failure, detail
):
    html = b"<html>Google Drive confirmation</html>"
    response = Mock(headers={"content-length": str(len(html))})
    response.iter_content.return_value = [html]
    if failure == "http":
        response.raise_for_status.side_effect = requests.HTTPError(detail)
    if failure == "connection":
        session.get.side_effect = requests.ConnectionError(detail)
    session.get.return_value = response
    archive = tmp_path / "shapenet55/ShapeNet55.zip"

    with pytest.raises(
        RuntimeError, match="Could not download ShapeNet55 from Google Drive"
    ) as error:
        shapenet55.ShapeNet55()

    assert detail in str(error.value)
    assert shapenet55._INSTRUCTIONS_URL in str(error.value)
    assert str(archive) in str(error.value)
    assert not archive.exists()
    assert {path.name for path in archive.parent.iterdir()} <= {"ShapeNet55.zip.lock"}
