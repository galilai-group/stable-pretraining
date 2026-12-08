"""Independent label and frozen-probe metric checks."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from timm.models.vision_transformer import VisionTransformer
from torch import nn

pytestmark = pytest.mark.unit
EXAMPLE_PATH = Path(__file__).resolve().parents[3] / "examples" / "levljepa_ade20k.py"
EXAMPLE = runpy.run_path(str(EXAMPLE_PATH))


def test_ade_labels_keep_last_class_and_ignore_both_void_values():
    raw = np.array([[0, 1, 150, 255]], dtype=np.uint8)
    assert EXAMPLE["_labels"](raw).tolist() == [[255, 0, 149, 255]]


def test_ade_labels_reject_non_ade_categories():
    with pytest.raises(ValueError, match="ADE20K labels"):
        EXAMPLE["_labels"](np.array([[151]], dtype=np.uint8))


def test_frozen_probe_scores_perfect_native_mask_and_ignores_void(tmp_path):
    image = tmp_path / "images" / "validation" / "one.jpg"
    mask = tmp_path / "annotations" / "validation" / "one.png"
    image.parent.mkdir(parents=True)
    mask.parent.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(image)
    Image.fromarray(np.array([[1, 2], [0, 255]], dtype=np.uint8)).save(mask)
    data = EXAMPLE["_Masks"](tmp_path, "validation", 2, None)
    head = nn.Conv2d(2, 150, 1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-100)
        head.bias[:2].zero_()
        head.weight[0, 0] = 10
        head.weight[1, 1] = 10
    features = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]]])
    result = EXAMPLE["_metrics"](head, features, data, torch.device("cpu"))
    assert result["miou"] == result["pixel_accuracy"] == 1.0
    assert result["classes_with_union"] == 2
    confusion = torch.tensor(result["confusion"])
    assert confusion.sum() == 2
    assert confusion[0, 0] == confusion[1, 1] == 1


def test_native_probe_writes_to_relative_output(tmp_path, monkeypatch):
    for split in ("training", "validation"):
        image = tmp_path / "ade" / "images" / split / "one.jpg"
        mask = tmp_path / "ade" / "annotations" / split / "one.png"
        image.parent.mkdir(parents=True)
        mask.parent.mkdir(parents=True)
        Image.new("RGB", (12, 10)).save(image)
        Image.new("L", (12, 10), color=1).save(mask)

    run = Path("runs/128k-42-levljepa")
    (tmp_path / run).mkdir(parents=True)
    encoder = VisionTransformer(
        img_size=16, patch_size=8, embed_dim=16, depth=1, num_heads=2, num_classes=0
    )
    state = {f"vision_encoder.{k}": v for k, v in encoder.state_dict().items()}
    torch.save({"state_dict": state}, tmp_path / run / "final.ckpt")

    monkeypatch.setenv("PYTHONPATH", str(EXAMPLE_PATH.parents[1]), prepend=os.pathsep)
    subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_PATH),
            "--data=ade",
            f"--checkpoint={run}/final.ckpt",
            f"--output={run}/ade",
            "--format=native",
            "--image-size=16",
            "--patch-size=8",
            "--width=16",
            "--depth=1",
            "--heads=2",
            "--epochs=1",
            "--workers=0",
            "--device=cpu",
        ],
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
    output = tmp_path / run / "ade"
    result = json.loads((output / "results.json").read_text())
    assert result["steps"] == 1
    assert result["frozen_encoder_sha256"] == EXAMPLE["_state_hash"](encoder)
    assert result["frozen_encoder_unchanged"]
    assert sum(map(sum, result["confusion"])) == 12 * 10
    assert (output / "head.pt").is_file()
