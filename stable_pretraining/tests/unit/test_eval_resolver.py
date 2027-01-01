"""Importing the package must not fail or override a host's ``eval`` resolver."""

import subprocess
import sys

import pytest

# The resolver registry is global to the process, so each case uses a new one.
HOST_RESOLVER = """
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", lambda s: "host")
import stable_pretraining
assert OmegaConf.create({"a": "${eval:1+1}"}).a == "host"
"""
NO_HOST_RESOLVER = """
import importlib
from omegaconf import OmegaConf
import stable_pretraining
importlib.reload(stable_pretraining)
assert OmegaConf.create({"a": "${eval:1+1}"}).a == 2
"""


@pytest.mark.unit
@pytest.mark.parametrize("code", [HOST_RESOLVER, NO_HOST_RESOLVER])
def test_import_with_existing_eval_resolver(code):
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
