"""Regression tests for Windows Manager compatibility (#503) and pip-less uv env_info (#506)."""

import json
import os
import signal
import subprocess
import sys

import pytest

from stable_pretraining import manager as spt_manager
from stable_pretraining.callbacks import env_info

pytestmark = pytest.mark.unit


def test_print_signal_info_tolerates_missing_posix_signals(monkeypatch):
    """Issue #503: Windows lacks SIGUSR1, SIGUSR2, and SIGCONT."""
    for sig_name in ("SIGUSR1", "SIGUSR2", "SIGCONT"):
        monkeypatch.delattr(signal, sig_name, raising=False)

    # Must not raise AttributeError even when only SIGTERM is present.
    spt_manager.print_signal_info("windows-smoke")


def test_ddp_launch_key_tolerates_missing_getpgid(monkeypatch):
    """Issue #503: Windows os module does not provide os.getpgid."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.delattr(os, "getpgid", raising=False)

    assert spt_manager._ddp_launch_key() == "local-127.0.0.1-29500-nopgid"


def test_sigterm_preempt_handler_noop_when_sigusr2_missing(monkeypatch):
    """Issue #503: SLURM_JOB_ID set on a platform without SIGUSR2 must not crash."""
    monkeypatch.setenv("SLURM_JOB_ID", "99999")
    monkeypatch.delattr(signal, "SIGUSR2", raising=False)
    monkeypatch.setattr(
        spt_manager.submitit.JobEnvironment,
        "_usr_sig",
        staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no submitit"))),
    )

    spt_manager._install_sigterm_preempt_handler()

    # Also verify when submitit returns a POSIX signum (e.g. 12) unsupported by Windows signal module
    monkeypatch.setattr(
        spt_manager.submitit.JobEnvironment,
        "_usr_sig",
        staticmethod(lambda: 9999),
    )
    spt_manager._install_sigterm_preempt_handler()


class _FakeDist:
    def __init__(self, name: str, version: str, direct_url: dict | str | None = None):
        self.metadata = {"Name": name, "Version": version}
        self.version = version
        if isinstance(direct_url, str):
            self._direct_url = direct_url
        else:
            self._direct_url = (
                json.dumps(direct_url) if direct_url is not None else None
            )

    def read_text(self, filename: str):
        if filename == "direct_url.json":
            return self._direct_url
        return None


def test_packages_info_falls_back_to_importlib_metadata_when_pip_absent(monkeypatch):
    """Issue #506: uv venv environments omit pip; metadata fallback preserves PEP 610 provenance."""

    def _raise_no_pip(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=[sys.executable, "-m", "pip", "freeze"],
            output=f"{sys.executable}: No module named pip\n",
        )

    fake_dists = [
        _FakeDist("torch", "2.6.0"),
        _FakeDist(
            "stable-pretraining",
            "0.2.0",
            direct_url={
                "url": "file:///workspace/monorepo",
                "subdirectory": "stable-pretraining",
                "dir_info": {"editable": True},
            },
        ),
        _FakeDist(
            "malformed-pkg",
            "1.0.0",
            direct_url="{not-valid-json",
        ),
        _FakeDist(
            "custom-jepa",
            "0.1.0",
            direct_url={
                "url": "https://github.com/example/custom-jepa.git",
                "vcs_info": {"vcs": "git", "commit_id": "deadbeef1234"},
            },
        ),
        # Duplicate normalized name later on sys.path must be deduplicated
        _FakeDist("stable_pretraining", "0.1.9"),
    ]

    monkeypatch.setattr(env_info.subprocess, "check_output", _raise_no_pip)
    monkeypatch.setattr(
        env_info.importlib.metadata, "distributions", lambda: fake_dists
    )

    info = env_info.EnvironmentDumpCallback()._get_packages_info()
    assert info["total_packages"] == 4
    assert info["key_packages"] == {
        "custom-jepa": "0.1.0",
        "malformed-pkg": "1.0.0",
        "stable-pretraining": "0.2.0",
        "torch": "2.6.0",
    }
    lines = info["pip_freeze"].strip().splitlines()
    assert lines == [
        "custom-jepa @ git+https://github.com/example/custom-jepa.git@deadbeef1234",
        "malformed-pkg==1.0.0",
        "-e file:///workspace/monorepo#subdirectory=stable-pretraining",
        "torch==2.6.0",
    ]


def test_packages_info_preserves_error_on_unrelated_pip_failure(monkeypatch):
    """Unrelated pip CalledProcessError must record failure rather than fabricating metadata versions."""

    def _raise_other_err(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2,
            cmd=[sys.executable, "-m", "pip", "freeze"],
            output=b"ERROR: corrupted wheel cache\n",
        )

    monkeypatch.setattr(env_info.subprocess, "check_output", _raise_other_err)
    info = env_info.EnvironmentDumpCallback()._get_packages_info()
    assert info["total_packages"] == 0
    assert info["key_packages"] == {}
    assert "Error getting pip freeze" in info["pip_freeze"]


def test_live_runtime_package_snapshot_populates_real_distributions():
    """End-to-end unmocked check: works whether the active venv has pip or is a pip-less uv venv."""
    info = env_info.EnvironmentDumpCallback()._get_packages_info()
    assert info["total_packages"] > 5
    norm_keys = {k.lower().replace("_", "-") for k in info["key_packages"]}
    assert "torch" in norm_keys
    assert "pytest" in norm_keys
    assert len(info["pip_freeze"].strip().splitlines()) >= info["total_packages"]
