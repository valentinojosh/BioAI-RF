"""Input guards for the definitive training launcher."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from bioai_rf import research_preflight as preflight
from bioai_rf.config import load_config


def test_configuration_fingerprints_and_methodology(tmp_path):
    repo = tmp_path / "Workspace with spaces"
    config_path = repo / preflight.CONFIG_PATH
    config_path.parent.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / preflight.CONFIG_PATH
    config_path.write_bytes(source.read_bytes())
    config = load_config(config_path)
    identity = preflight.configuration_identity(repo, config, config_path)
    assert identity["path"] == preflight.CONFIG_PATH.as_posix()
    assert len(identity["sha256"]) == len(identity["resolved_sha256"]) == 64

    config_path.write_text(source.read_text(encoding="utf-8") + "\n# Equivalent\n")
    equivalent = preflight.configuration_identity(repo, config, config_path)
    assert equivalent["sha256"] != identity["sha256"]
    assert equivalent["resolved_sha256"] == identity["resolved_sha256"]

    changed = replace(config, training=replace(config.training, learning_rate=0.0005))
    with pytest.raises(ValueError, match="configuration differs in training"):
        preflight.configuration_identity(repo, changed, config_path)
    shortened = replace(config, profiles=replace(config.profiles, full_epochs=99))
    with pytest.raises(ValueError, match="approved 10/100"):
        preflight.configuration_identity(repo, shortened, config_path)


def test_preliminary_fingerprints_reject_modified_binaries(tmp_path, monkeypatch):
    approved = {"clean": {"run_id": "approved-clean"}}
    directory = tmp_path / preflight.OUTPUT_DIR / "preliminary/approved-clean/checkpoints"
    directory.mkdir(parents=True)
    for role in ("best", "latest"):
        contents = role.encode()
        (directory / f"{role}.pt").write_bytes(contents)
        approved["clean"][f"{role}_sha256"] = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(preflight, "APPROVED_PRELIMINARY", approved)
    record = preflight.checkpoint_fingerprints(tmp_path)["clean"]
    assert record["latest_path"].endswith("approved-clean/checkpoints/latest.pt")
    assert record["best_sha256"] == approved["clean"]["best_sha256"]

    (directory / "latest.pt").write_bytes(b"not approved")
    with pytest.raises(ValueError, match="latest SHA-256 mismatch"):
        preflight.checkpoint_fingerprints(tmp_path)


def test_process_guard_fails_closed_on_existing_training_locks(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    launcher = tmp_path / "research_execution/launcher.lock"
    launcher.parent.mkdir()
    launcher.write_text('{"pid": 101}', encoding="utf-8")
    assert preflight.process_guard(tmp_path)["training_locks"] == "clear"

    for name in (".gpu-training.lock", "research/.test/.training.lock"):
        lock = tmp_path / name
        lock.parent.mkdir(exist_ok=True, parents=True)
        lock.write_text("10007 2026-12-07T15:00:00Z", encoding="utf-8")
        with pytest.raises(ValueError, match="Existing GPU training lock.*10007"):
            preflight.process_guard(tmp_path)
        assert lock.is_file()
        lock.unlink()


def test_process_guard_detects_standalone_training_without_matching_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "powershell.exe")
    entries = [
        {"ProcessId": 1, "CommandLine": '"python.exe" -m bioai_rf research-run --status'},
        {"ProcessId": 2, "CommandLine": '"python.exe" -m bioai_rf doctor'},
    ]

    def scan(*_args, **_kwargs):
        return CompletedProcess([], 0, stdout=json.dumps(entries))

    monkeypatch.setattr(preflight.subprocess, "run", scan)
    assert preflight.process_guard(tmp_path)["command_line_scan"] == "no matching process"
    entries.append(
        {"ProcessId": 10007, "CommandLine": '"python.exe" -m bioai_rf train --profile full'}
    )
    with pytest.raises(ValueError, match="active.*10007"):
        preflight.process_guard(tmp_path)
