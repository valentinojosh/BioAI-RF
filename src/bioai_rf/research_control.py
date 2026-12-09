"""Managed run identity and atomic preliminary promotion."""

import json
import os
import re
import shutil
import signal
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import current_thread, main_thread

from bioai_rf.artifacts import exclusive, file_hashes, timestamp, write_json


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def finish_atomic_write():
    if current_thread() is not main_thread():
        yield
        return
    interrupted = False

    def defer(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt


def identity(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError(f"Invalid research identity: {value!r}")
    return value


def owner_path(root: Path) -> Path:
    return root / "research_execution" / "launcher.lock"


@contextmanager
def launcher_lock(path: Path, experiment_id: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"pid": os.getpid(), "acquired_at": timestamp(), "experiment_id": experiment_id}
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream)
    except FileExistsError as exc:
        raise ValueError(
            f"Launcher lock already exists at {path}. Inspect its PID before any recovery."
        ) from exc
    try:
        yield
    finally:
        if read_json(path) == record:
            path.unlink()


@contextmanager
def training_gate(root: Path, device: str, experiment_id: str | None):
    lock = exclusive(root / ".gpu-training.lock") if device == "cuda" else nullcontext()
    with lock:
        owner = owner_path(root)
        if owner.exists():
            if not experiment_id or read_json(owner).get("experiment_id") != experiment_id:
                raise ValueError(
                    "The research launcher owns this experiment. Use its status or resume command."
                )
        elif experiment_id:
            raise ValueError("Managed training requires the active research launcher lock")
        yield


def mark_managed(run: Path, ownership: dict | None) -> None:
    path = run / "orchestration.json"
    if path.exists():
        if ownership != read_json(path):
            raise ValueError(f"{run.name} belongs to a different launcher execution")
    elif ownership:
        write_json(path, ownership)


def promote_preliminary(
    source: Path, destination: Path, state: dict, ownership: dict | None
) -> None:
    """Publish one complete copy on the research volume without writing to the source."""
    namespace = destination.parent
    namespace.mkdir(parents=True, exist_ok=True)
    with exclusive(namespace / f".promotion-{source.name}.lock"):
        if destination.exists():
            raise ValueError(
                f"Research continuation exists. Resume {destination / 'checkpoints' / 'latest.pt'}"
            )
        if (source / ".training.lock").exists():
            raise ValueError(f"Preliminary source is locked: {source}")
        source_hashes = {
            name: file_hashes(source / "checkpoints" / f"{name}.pt")["sha256"]
            for name in ("latest", "best")
        }
        with tempfile.TemporaryDirectory(
            prefix=f".promotion-{source.name}-", dir=namespace
        ) as temporary:
            staged = Path(temporary) / "run"
            shutil.copytree(
                source,
                staged,
                ignore=shutil.ignore_patterns(
                    ".training.lock",
                    "freeze.json",
                    "training_status.json",
                    "checkpoint_metadata.json",
                    "checkpoint_verification.json",
                    "report.md",
                    "figures",
                    "process_timing.json",
                ),
            )
            for name, digest in source_hashes.items():
                if any(
                    file_hashes(base / "checkpoints" / f"{name}.pt")["sha256"] != digest
                    for base in (source, staged)
                ):
                    raise ValueError(f"Preliminary {name} changed during atomic promotion")
            steps = {int(value["step"].item()) for value in state["optimizer"]["state"].values()}
            if len(steps) != 1:
                raise ValueError("Preliminary optimizer step counters disagree")
            write_json(
                staged / "continuation.json",
                {
                    "preliminary_run_id": source.name,
                    "preliminary_latest_sha256": source_hashes["latest"],
                    "preliminary_best_sha256": source_hashes["best"],
                    "resumed_after_epoch": state["epoch"],
                    "optimizer_steps_per_parameter": next(iter(steps)),
                    "scheduler_last_epoch": state["scheduler"]["last_epoch"],
                    "scaler_before_continuation": state["scaler"],
                    "early_stopping_before_continuation": {
                        "best": state["early_best"],
                        "stale": state["stale"],
                    },
                },
            )
            mark_managed(staged, ownership)
            staged.rename(destination)
