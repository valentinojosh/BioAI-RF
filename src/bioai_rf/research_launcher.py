"""Owner-operated, sequential supervision of the six definitive training commands."""

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic
from uuid import uuid4

from bioai_rf.artifacts import file_hashes, timestamp, write_json
from bioai_rf.config import SEEDS, STRATEGIES, load_config
from bioai_rf.research_control import identity, launcher_lock, owner_path, read_json

STARTING_COMMIT = "9eecd8c8cf74402175d2d2cdee27e44022b83802"
EXPERIMENT_SCHEMA = 1
EXPECTED = tuple((strategy, seed) for seed in SEEDS for strategy in STRATEGIES)
STATUSES = {"pending", "running", "interrupted", "failed", "needs_restart", "complete"}
ENGINEERING_ERRORS = (OSError, ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError)
CTRL_C_EXIT_CODES = {130, 0xC000013A}
SECONDS_PER_EPOCH = {"clean": 4.64, "corruption_augmented": 5.81}


def relative(repo: Path, path: Path) -> str:
    return path.resolve().relative_to(repo.resolve()).as_posix()


def train_command(
    strategy: str,
    seed: int,
    *,
    resume: Path | None = None,
    digest: str | None = None,
    experiment_id: str | None = None,
    run_id: str | None = None,
    config_digest: str | None = None,
) -> list[str]:
    command = [
        "-u",
        "-m",
        "bioai_rf",
        "train",
        "--config",
        "configs/pneumonia.yaml",
        "--profile",
        "full",
        "--strategy",
        strategy,
        "--seed",
        str(seed),
        "--authorize",
        "research",
    ]
    if experiment_id:
        command.extend(
            [
                "--experiment-id",
                experiment_id,
                "--run-id",
                run_id,
                "--expected-config-sha256",
                config_digest,
            ]
        )
    if resume:
        command.extend(["--resume", str(resume)])
        if experiment_id:
            command.extend(["--expected-resume-sha256", digest])
    return command


def plan(preflight: dict) -> dict:
    models = []
    for strategy, seed in EXPECTED:
        approved = preflight["preliminary"][strategy] if seed == 42 else None
        resume = Path(approved["latest_path"]) if approved else None
        models.append(
            {
                "order": len(models) + 1,
                "key": f"{strategy}-{seed}",
                "strategy": strategy,
                "seed": seed,
                "starting_epoch": 11 if approved else 1,
                "max_epochs": 100,
                "preliminary_dir": approved["run_dir"] if approved else None,
                "preliminary_latest_sha256": approved["latest_sha256"] if approved else None,
                "preliminary_best_sha256": approved["best_sha256"] if approved else None,
                "training_command": [
                    ".venv/Scripts/python.exe",
                    *train_command(strategy, seed, resume=resume),
                ],
            }
        )
    return {
        "protocol": preflight["protocol"],
        "models": models,
        "remaining_max_epochs": 580,
        "early_stopping": {"minimum_epochs": 30, "patience_epochs": 15},
        "automatic_evaluation": False,
        "parallel_models": 1,
    }


def report_plan(preflight: dict, training_plan: dict) -> None:
    print("DEFINITIVE TRAINING PLAN (dry run)", flush=True)
    print(
        "Six sequential runs. Maximum 100 total epochs each. Early stopping starts at epoch 30.",
        flush=True,
    )
    for row in training_plan["models"]:
        print(f"{row['order']}/6  {row['key']}  start epoch {row['starting_epoch']}")
        print(f"  {subprocess.list2cmdline(row['training_command'])}")
    print(f"Configuration SHA-256 {preflight['configuration']['sha256']}")
    print(
        "Dry run completed. No training process or research run directory was created.", flush=True
    )


def implementation_commit(repo: Path) -> str:
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo
    )
    if changes:
        raise ValueError(
            "Commit or restore tracked workspace edits before launching the reproducible experiment"
        )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def create_manifest(
    repo: Path, root: Path, preflight: dict, experiment_id: str, commit: str
) -> dict:
    models = plan(preflight)["models"]
    for model in models:
        name = (
            Path(model["preliminary_dir"]).name
            if model["preliminary_dir"]
            else f"{experiment_id}-{model['key']}"
        )
        model.update(
            run_id=name,
            run_dir=relative(repo, root / "research" / name),
            status="pending",
            completed_epochs=0,
            attempts=[],
            last_checkpoint=None,
        )
    return {
        "schema_version": EXPERIMENT_SCHEMA,
        "experiment_id": experiment_id,
        "protocol": preflight["protocol"],
        "configuration": preflight["configuration"],
        "correction_manifest_sha256": preflight["correction_manifest_sha256"],
        "normalization": preflight["normalization"],
        "augmentation_provider": preflight["augmentation_provider"],
        "implementation_commit": commit,
        "created_at": timestamp(),
        "started_at": None,
        "completed_at": None,
        "active_wall_seconds": 0,
        "status": "planned",
        "models": models,
    }


def validate_manifest(root: Path, manifest: dict, expected: dict, repo: Path) -> None:
    for field in (
        "schema_version",
        "experiment_id",
        "protocol",
        "configuration",
        "correction_manifest_sha256",
        "normalization",
        "augmentation_provider",
        "implementation_commit",
    ):
        if manifest.get(field) != expected[field]:
            raise ValueError(f"Experiment manifest differs from the approved {field}")
    models = manifest.get("models", [])
    if len(models) != len(EXPECTED):
        raise ValueError("Experiment manifest does not contain exactly six planned models")
    immutable = (
        "key",
        "order",
        "run_id",
        "run_dir",
        "strategy",
        "seed",
        "max_epochs",
        "starting_epoch",
        "preliminary_dir",
        "preliminary_latest_sha256",
        "preliminary_best_sha256",
    )
    for actual, model in zip(models, expected["models"], strict=True):
        if (
            actual.get("status") not in STATUSES
            or any(actual.get(k) != model[k] for k in immutable)
            or not isinstance(actual.get("attempts"), list)
        ):
            raise ValueError(f"Stale or ambiguous model entry for {model['key']}")
        if (repo / actual["run_dir"]).resolve().parent != (root / "research").resolve():
            raise ValueError("Managed run points outside the research namespace")


def reject_untracked_runs(root: Path, models: list[dict]) -> None:
    namespace = root / "research"
    if not namespace.exists():
        return
    names = {entry["run_id"] for entry in models}
    unexpected = sorted(path.name for path in namespace.iterdir() if path.name not in names)
    if unexpected:
        raise ValueError(
            f"Research namespace contains unrelated or incomplete promotion paths: {unexpected}"
        )


def managed_identity(manifest: dict, row: dict) -> dict:
    return {
        "experiment_id": manifest["experiment_id"],
        **{k: row[k] for k in ("run_id", "strategy", "seed")},
    }


def history_hash(history: list[dict]) -> str:
    return sha256(json.dumps(history, sort_keys=True, allow_nan=False).encode()).hexdigest()


def snapshot(
    repo: Path, config, manifest: dict, row: dict, *, load: Callable | None = None
) -> dict | None:
    from dataclasses import replace

    from bioai_rf.checkpoints import check_compatibility, load_checkpoint

    run = repo / row["run_dir"]
    if not run.exists():
        return None
    if (run / ".training.lock").exists():
        raise ValueError(f"{run.name} still has a training lock")
    if read_json(run / "orchestration.json") != managed_identity(manifest, row):
        raise ValueError(f"Unexpected ownership metadata in {run.name}")
    latest = run / "checkpoints" / "latest.pt"
    if not latest.is_file():
        if (run / "training_history.csv").exists() or (run / "freeze.json").exists():
            raise ValueError(f"{run.name} has ambiguous history and no resumable checkpoint")
        return None
    cfg = replace(
        config, strategy=row["strategy"], training=replace(config.training, seed=row["seed"])
    )
    state = (load or load_checkpoint)(latest)
    metadata = read_json(run / "metadata.json")
    expected = {
        "run_id": run.name,
        "protocol": manifest["protocol"],
        "strategy": row["strategy"],
        "seed": row["seed"],
        "correction_manifest_sha256": manifest["correction_manifest_sha256"],
        "normalization": manifest["normalization"],
        "training_signature": cfg.training_signature("full"),
        "model_initialization": "random",
    }
    check_compatibility(state, {"kind": "resume", **expected})
    check_compatibility(metadata, expected)
    check_compatibility(
        metadata,
        {
            key: state[key]
            for key in ("initial_model_sha256", "dataset_sha256", "augmentation_provider")
        },
    )
    epoch = state["epoch"]
    history = state["history"]
    if not 1 <= epoch <= 100 or [entry["epoch"] for entry in history] != list(range(1, epoch + 1)):
        raise ValueError(f"Checkpoint history is inconsistent in {run.name}")
    if not all(
        field in state
        for field in (
            "model_state",
            "optimizer",
            "scheduler",
            "scaler",
            "rng",
            "early_best",
            "stale",
            "augmentation_history",
        )
    ):
        raise ValueError(f"Checkpoint lacks required resumption state in {run.name}")
    digest = file_hashes(latest)["sha256"]
    original = row["preliminary_latest_sha256"]
    if original:
        lineage = read_json(run / "continuation.json")
        if (
            lineage["preliminary_latest_sha256"] != original
            or lineage["preliminary_best_sha256"] != row["preliminary_best_sha256"]
            or epoch < 10
        ):
            raise ValueError(f"Preliminary continuation provenance changed in {run.name}")
    if state["profile"] != "full" and not (
        state["profile"] == "preliminary" and epoch == 10 and digest == original
    ):
        raise ValueError(f"Invalid research resume profile in {run.name}")
    previous = row.get("last_checkpoint")
    if previous:
        known = previous["epoch"]
        if (
            epoch < known
            or (epoch == known and digest != previous["sha256"])
            or history_hash(history[:known]) != previous["history_sha256"]
        ):
            raise ValueError(
                f"Checkpoint changed or regressed since the last verified state of {run.name}"
            )
    best = run / "checkpoints" / f"best-epoch-{state['best_epoch']:03d}.pt"
    candidate = (load or load_checkpoint)(best)
    check_compatibility(
        candidate,
        {
            "kind": "selected",
            "epoch": state["best_epoch"],
            "val_loss": state["best_loss"],
            **expected,
        },
    )
    return {
        "epoch": epoch,
        "sha256": digest,
        "history_sha256": history_hash(history),
        "path": relative(repo, latest),
    }


def progress(repo: Path, manifest: dict, *, elapsed: float = 0) -> None:
    completed = sum(entry["status"] == "complete" for entry in manifest["models"])
    remaining = 0.0
    for entry in manifest["models"]:
        if entry["status"] == "complete":
            continue
        run = repo / entry["run_dir"]
        epoch = entry["completed_epochs"] or entry["starting_epoch"] - 1
        try:
            with (run / "training_history.csv").open(encoding="utf-8", newline="") as stream:
                epoch = max(epoch, sum(1 for _ in csv.DictReader(stream)))
        except FileNotFoundError:
            pass
        speed = SECONDS_PER_EPOCH[entry["strategy"]]
        try:
            timing = read_json(run / "timing.json")
            observed = [
                r["complete_epoch_seconds"]
                for r in timing["checkpoint_writes"]
                if r["epoch"] >= entry["starting_epoch"]
            ]
            if observed:
                speed = median(observed[-5:])
        except FileNotFoundError:
            pass
        remaining += max(0, 100 - epoch) * speed
        print(f"  {entry['order']}/6 {entry['key']}: {entry['status']}, {epoch}/100 epochs saved")
    print(
        f"{completed} complete, {6 - completed} remaining. Active elapsed {(manifest['active_wall_seconds'] + elapsed) / 60:.1f} min."
        f" Estimated upper-target remaining time about {round(remaining / 60)} min.",
        flush=True,
    )


def supervise(
    repo: Path, command: list[str], log_path: Path, on_progress: Callable
) -> tuple[int, bool]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    interrupted = False
    with log_path.open("ab") as log, log_path.open("rb") as view:
        # Parent and child share the terminal console. Ctrl+C reaches both on Windows.
        view.seek(0, os.SEEK_END)
        child = subprocess.Popen(
            [sys.executable, *command], cwd=repo, stdout=log, stderr=subprocess.STDOUT
        )
        print(f"Training process PID {child.pid}. Press Ctrl+C once for a safe stop.", flush=True)
        announced = monotonic()
        while True:
            try:
                result = child.wait(timeout=2)
            except KeyboardInterrupt:
                if not interrupted:
                    print(
                        "Waiting for the training process to finish its checkpoint boundary.",
                        flush=True,
                    )
                interrupted = True
                continue
            except subprocess.TimeoutExpired:
                result = None
            try:
                latest = view.read().decode(errors="replace")
                if latest:
                    print(latest, end="", flush=True)
                if result is not None:
                    return result, interrupted
                if monotonic() - announced >= 30:
                    on_progress()
                    announced = monotonic()
            except KeyboardInterrupt:
                interrupted = True


def run_models(
    repo: Path,
    root: Path,
    config,
    manifest: dict,
    state_path: Path,
    *,
    runner: Callable = supervise,
    verifier: Callable | None = None,
    retry: str | None = None,
) -> None:
    from bioai_rf.research_results import verify_run

    verify = verifier or verify_run
    reject_untracked_runs(root, manifest["models"])
    started = monotonic()
    matched_retry = False

    def save() -> None:
        manifest["updated_at"] = timestamp()
        write_json(state_path, manifest)

    def finish(row: dict) -> None:
        run = repo / row["run_dir"]
        preliminary = repo / row["preliminary_dir"] if row["preliminary_dir"] else None
        result = verify(config, run, row["strategy"], row["seed"], preliminary)
        hashes = {key: result[key] for key in ("latest_sha256", "best_sha256")}
        if row["status"] == "complete" and row.get("checkpoint_hashes") != hashes:
            raise ValueError(f"Previously verified checkpoints have changed in {row['key']}")
        row.update(
            status="complete",
            completed_epochs=result["completed_epochs"],
            completion_reason=result["completion_reason"],
            checkpoint_hashes=hashes,
            latest_checkpoint=f"{row['run_dir']}/checkpoints/latest.pt",
            best_checkpoint=f"{row['run_dir']}/checkpoints/best.pt",
            completed_at=row.get("completed_at") or timestamp(),
        )
        save()

    first_unfinished = next(
        (row for row in manifest["models"] if row["status"] != "complete"), None
    )
    if retry is not None and (
        first_unfinished is None
        or first_unfinished["key"] != retry
        or first_unfinished["status"] not in ("failed", "needs_restart")
    ):
        raise ValueError(
            "-Retry must explicitly identify a failed or unstarted interrupted model from -Status"
        )
    try:
        for row in manifest["models"]:
            run = repo / row["run_dir"]
            if row["status"] == "complete":
                finish(row)
                continue
            if row["status"] in ("failed", "needs_restart") and row["key"] != retry:
                raise ValueError(
                    f"{row['key']} is {row['status']}. Inspect its logs and -PartialExport before -Execute -Retry {row['key']}."
                )
            if row["status"] == "pending" and run.exists():
                raise ValueError(f"Unexpected existing run for pending model {row['key']}: {run}")
            if row["status"] in ("running", "interrupted") and (run / "freeze.json").exists():
                finish(row)
                continue
            current = snapshot(repo, config, manifest, row)
            if retry == row["key"]:
                matched_retry = True
                if current is None and run.exists():
                    backup = state_path.parent / "recovery" / f"{run.name}-{uuid4().hex[:8]}"
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    run.rename(backup)
                    row.setdefault("recovered_directories", []).append(relative(repo, backup))
                    save()
                elif current and (run / "freeze.json").exists():
                    finish(row)
                    continue
                elif current:
                    attempt = state_path.parent / "recovery" / f"{run.name}-{uuid4().hex[:8]}"
                    for name in ("numerical_failure.json", "augmentation_failure.json"):
                        diagnostic = run / name
                        if diagnostic.is_file():
                            attempt.mkdir(parents=True, exist_ok=True)
                            diagnostic.rename(attempt / name)
                    if attempt.is_dir():
                        row.setdefault("recovered_directories", []).append(relative(repo, attempt))
                        save()
            elif row["status"] != "pending" and current is None:
                row.update(
                    status="needs_restart",
                    completion_reason="interrupted before a valid checkpoint",
                )
                save()
                raise ValueError(
                    f"{row['key']} has no valid completed epoch. Use -Execute -Retry {row['key']} to preserve the incomplete artifacts and restart."
                )
            source = repo / current["path"] if current else None
            digest = current["sha256"] if current else None
            if source is None and row["preliminary_dir"]:
                source = repo / row["preliminary_dir"] / "checkpoints" / "latest.pt"
                digest = row["preliminary_latest_sha256"]
            command = train_command(
                row["strategy"],
                row["seed"],
                resume=source,
                digest=digest,
                experiment_id=manifest["experiment_id"],
                run_id=row["run_id"],
                config_digest=manifest["configuration"]["sha256"],
            )
            attempt = {
                "started_at": timestamp(),
                "starting_checkpoint": relative(repo, source) if source else None,
                "starting_sha256": digest,
                "starting_epoch": current["epoch"] + 1 if current else row["starting_epoch"],
            }
            row["attempts"].append(attempt)
            row.update(
                status="running",
                started_at=row.get("started_at") or timestamp(),
                last_checkpoint=current,
            )
            manifest["started_at"] = manifest["started_at"] or timestamp()
            manifest["status"] = "running"
            manifest.pop("last_error", None)
            save()
            print(
                f"Starting model {row['order']}/6, {row['key']}, epoch {attempt['starting_epoch']}/100.",
                flush=True,
            )
            try:
                code, interrupted = runner(
                    repo,
                    command,
                    state_path.parent / "logs" / f"{row['key']}.log",
                    lambda: progress(repo, manifest, elapsed=monotonic() - started),
                )
                interrupted = interrupted or (code & 0xFFFFFFFF) in CTRL_C_EXIT_CODES
                attempt.update(exit_code=code, ended_at=timestamp(), interrupted=interrupted)
                checkpoint = snapshot(repo, config, manifest, row)
                row["last_checkpoint"] = checkpoint
                row["completed_epochs"] = checkpoint["epoch"] if checkpoint else 0
                if interrupted:
                    row.update(
                        status="interrupted" if checkpoint else "needs_restart",
                        completion_reason="terminal interruption",
                    )
                    save()
                    raise KeyboardInterrupt
                if code:
                    raise ValueError(
                        f"Training process for {row['key']} exited with code {code}. See its launcher and training logs."
                    )
                finish(row)
            except ENGINEERING_ERRORS as exc:
                row.update(status="failed", completion_reason=str(exc), failed_at=timestamp())
                save()
                raise
            progress(repo, manifest, elapsed=monotonic() - started)
        if retry is not None and not matched_retry:
            raise ValueError(f"Recovery did not reach {retry}")
        manifest.update(
            status="awaiting_verification", completed_at=manifest["completed_at"] or timestamp()
        )
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except ENGINEERING_ERRORS as exc:
        manifest.update(status="blocked", last_error=str(exc))
        raise
    finally:
        manifest["active_wall_seconds"] += monotonic() - started
        save()


def desktop_export(repo: Path, desktop: Path, artifact_dir: Path, stage: str) -> dict:
    command = [
        sys.executable,
        str(repo / "scripts" / "export_review.py"),
        "--initial",
        STARTING_COMMIT,
        "--desktop",
        str(desktop),
        "--research-stage",
        stage,
        "--artifact-dir",
        str(artifact_dir),
    ]
    return json.loads(subprocess.check_output(command, cwd=repo, encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("dry-run", "execute", "status", "export-only", "partial-export"),
        default="dry-run",
    )
    parser.add_argument("--record-preparation", action="store_true")
    parser.add_argument("--desktop", type=Path)
    parser.add_argument("--retry")
    args = parser.parse_args(argv)
    if args.retry and args.mode != "execute":
        parser.error("--retry requires execute mode")
    if args.record_preparation and args.mode != "dry-run":
        parser.error("--record-preparation requires dry-run mode")
    if args.mode in ("execute", "export-only", "partial-export") and not args.desktop:
        parser.error("The PowerShell launcher must resolve and pass the Desktop known folder")
    repo = Path.cwd().resolve()
    try:
        operate(repo, args)
    except KeyboardInterrupt:
        print(
            "Stopped. The launcher will not begin another model. Use -Status before continuing.",
            file=sys.stderr,
        )
        return 130
    except (*ENGINEERING_ERRORS, subprocess.SubprocessError) as exc:
        print(f"Research launcher stopped: {exc}", file=sys.stderr)
        return 1
    return 0


def operate(repo: Path, args) -> None:
    from bioai_rf.research_preflight import run_preflight

    config_path = repo / "configs" / "pneumonia.yaml"
    config = load_config(config_path)
    root = Path(config.output).resolve()
    relative(repo, root)
    stage_dir = root / "research_execution"
    state_path = stage_dir / "experiment.json"
    existing = read_json(state_path) if state_path.exists() else None
    if args.mode == "status":
        if not existing:
            print("No definitive training manifest exists.")
        else:
            print(f"{existing['experiment_id']} | {existing['status']}")
            progress(repo, existing)
            for key in ("last_error", "review_export_error"):
                if existing.get(key):
                    print(existing[key])
            if existing.get("review_export"):
                print(json.dumps(existing["review_export"], indent=2))
        research = root / "research"
        for lock in (
            owner_path(root),
            root / ".gpu-training.lock",
            *sorted(research.glob("*/.training.lock")),
            *sorted(research.glob(".promotion-*.lock")),
        ):
            if lock.exists():
                print(f"Lock {lock}: {lock.read_text(encoding='utf-8').strip()}")
        return
    if args.mode == "dry-run":
        preflight = run_preflight(repo, config, config_path, research_root=root / "research")
        training_plan = plan(preflight)
        if args.record_preparation:
            preparation = root / "research_preparation"
            write_json(preparation / "preflight.json", preflight)
            write_json(preparation / "execution_plan.json", training_plan)
        report_plan(preflight, training_plan)
        return
    if args.mode in ("export-only", "partial-export") and not existing:
        raise ValueError("No owner-operated definitive training manifest exists")
    experiment_id = identity(existing["experiment_id"]) if existing else f"rf-{uuid4().hex[:10]}"
    with launcher_lock(owner_path(root), experiment_id):
        current = read_json(state_path) if state_path.exists() else None
        if bool(existing) != bool(current) or current and current["experiment_id"] != experiment_id:
            raise ValueError(
                "Experiment identity changed while acquiring the lock. Inspect -Status and retry."
            )
        if args.mode == "partial-export":
            if (root / ".gpu-training.lock").exists():
                raise ValueError(
                    "A GPU training lock is present. Confirm all training has stopped before exporting."
                )
            print(json.dumps(desktop_export(repo, args.desktop, stage_dir, "partial"), indent=2))
            return
        if args.mode == "execute":
            preflight = run_preflight(repo, config, config_path, research_root=root / "research")
            expected = create_manifest(
                repo, root, preflight, experiment_id, implementation_commit(repo)
            )
            if current:
                validate_manifest(root, current, expected, repo)
            else:
                reject_untracked_runs(root, expected["models"])
                current = expected
                write_json(state_path, current)
            write_json(stage_dir / "preflight.json", preflight)
            run_models(repo, root, config, current, state_path, retry=args.retry)
        if (
            not current
            or len(current["models"]) != 6
            or any(row["status"] != "complete" for row in current["models"])
        ):
            raise ValueError(
                "Definitive export requires six verified completed runs. Use -PartialExport for diagnostics."
            )
        from bioai_rf.research_results import verify_experiment

        try:
            verify_experiment(config, current, repo, stage_dir)
        except ENGINEERING_ERRORS as exc:
            current.update(status="verification_failed", last_error=str(exc))
            write_json(state_path, current)
            raise
        current["status"] = "verified"
        current.pop("last_error", None)
        write_json(state_path, current)
        previous = current.get("review_export")
        if (
            previous
            and Path(previous["zip"]).is_file()
            and file_hashes(Path(previous["zip"]))["sha256"] == previous["sha256"]
        ):
            print(json.dumps(previous, indent=2))
            return
        try:
            exported = desktop_export(repo, args.desktop, stage_dir, "definitive")
        except (*ENGINEERING_ERRORS, subprocess.SubprocessError) as exc:
            current["review_export_error"] = (
                f"Desktop export failed. Use -ExportOnly to retry. {exc}"
            )
            write_json(state_path, current)
            raise
        current.pop("review_export_error", None)
        current["review_export"] = exported
        write_json(state_path, current)
        print(json.dumps(exported, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
