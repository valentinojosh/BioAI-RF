"""Persistent, sequential experiments independent of any historical run."""

import math
import pickle
import shutil
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import torch

from bioai_rf.artifacts import file_hashes, timestamp, write_json
from bioai_rf.checkpoints import check_compatibility, load_checkpoint
from bioai_rf.config import load_config
from bioai_rf.experiment_inputs import (
    DATASETS,
    ExperimentPlan,
    confined,
    digest,
    outside_historical_outputs,
    prepared_data,
    source_fingerprint,
    workspace_config,
)
from bioai_rf.models import build_model, state_digest
from bioai_rf.research_control import identity, launcher_lock, owner_path, read_json
from bioai_rf.runtime import device_for, environment
from bioai_rf.training import NAMESPACES, Trainer

SCHEMA_VERSION = 1
FAILURES = (
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    TypeError,
    EOFError,
    pickle.UnpicklingError,
)


def conditions(config):
    return [
        ("clean", 0),
        *(
            (family, severity)
            for family in config.dataset.corruptions
            for severity in config.dataset.severities
        ),
    ]


def portable_config(config) -> dict:
    values = config.resolved()
    values["output"] = "."
    values["dataset"].update(path="data", manifest="data/manifests/pneumonia-corrected.json")
    values["augmentation"]["wheel"] = f"data/providers/{Path(config.augmentation.wheel).name}"
    return values


def scientific_config(config):
    values = portable_config(config)
    for key in ("output", "strategy"):
        values.pop(key)
    for key in ("seed", "device", "workers", "pin_memory", "progress_batches"):
        values["training"].pop(key)
    return values


class Experiment:
    """Workspace-bound manifest and research services for one experiment."""

    def __init__(
        self,
        workspace: Path,
        experiment_id: str,
        *,
        config_loader=load_config,
        adapter_factory=None,
        input_verifier=prepared_data,
    ):
        self.workspace = outside_historical_outputs(workspace)
        self.id = identity(experiment_id)
        self.root = confined(self.workspace, "outputs", "experiments", self.id)
        self.state = confined(self.root, "experiment.json")
        self.settings = confined(self.root, "configuration.yaml")
        self.config_loader = config_loader
        self.adapter_factory = adapter_factory
        self.input_verifier = input_verifier

    def config(self, path: Path, device=None):
        return workspace_config(self.config_loader(path, device=device), self.workspace, self.root)

    def adapter(self, config):
        return (self.adapter_factory or DATASETS[config.dataset.name])(config.dataset)

    def create(self, plan: ExperimentPlan, source: Path, *, device=None) -> dict:
        plan.validate()
        if self.root.exists():
            raise ValueError(f"Experiment already exists: {self.id}")
        config = self.config(source, device)
        device_for(config.training.device)
        data = self.input_verifier(config)
        settings_hash = file_hashes(source)["sha256"]
        fingerprint = source_fingerprint()
        runtime = environment()
        if Path.cwd().resolve() != self.workspace or not (self.workspace / ".git").exists():
            runtime.update(git_commit=None, git_dirty=None)
        record = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.id,
            "created_at": timestamp(),
            "protocol": config.protocol,
            "plan": asdict(plan),
            "configuration_sha256": settings_hash,
            "science_sha256": digest(scientific_config(config)),
            "execution_sha256": digest(portable_config(config)),
            "configuration": portable_config(config),
            "device": config.training.device,
            "source_sha256": fingerprint,
            "environment": runtime,
            "data": data,
            "conditions": conditions(config),
            "target_epochs": config.profiles.epochs(plan.profile),
            "training_status": "planned",
            "evaluation_status": "pending" if plan.profile == "full" else "not_applicable",
            "runs": [
                {**item, "status": "pending", "checkpoint": None, "attempts": []}
                for item in plan.identities(self.id)
            ],
        }
        self.root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".creating-", dir=self.root.parent) as temporary:
            stage = Path(temporary) / "experiment"
            stage.mkdir()
            shutil.copyfile(source, stage / self.settings.name)
            if file_hashes(stage / self.settings.name)["sha256"] != settings_hash:
                raise ValueError("Configuration changed while creating the experiment")
            write_json(stage / self.state.name, record)
            stage.rename(self.root)
        return record

    def read(self, *, require_source=False):
        if not self.state.is_file():
            raise ValueError(f"Unknown experiment: {self.id}")
        record = read_json(self.state)
        if record.get("schema_version") != SCHEMA_VERSION or record.get("experiment_id") != self.id:
            raise ValueError("Experiment schema or identity does not match")
        values = record["plan"]
        plan = ExperimentPlan(
            values["profile"],
            tuple(values["strategies"]),
            tuple(values["seeds"]),
            values["comparison"],
            values["artifact_policy"],
        )
        plan.validate()
        expected = plan.identities(self.id)
        if len(expected) != len(record["runs"]) or any(
            any(row.get(key) != value for key, value in item.items())
            for item, row in zip(expected, record["runs"], strict=True)
        ):
            raise ValueError("Experiment run matrix has changed")
        if file_hashes(self.settings)["sha256"] != record["configuration_sha256"]:
            raise ValueError("Saved experiment configuration changed")
        config = self.config(self.settings, record["device"])
        if (
            record["execution_sha256"] != digest(portable_config(config))
            or record["science_sha256"] != digest(scientific_config(config))
            or record["target_epochs"] != config.profiles.epochs(plan.profile)
            or record["protocol"] != config.protocol
            or record["conditions"] != [list(item) for item in conditions(config)]
        ):
            raise ValueError("Experiment configuration or evaluation plan has changed")
        if require_source and record["source_sha256"] != source_fingerprint():
            raise ValueError("Executable source differs from the experiment creation fingerprint")
        return record, plan, config

    def run_path(self, profile, row):
        return confined(self.root, NAMESPACES[profile], row["run_id"])

    def save(self, record):
        record["updated_at"] = timestamp()
        write_json(self.state, record)

    def lock(self):
        return launcher_lock(
            confined(self.root, *owner_path(self.root).relative_to(self.root).parts), self.id
        )

    def inputs(self, record, config):
        if digest(self.input_verifier(config)) != digest(record["data"]):
            raise ValueError(
                "Prepared data or provider provenance changed since experiment creation"
            )

    def register(self, row, record, run, state):
        latest = confined(run, "checkpoints", "latest.pt")
        best = confined(run, "checkpoints", "best.pt")
        row["checkpoint"] = {
            "epoch": state["epoch"],
            "best_epoch": state["best_epoch"],
            "latest_sha256": file_hashes(latest)["sha256"],
            "best_sha256": file_hashes(best)["sha256"],
            "history_sha256": digest(state["history"]),
        }
        self.save(record)

    def checkpoint(self, row, plan, config):
        run = self.run_path(plan.profile, row)
        saved = row["checkpoint"]
        latest = confined(run, "checkpoints", "latest.pt")
        if not latest.exists() and saved is None:
            return None
        if saved is None or not latest.is_file():
            raise ValueError(f"Missing or unregistered checkpoint for {row['run_id']}")
        for role in ("latest", "best"):
            path = confined(run, "checkpoints", f"{role}.pt")
            if not path.is_file() or file_hashes(path)["sha256"] != saved[f"{role}_sha256"]:
                raise ValueError(f"{role} checkpoint is missing or changed for {row['run_id']}")
        owned = {
            "experiment_id": self.id,
            **{key: row[key] for key in ("run_id", "strategy", "seed")},
        }
        if read_json(confined(run, "orchestration.json")) != owned:
            raise ValueError(f"Run ownership differs for {run.name}")
        state = load_checkpoint(latest)
        expected = {key: row[key] for key in ("run_id", "strategy", "seed")}
        expected.update(
            protocol=config.protocol,
            training_signature=config.training_signature(plan.profile),
            correction_manifest_sha256=config.dataset.manifest_sha256,
        )
        check_compatibility(
            state,
            {
                **expected,
                "kind": "resume",
                "profile": plan.profile,
                "epoch": saved["epoch"],
                "best_epoch": saved["best_epoch"],
            },
        )
        if (
            [e["epoch"] for e in state["history"]] != list(range(1, saved["epoch"] + 1))
            or digest(state["history"]) != saved["history_sha256"]
            or not all(
                key in state
                for key in (
                    "optimizer",
                    "scheduler",
                    "scaler",
                    "rng",
                    "stale",
                    "early_best",
                    "augmentation_history",
                )
            )
        ):
            raise ValueError(f"Resumption state or history is incomplete for {run.name}")
        best = load_checkpoint(confined(run, "checkpoints", "best.pt"))
        check_compatibility(
            best,
            {
                **expected,
                "kind": "selected",
                "epoch": saved["best_epoch"],
                "initial_model_sha256": state["initial_model_sha256"],
                "val_loss": state["best_loss"],
            },
        )
        return state, best

    def verify_run(self, row, plan, config, data, *, checkpoint=None):
        run = self.run_path(plan.profile, row)
        pair = checkpoint if checkpoint is not None else self.checkpoint(row, plan, config)
        if pair is None:
            raise ValueError(f"No valid checkpoint for {run.name}")
        latest, best = pair
        status = read_json(confined(run, "training_status.json"))
        history = latest["history"]
        metadata = read_json(confined(run, "checkpoint_metadata.json"))
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        initial_model = build_model(config.model, seed=row["seed"])
        initial = state_digest(initial_model)
        winner = min(history, key=lambda step: step["val_loss"])
        target = config.profiles.epochs(plan.profile)
        reason = status["status"]
        early = (
            len(history) >= config.training.minimum_epochs
            and latest["stale"] >= config.training.early_stopping_patience
        )
        if (
            not history
            or len(history) > target
            or status["completed_epochs"] != len(history)
            or not (
                (reason == "epoch_target" and len(history) == target and not early)
                or (reason == "early_stopping" and early and history[-1]["early_stopping"])
            )
            or any(
                not math.isfinite(r["val_loss"]) or r["successful_optimizer_updates"] <= 0
                for r in history
            )
            or any(
                latest[key] != best[key]
                for key in (
                    "normalization",
                    "dataset_sha256",
                    "augmentation_provider",
                    "test_protocol",
                )
            )
            or latest["normalization"] != data["normalization"]
            or latest["dataset_sha256"] != data["archives"][0]["sha256"]
            or initial != latest["initial_model_sha256"]
            or best["epoch"] != winner["epoch"]
            or best["val_loss"] != winner["val_loss"]
            or len(latest["augmentation_history"]) != len(history)
            or any(
                confined(run, name).exists()
                for name in ("numerical_failure.json", "augmentation_failure.json")
            )
        ):
            raise ValueError(f"Training completion evidence is inconsistent for {run.name}")
        provider = (
            data["provider"] if row["strategy"] == "corruption_augmented" else {"mode": "identity"}
        )
        check_compatibility(latest, {"augmentation_provider": provider})
        reference = initial_model.state_dict()
        for state in pair:
            weights = state["model_state"]
            if weights.keys() != reference.keys() or any(
                weight.shape != reference[key].shape
                or weight.dtype != reference[key].dtype
                or not torch.isfinite(weight).all().item()
                for key, weight in weights.items()
            ):
                raise ValueError(f"Invalid model tensors for {run.name}")
        proof = {
            "epoch": best["epoch"],
            "checkpoint_sha256": row["checkpoint"]["best_sha256"],
            "validation_loss": best["val_loss"],
        }
        check_compatibility(
            metadata,
            {
                "latest_sha256": row["checkpoint"]["latest_sha256"],
                "best": proof,
                "completed_epochs": len(history),
                "initial_model_sha256": initial,
            },
        )
        if plan.profile == "full":
            freeze = read_json(confined(run, "freeze.json"))
            check_compatibility(
                freeze,
                {
                    **proof,
                    "run_id": run.name,
                    "initial_model_sha256": initial,
                    "stopping_reason": reason,
                    "test_protocol": latest["test_protocol"],
                    "training_signature": latest["training_signature"],
                },
            )
        return {
            "run_id": run.name,
            "strategy": row["strategy"],
            "seed": row["seed"],
            "initial_model_sha256": initial,
            "completed_epochs": len(history),
            "completion_reason": reason,
            "best": proof,
            "latest_sha256": row["checkpoint"]["latest_sha256"],
            "sample_order": [step["sample_order_sha256"] for step in history],
        }

    def train(self, *, resume=False, retry=None, pause_after_one=False):
        if not self.state.is_file():
            raise ValueError(f"Unknown experiment: {self.id}")
        with self.lock():
            record, plan, config = self.read(require_source=True)
            self.inputs(record, config)
            if pause_after_one and (plan.profile != "smoke" or record["target_epochs"] != 2):
                raise ValueError("Controlled pause requires the two-epoch smoke profile")
            if retry and (
                not resume
                or not any(
                    row["run_id"] == retry and row["status"] == "failed" for row in record["runs"]
                )
            ):
                raise ValueError("Retry must identify a failed run in this experiment")
            if not resume and any(
                row["status"] not in ("pending", "complete") for row in record["runs"]
            ):
                raise ValueError("Use experiment resume for persisted in-progress or failed work")
            for row in record["runs"]:
                cfg = replace(
                    config,
                    strategy=row["strategy"],
                    training=replace(config.training, seed=row["seed"]),
                )
                run = self.run_path(plan.profile, row)
                pair = self.checkpoint(row, plan, cfg)
                if row["status"] == "complete":
                    self.verify_run(row, plan, cfg, record["data"], checkpoint=pair)
                    continue
                if retry and row["run_id"] != retry:
                    raise ValueError("Retry must identify the first unfinished run")
                if row["status"] == "failed" and retry != row["run_id"]:
                    raise ValueError(
                        f"Run failed. Resolve its cause, then resume with --retry {row['run_id']}"
                    )
                if pair is None and row["status"] != "pending" and not retry:
                    row.update(
                        status="failed", error="No checkpoint was registered before interruption"
                    )
                    self.save(record)
                    raise ValueError(
                        f"No checkpoint to resume. Use --retry {row['run_id']} after inspection"
                    )
                if retry:
                    self.recover(row, run, pair)
                    retry = None
                if plan.profile == "full" and (run / "freeze.json").is_file():
                    row.update(
                        status="complete",
                        completion=self.verify_run(row, plan, cfg, record["data"], checkpoint=pair),
                    )
                    self.save(record)
                    continue
                started = perf_counter()
                row["attempts"].append(
                    {
                        "started_at": timestamp(),
                        "resumed_after_epoch": pair[0]["epoch"] if pair else 0,
                    }
                )
                row.update(status="running", error=None)
                record["training_status"] = "running"
                self.save(record)
                try:
                    Trainer(cfg, self.adapter(cfg)).train(
                        plan.profile,
                        run / "checkpoints/latest.pt" if pair else None,
                        smoke_epochs=1 if pause_after_one and pair is None else None,
                        experiment_id=self.id,
                        run_id=row["run_id"],
                        expected_resume_sha256=row["checkpoint"]["latest_sha256"] if pair else None,
                        register_checkpoint=partial(self.register, row, record),
                    )
                    if pause_after_one and pair is None:
                        row["status"] = record["training_status"] = "paused"
                        return record
                    row.update(
                        status="complete",
                        completion=self.verify_run(row, plan, cfg, record["data"]),
                    )
                except KeyboardInterrupt:
                    row["status"] = record["training_status"] = "interrupted"
                    raise
                except FAILURES as exc:
                    row.update(status="failed", error=str(exc))
                    record["training_status"] = "blocked"
                    raise
                finally:
                    row["attempts"][-1].update(
                        ended_at=timestamp(), wall_seconds=perf_counter() - started
                    )
                    self.save(record)
            self.verify_training(record, plan, config)
            record["training_status"] = "complete"
            self.save(record)
            return record

    def recover(self, row, run, pair):
        if not run.exists():
            return
        expected = {
            "experiment_id": self.id,
            **{key: row[key] for key in ("run_id", "strategy", "seed")},
        }
        if (
            read_json(confined(run, "orchestration.json")) != expected
            or (run / ".training.lock").exists()
        ):
            raise ValueError("Recovery requires an owned and unlocked run directory")
        backup = confined(self.root, "recovery", f"{run.name}-{uuid4().hex[:8]}")
        backup.parent.mkdir(parents=True, exist_ok=True)
        if pair is None:
            run.rename(backup)
        else:
            for name in ("numerical_failure.json", "augmentation_failure.json"):
                if (run / name).is_file():
                    backup.mkdir(exist_ok=True)
                    (run / name).rename(backup / name)
        if backup.exists():
            row.setdefault("recovery", []).append(backup.relative_to(self.root).as_posix())

    def verify_training(self, record, plan, config):
        registered = {}
        for row in record["runs"]:
            if row["status"] != "complete":
                raise ValueError(f"Training is incomplete at {row['run_id']}")
            cfg = replace(
                config,
                strategy=row["strategy"],
                training=replace(config.training, seed=row["seed"]),
            )
            proof = self.verify_run(row, plan, cfg, record["data"])
            if proof != row["completion"]:
                raise ValueError(f"Registered completion changed for {row['run_id']}")
            registered[row["strategy"], row["seed"]] = proof
        if plan.comparison == "matched":
            for seed in plan.seeds:
                left, right = (registered[strategy, seed] for strategy in plan.strategies)
                if left["initial_model_sha256"] != right["initial_model_sha256"] or any(
                    a != b
                    for a, b in zip(left["sample_order"], right["sample_order"], strict=False)
                ):
                    raise ValueError(
                        f"Model initialization or overlapping sample order is unmatched for seed {seed}"
                    )
        return registered
