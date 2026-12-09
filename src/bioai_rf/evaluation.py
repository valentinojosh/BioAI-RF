"""Frozen-model inference, prediction records, and condition comparisons."""

import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bioai_rf.artifacts import exclusive, file_hashes, run_log, timestamp, write_csv, write_json
from bioai_rf.checkpoints import check_compatibility, load_checkpoint
from bioai_rf.config import ExperimentConfig
from bioai_rf.datasets.base import DatasetAdapter
from bioai_rf.metrics import bootstrap, deltas, paired_summary, summarize, validate_predictions
from bioai_rf.models import PREPROCESSING, Preprocess, build_model, state_digest
from bioai_rf.runtime import device_for, environment, loader, seed_all

LOG = logging.getLogger("bioai_rf")


@dataclass(frozen=True)
class EvaluationBinding:
    experiment_id: str
    run_id: str
    checkpoint_sha256: str


@torch.inference_mode()
def predict(model, batches, preprocess, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, probabilities = [], []
    for images, labels in batches:
        inputs = preprocess(images.to(device, non_blocking=True))
        probabilities.append(model(inputs).float().softmax(dim=1).cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def prediction_rows(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sample_ids: list[str],
    metadata: dict,
    positive_class: int | None,
) -> list[dict]:
    classes = validate_predictions(labels, probabilities)
    if len(sample_ids) != len(labels) or len(set(sample_ids)) != len(labels):
        raise ValueError("Sample IDs must be complete and unique within each condition")
    rows = []
    for position, (label, probs, sample_id) in enumerate(
        zip(labels, probabilities, sample_ids, strict=True)
    ):
        predicted = int(probs.argmax())
        row = {
            **metadata,
            "sample_id": sample_id,
            "position": position,
            "true_class": int(label),
            "predicted_class": predicted,
            "correct": int(predicted == label),
            "confidence": float(probs[predicted]),
            **{f"probability_class_{i}": float(value) for i, value in enumerate(probs)},
        }
        if classes == 2 and positive_class is not None:
            row["positive_probability"] = float(probs[positive_class])
        rows.append(row)
    return rows


class Evaluator:
    def __init__(self, config: ExperimentConfig, adapter: DatasetAdapter) -> None:
        self.config = config
        self.adapter = adapter

    def evaluate(
        self,
        checkpoint: Path,
        *,
        experiment_id: str | None = None,
        binding: EvaluationBinding | None = None,
    ) -> Path:
        config, adapter = self.config, self.adapter
        checkpoint = checkpoint.resolve()
        run_dir = checkpoint.parent.parent
        freeze_path = run_dir / "freeze.json"
        if (
            checkpoint != run_dir / "checkpoints" / "best.pt"
            or not freeze_path.is_file()
            or run_dir.parent != Path(config.output).resolve() / "research"
        ):
            raise ValueError("Final evaluation requires best.pt from a completed full training run")
        with exclusive(run_dir / ".evaluation.lock"), run_log(run_dir / "logs" / "evaluate.log"):
            began = perf_counter()
            destination = run_dir / "evaluation"
            if destination.exists():
                raise ValueError(
                    f"Evaluation already exists at {destination}; use 'report' to regenerate figures"
                )
            frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
            digest = file_hashes(checkpoint)["sha256"]
            if digest != frozen["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint SHA-256 differs from the frozen run")
            if binding is not None:
                if experiment_id is not None or (binding.run_id, binding.checkpoint_sha256) != (
                    run_dir.name,
                    digest,
                ):
                    raise ValueError(
                        "Selected checkpoint differs from the registered evaluation plan"
                    )
                experiment_id = binding.experiment_id
            elif experiment_id is not None:
                self._approved_run(run_dir, experiment_id, digest)
            expected = {
                "run_id": run_dir.name,
                "class_names": list(adapter.metadata.classes),
                "positive_class": adapter.metadata.positive_class,
                "preprocessing": PREPROCESSING,
                "protocol": config.protocol,
                "strategy": config.strategy,
                "seed": config.training.seed,
                "model_initialization": config.model.initialization,
                "correction_manifest_sha256": config.dataset.manifest_sha256,
                "training_signature": config.training_signature("full"),
                "test_protocol": {
                    "calibration": asdict(config.calibration),
                    "corruptions": list(config.dataset.corruptions),
                    "severities": list(config.dataset.severities),
                },
            }
            check_compatibility(frozen, expected)
            state = load_checkpoint(checkpoint)
            check_compatibility(state, {"kind": "selected", "epoch": frozen["epoch"], **expected})
            device = device_for(config.training.device)
            seed_all(config.training)
            model = build_model(config.model, seed=config.training.seed)
            check_compatibility(frozen, {"initial_model_sha256": state_digest(model)})
            check_compatibility(
                state,
                {
                    "initial_model_sha256": frozen["initial_model_sha256"],
                    "normalization": frozen["normalization"],
                },
            )
            model = model.to(device)
            model.load_state_dict(state["model_state"])
            model.requires_grad_(False)
            state_before = state_digest(model)
            timing = {"model_loading_seconds": perf_counter() - began}
            validated_at = perf_counter()
            validated = adapter.validate(include_corruptions=True)
            timing["dataset_verification_seconds"] = perf_counter() - validated_at
            check_compatibility(
                frozen,
                {
                    "dataset_sha256": validated["files"][0]["sha256"],
                    "normalization": validated["normalization"],
                    "correction_manifest_sha256": validated["correction_manifest_sha256"],
                },
            )
            with tempfile.TemporaryDirectory(prefix=".inference-", dir=run_dir) as temporary:
                staging = Path(temporary) / "evaluation"
                self._run(
                    staging,
                    model,
                    device,
                    expected["run_id"],
                    digest,
                    validated,
                    frozen,
                    timing,
                    experiment_id,
                )
                if (
                    state_digest(model) != state_before
                    or file_hashes(checkpoint)["sha256"] != digest
                ):
                    raise ValueError("Model state or checkpoint changed during inference")
                write_json(
                    staging / "timing.json",
                    {
                        **timing,
                        "total_seconds_before_publication": perf_counter() - began,
                        "model_state_sha256_before_and_after": state_before,
                    },
                )
                staging.replace(destination)
        return destination

    def _approved_run(self, run_dir: Path, experiment_id: str, digest: str) -> None:
        output = Path(self.config.output)
        stage = output / "final_evaluation" / "preflight.json"
        preflight = json.loads(stage.read_text(encoding="utf-8"))
        records = [row for row in preflight["models"] if row["run_id"] == run_dir.name]
        if (
            not preflight["verified"]
            or preflight["experiment_id"] != experiment_id
            or len(records) != 1
            or (records[0]["strategy"], records[0]["seed"], records[0]["best_sha256"])
            != (self.config.strategy, self.config.training.seed, digest)
        ):
            raise ValueError("Checkpoint is outside the verified definitive evaluation plan")

    def _run(
        self,
        destination: Path,
        model,
        device: torch.device,
        run_id: str,
        digest: str,
        validated: dict,
        frozen: dict,
        timing: dict,
        experiment_id: str | None,
    ) -> None:
        config, adapter = self.config, self.adapter
        calibration = config.calibration
        metadata = adapter.metadata
        stats = validated["normalization"]
        preprocessing = Preprocess(stats["mean"], stats["std"]).to(device)
        identity = {
            key: frozen[key]
            for key in (
                "protocol",
                "strategy",
                "seed",
                "initial_model_sha256",
                "correction_manifest_sha256",
            )
        }
        if experiment_id is not None:
            identity["experiment_id"] = experiment_id
        paired = validated["pairing"]["verified"]
        conditions = [("clean", 0)]
        conditions.extend(
            (c, s) for c in config.dataset.corruptions for s in config.dataset.severities
        )
        score_condition = partial(
            summarize,
            positive_class=metadata.positive_class,
            bins=calibration.bins,
            threshold=calibration.high_confidence,
        )
        predictions, metrics, details = [], [], []
        previous = {}
        timing.update(inference_seconds=0.0, metric_seconds=0.0, bootstrap_seconds=0.0)
        for condition, severity in conditions:
            LOG.info("Evaluating %s severity %d", condition, severity)
            samples = adapter.corrupted(condition, severity) if severity else adapter.split("test")
            began = perf_counter()
            labels, probs = predict(model, loader(samples, config.training), preprocessing, device)
            timing["inference_seconds"] += perf_counter() - began
            began = perf_counter()
            if len(labels) != metadata.splits["test"] or not np.array_equal(labels, samples.labels):
                raise ValueError(
                    f"Incomplete or reordered inference for {condition} severity {severity}"
                )
            scores, detail = score_condition(labels, probs)
            if not severity:
                clean_scores = scores.copy()
                clean_probs, clean_labels = probs, labels
            elif paired and not np.array_equal(labels, clean_labels):
                raise ValueError("Validated positional labels diverged during inference")

            scope = "test" if paired or not severity else f"test-{condition}-{severity}"
            sample_ids = [adapter.sample_id(scope, index) for index in range(len(labels))]
            tag = {
                "condition": "corrupted" if severity else "clean",
                "corruption": condition,
                "severity": severity,
            }
            predictions.extend(
                prediction_rows(
                    labels,
                    probs,
                    sample_ids,
                    {
                        "run_id": run_id,
                        "dataset": metadata.name,
                        "checkpoint_sha256": digest,
                        **identity,
                        **tag,
                    },
                    metadata.positive_class,
                )
            )
            scores.update(deltas(clean_scores, scores))
            detail.update(tag)
            if severity and paired:
                detail["paired"] = paired_summary(clean_probs, probs, labels)
                prior = previous.get(condition, clean_probs)
                detail["paired"]["agreement_with_previous_severity"] = float(
                    (prior.argmax(axis=1) == probs.argmax(axis=1)).mean()
                )
                previous[condition] = probs
            timing["metric_seconds"] += perf_counter() - began
            began = perf_counter()
            detail["bootstrap"] = bootstrap(
                labels,
                probs,
                calibration.bootstrap_replicates,
                calibration.bootstrap_seed,
                clean=clean_probs if severity and paired else None,
            )
            timing["bootstrap_seconds"] += perf_counter() - began
            metrics.append({**tag, **scores})
            details.append(detail)
        keys = {(r["corruption"], r["severity"], r["sample_id"]) for r in predictions}
        if len(predictions) != len(conditions) * metadata.splits["test"] or len(keys) != len(
            predictions
        ):
            raise ValueError("Invalid prediction record count or duplicate condition/sample keys")
        write_csv(destination / "predictions.csv", predictions)
        write_csv(destination / "metrics.csv", metrics)
        write_json(destination / "dataset_validation.json", validated)
        write_json(
            destination / "summary.json",
            {
                "run_id": run_id,
                **identity,
                "training_signature": frozen["training_signature"],
                "test_protocol": frozen["test_protocol"],
                "normalization": stats,
                "test_archives_sha256": [item["sha256"] for item in validated["files"]],
                "evaluated_at": timestamp(),
                "checkpoint_sha256": digest,
                "dataset": metadata.name,
                "classes": list(metadata.classes),
                "positive_class": metadata.positive_class,
                "conditions": len(conditions),
                "prediction_count": len(predictions),
                "underlying_images": metadata.splits["test"],
                "pairing": validated["pairing"],
                "configuration": config.resolved(),
                "environment": environment(),
                "decision_rule": "argmax",
                "inference_precision": "float32, no autocast",
                "bootstrap_unit": "test image, conditional on this checkpoint; patient IDs unavailable",
                "details": details,
            },
        )
