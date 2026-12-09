"""Independently reconstruct paired-study evidence from exported probabilities."""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from bioai_rf.artifacts import file_hashes, timestamp, write_json
from bioai_rf.config import CORRUPTIONS, SEEDS, STRATEGIES
from bioai_rf.research_control import read_json

CONDITIONS = (("clean", 0), *((c, s) for c in CORRUPTIONS for s in range(1, 6)))
PROBABILITY_ATOL = 1e-6
FLOAT32_METRICS = {"brier", "negative_log_likelihood"}


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def independent_metrics(labels, probabilities, *, bins=15, threshold=0.90):
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=np.float64)
    prediction = (p[:, 1] > p[:, 0]).astype(int)
    confidence = p[np.arange(len(y)), prediction]
    correct = prediction == y
    confident = confidence >= threshold
    tn, fp, fn, tp = (
        int(np.count_nonzero((y == a) & (prediction == b)))
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    n = len(y)
    pos, neg = tp + fn, tn + fp

    def fraction(num, den):
        return num / den if den else None

    sensitivity, specificity = fraction(tp, pos), fraction(tn, neg)
    ranks = rankdata(p[:, 1], method="average")
    auc = float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else None
    calibration = []
    absolute_error = 0.0
    for index in range(bins):
        lo, hi = index / bins, (index + 1) / bins
        inside = (confidence >= lo) & (
            (confidence < hi) if index < bins - 1 else (confidence <= hi)
        )
        count = int(inside.sum())
        mean = float(confidence[inside].mean()) if count else None
        hit_rate = float(correct[inside].mean()) if count else None
        if count:
            absolute_error += abs(mean - hit_rate) * count / n
        calibration.append(dict(lower=lo, upper=hi, n=count, confidence=mean, accuracy=hit_rate))
    high_count = int(confident.sum())
    high_errors = int((confident & ~correct).sum())
    return {
        "n": n,
        "accuracy": (tn + tp) / n,
        "balanced_accuracy": (sensitivity + specificity) / 2 if pos and neg else None,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": fraction(tp, tp + fp),
        "f1": fraction(2 * tp, 2 * tp + fp + fn),
        "auroc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "true_normal": neg,
        "true_pneumonia": pos,
        "predicted_normal": tn + fn,
        "predicted_pneumonia": fp + tp,
        "mean_confidence": float(confidence.mean()),
        "correct_confidence": float(confidence[correct].mean()) if correct.any() else None,
        "incorrect_confidence": float(confidence[~correct].mean()) if (~correct).any() else None,
        "confidence_accuracy_gap": float(confidence.mean()) - (tn + tp) / n,
        "ece": absolute_error,
        "brier": float(np.mean(np.square(p[:, 1] - y))),
        "negative_log_likelihood": float(np.mean(-np.log(np.maximum(p[np.arange(n), y], 1e-15)))),
        "high_confidence_errors": high_errors,
        "high_confidence_n": high_count,
        "high_confidence_error_frequency": high_errors / n,
        "high_confidence_error_rate": fraction(high_errors, high_count),
        "high_confidence_coverage": high_count / n,
        "high_confidence_fraction_of_errors": fraction(high_errors, fn + fp),
    }, calibration


def check_metrics(expected: dict, recomputed: dict, maxima: dict, label: str) -> None:
    for name, independent in recomputed.items():
        observed = expected[name]
        observed = None if observed in ("", None) else float(observed)
        if independent is None or observed is None:
            if independent is not None or observed is not None:
                raise ValueError(f"Undefined-value mismatch for {label}, {name}")
            continue
        difference = abs(independent - observed)
        tolerance = 2e-6 if name in FLOAT32_METRICS else 1e-12
        if not math.isfinite(observed) or difference > tolerance:
            raise ValueError(f"Metric mismatch for {label}, {name}: {observed} vs {independent}")
        maxima[name] = max(maxima.get(name, 0.0), difference)


def validate_condition(
    records, expected, category, severity, *, size=624, class_counts=(234, 390), sample_ids=None
):
    scope = f"test-{category}-{severity}" if severity else "test"
    if sample_ids is None:
        sample_ids = [f"{scope}-{index:04d}" for index in range(size)]
    if len(sample_ids) != size or len(set(sample_ids)) != size:
        raise ValueError("Invalid expected sample identity sequence")
    condition_type = "corrupted" if severity else "clean"
    if len(records) != size or any(
        any(row.get(key) != str(value) for key, value in expected.items())
        or int(row["position"]) != index
        or row["sample_id"] != sample_ids[index]
        or row["corruption"] != category
        or int(row["severity"]) != severity
        or row["condition"] != condition_type
        for index, row in enumerate(records)
    ):
        raise ValueError(
            f"Incomplete, duplicate, or mismatched prediction identity at {category}/{severity}"
        )
    labels = np.array([int(row["true_class"]) for row in records])
    p = np.array(
        [[float(row["probability_class_0"]), float(row["probability_class_1"])] for row in records]
    )
    if (
        not np.isin(labels, (0, 1)).all()
        or tuple(np.bincount(labels, minlength=2)) != class_counts
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(axis=1), 1, atol=PROBABILITY_ATOL, rtol=0)
    ):
        raise ValueError(f"Invalid labels or probabilities at {category}/{severity}")
    prediction = p.argmax(axis=1)
    if any(
        int(row["predicted_class"]) != prediction[i]
        or int(row["correct"]) != int(prediction[i] == labels[i])
        or float(row["confidence"]) != p[i, prediction[i]]
        or float(row["positive_probability"]) != p[i, 1]
        for i, row in enumerate(records)
    ):
        raise ValueError(f"Inconsistent class, correctness or confidence at {category}/{severity}")
    return labels, p


def verify_evaluation(repo, proof, model, maxima=None):
    """Verify an evaluation without constructing a model or opening any images."""
    maxima = {} if maxima is None else maxima
    path = repo / model["run_dir"] / "evaluation"
    expected = {
        "experiment_id": proof["experiment_id"],
        "protocol": "robustness_v2",
        "dataset": "pneumoniamnist",
        "run_id": model["run_id"],
        "strategy": model["strategy"],
        "seed": model["seed"],
        "checkpoint_sha256": model["best_sha256"],
        "initial_model_sha256": model["initial_model_sha256"],
        "correction_manifest_sha256": model["correction_manifest_sha256"],
    }
    summary = read_json(path / "summary.json")
    dataset = read_json(path / "dataset_validation.json")
    timings = read_json(path / "timing.json")
    approved = proof["dataset"]
    if (
        any(summary.get(key) != value for key, value in expected.items())
        or summary["conditions"] != 16
        or summary["prediction_count"] != 9984
        or summary["underlying_images"] != 624
        or summary["pairing"]["verified"]
        or summary["inference_precision"] != "float32, no autocast"
        or summary["decision_rule"] != "argmax"
        or summary["normalization"] != approved["normalization"]
        or summary["test_archives_sha256"] != [item["sha256"] for item in approved["files"]]
        or timings["model_state_sha256_before_and_after"] != model["best_model_sha256"]
        or any(
            dataset[k] != approved[k] for k in ("splits", "pairing", "conditions", "normalization")
        )
    ):
        raise ValueError(f"Invalid evaluation provenance for {model['run_id']}")
    predictions, metrics, details = (
        rows(path / "predictions.csv"),
        rows(path / "metrics.csv"),
        summary["details"],
    )
    if len(predictions) != 9984 or len(metrics) != 16 or len(details) != 16:
        raise ValueError(f"Incomplete evaluation rows for {model['run_id']}")
    verified, sample_order = [], []
    for i, ((category, severity), original, detail) in enumerate(
        zip(CONDITIONS, metrics, details, strict=True)
    ):
        tag = {"corruption": category, "severity": severity}
        if (
            (original["corruption"], int(original["severity"])) != (category, severity)
            or any(detail[key] != value for key, value in tag.items())
            or "paired" in detail
        ):
            raise ValueError("Condition order or correspondence guard differs")
        records = predictions[i * 624 : (i + 1) * 624]
        labels, probabilities = validate_condition(records, expected, category, severity)
        scores, bins = independent_metrics(labels, probabilities)
        label = f"{model['run_id']}/{category}/{severity}"
        check_metrics(original, scores, maxima, label)
        for actual, independent in zip(detail["calibration_bins"], bins, strict=True):
            check_metrics(actual, independent, maxima, label)
        if detail["confusion_matrix"] != [
            [scores["tn"], scores["fp"]],
            [scores["fn"], scores["tp"]],
        ]:
            raise ValueError(f"Confusion matrix mismatch for {label}")
        boot = detail["bootstrap"]
        if set(boot) != {
            "accuracy",
            "balanced_accuracy",
            "mean_confidence",
            "confidence_accuracy_gap",
        } or any(
            not 1 <= item["valid_replicates"] <= 1000
            or len(item["ci95"]) != 2
            or not -1 <= item["ci95"][0] <= item["ci95"][1] <= 1
            for item in boot.values()
        ):
            raise ValueError(f"Invalid condition bootstrap for {label}")
        verified.append(
            {
                **tag,
                "strategy": model["strategy"],
                "seed": model["seed"],
                "recorded": {k: None if original[k] == "" else float(original[k]) for k in scores},
                "recalculated": scores,
            }
        )
        sample_order.append([(row["sample_id"], row["true_class"]) for row in records])
    return verified, sample_order


def verify_study(repo: Path, proof: dict, output: Path, *, check_checkpoints: bool = True) -> dict:
    if (
        not proof["verified"]
        or len(proof["models"]) != 6
        or {(m["strategy"], m["seed"]) for m in proof["models"]}
        != {(strategy, seed) for strategy in STRATEGIES for seed in SEEDS}
    ):
        raise ValueError("Expected six explicitly verified strategy-seed identities")
    maxima, entries, hashes = {}, [], {}
    reference = None
    for model in proof["models"]:
        verified, sample_order = verify_evaluation(repo, proof, model, maxima)
        if reference is not None and sample_order != reference:
            raise ValueError(
                "Sample ordering or labels differ across models within an official condition"
            )
        reference = sample_order
        entries.extend(verified)
        run = repo / model["run_dir"]
        if check_checkpoints:
            for key in ("best", "latest"):
                if (
                    file_hashes(run / "checkpoints" / f"{key}.pt")["sha256"]
                    != model[f"{key}_sha256"]
                ):
                    raise ValueError(f"Checkpoint changed during evaluation for {model['run_id']}")
        hashes[model["run_id"]] = {
            name: file_hashes(run / "evaluation" / name)["sha256"]
            for name in (
                "predictions.csv",
                "metrics.csv",
                "summary.json",
                "dataset_validation.json",
                "timing.json",
            )
        }
    result = {
        "verified": True,
        "verified_at": timestamp(),
        "experiment_id": proof["experiment_id"],
        "predictions": 59904,
        "model_conditions": len(entries),
        "checkpoint_hashes_unchanged": True if check_checkpoints else None,
        "maximum_absolute_discrepancies": maxima,
        "undefined_values_match": True,
        "tolerances": {
            "probability_sum": PROBABILITY_ATOL,
            "float32_brier_and_nll": 2e-6,
            "other_metrics": 1e-12,
        },
        "evaluation_file_sha256": hashes,
        "condition_checks": entries,
    }
    write_json(output, result)
    return result
