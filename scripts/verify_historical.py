"""Read-only Phase I regression check on the original prediction and bootstrap evidence."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bioai_rf.artifacts import file_hashes, write_json
from bioai_rf.final_verification import CONDITIONS, rows, verify_study
from bioai_rf.phase_i_analysis import make_tables
from bioai_rf.research_control import read_json


def resample_metrics(labels, probabilities, draws):
    predicted = probabilities.argmax(axis=1)
    selected = labels[draws]
    correct = (predicted == labels)[draws]
    confidence = probabilities.max(axis=1)[draws]
    with np.errstate(divide="ignore", invalid="ignore"):
        normal = selected == 0
        balanced = (
            (correct & normal).sum(axis=1) / normal.sum(axis=1)
            + (correct & ~normal).sum(axis=1) / (~normal).sum(axis=1)
        ) / 2
    return {
        "accuracy": correct.mean(axis=1),
        "balanced_accuracy": balanced,
        "mean_confidence": confidence.mean(axis=1),
        "confidence_accuracy_gap": confidence.mean(axis=1) - correct.mean(axis=1),
    }


def verify(repo: Path, *, check_checkpoints: bool) -> dict:
    stage = repo / "outputs/robustness_v2/final_evaluation"
    proof = read_json(stage / "preflight.json")
    curated = repo / "results/phase_i"
    if proof["experiment_id"] != "rf-c4968a007d":
        raise ValueError("Unexpected historical Phase I experiment")
    with TemporaryDirectory(prefix="bioai-preserved-evidence-") as temp:
        output = Path(temp)
        score = verify_study(
            repo, proof, output / "verification.json", check_checkpoints=check_checkpoints
        )
        make_tables(output, score)
        tables = list(output.glob("*.csv"))
        if len(tables) != 8 or any(
            file.read_text(encoding="utf-8") != (curated / file.name).read_text(encoding="utf-8")
            for file in tables
        ):
            raise ValueError("Historical matched comparisons differ from the published tables")
    expected = {
        (r["strategy"], int(r["seed"]), r["corruption"], int(r["severity"]), r["metric"]): r
        for r in rows(curated / "bootstrap_intervals.csv")
    }
    draws = np.random.default_rng(903).integers(624, size=(1000, 624))
    maximum, count, severe = 0.0, 0, None
    for model in proof["models"]:
        evaluation = repo / model["run_dir"] / "evaluation"
        predictions = rows(evaluation / "predictions.csv")
        original = read_json(evaluation / "summary.json")["details"]
        for index, (category, severity) in enumerate(CONDITIONS):
            condition = predictions[index * 624 : (index + 1) * 624]
            labels = np.array([int(r["true_class"]) for r in condition])
            probabilities = np.array(
                [
                    [float(r["probability_class_0"]), float(r["probability_class_1"])]
                    for r in condition
                ]
            )
            for metric, distribution in resample_metrics(labels, probabilities, draws).items():
                published = expected[model["strategy"], model["seed"], category, severity, metric]
                recorded = original[index]["bootstrap"][metric]
                valid = distribution[np.isfinite(distribution)]
                interval = np.quantile(valid, [0.025, 0.975])
                bounds = [float(published[key]) for key in ("lower", "upper")]
                difference = float(np.max(np.abs(interval - bounds)))
                if (
                    bounds != recorded["ci95"]
                    or int(published["valid_replicates"]) != recorded["valid_replicates"]
                    or len(valid) != recorded["valid_replicates"]
                    or difference > 2e-7
                ):
                    raise ValueError(
                        f"Historical bootstrap differs for {model['run_id']}/{category}/{severity}/{metric}"
                    )
                maximum = max(maximum, difference)
                count += 1
            if (
                model["strategy"] == "corruption_augmented"
                and model["seed"] == 42
                and (category, severity) == ("contrast_down", 5)
            ):
                from bioai_rf.final_verification import independent_metrics

                result, _ = independent_metrics(labels, probabilities)
                severe = {
                    name: result[name]
                    for name in ("tn", "fp", "fn", "tp", "auroc", "balanced_accuracy")
                }
    if count != len(expected) or severe is None or (severe["tn"], severe["tp"]) != (2, 390):
        raise ValueError("Historical bootstrap coverage or severe-contrast counts differ")
    return {
        "experiment_id": proof["experiment_id"],
        "verified": True,
        "predictions": score["predictions"],
        "model_conditions": score["model_conditions"],
        "maximum_condition_discrepancies": score["maximum_absolute_discrepancies"],
        "comparison_tables_byte_consistent_after_line_endings": len(tables),
        "bootstrap_intervals": count,
        "maximum_bootstrap_endpoint_discrepancy": maximum,
        "checkpoint_files_checked": check_checkpoints,
        "approved_dataset_manifest_sha256": file_hashes(
            repo / "data/manifests/pneumonia-corrected.json"
        )["sha256"],
        "seed_42_augmented_severity_five_contrast": severe,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-checkpoints", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="optional destination for separate verification evidence"
    )
    args = parser.parse_args()
    result = verify(Path.cwd(), check_checkpoints=args.check_checkpoints)
    if args.output is not None:
        if args.output.exists():
            raise ValueError("Choose a new output path for this verification record")
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
