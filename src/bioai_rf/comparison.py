"""Aggregate complete, explicitly selected matched-seed research evaluations."""

import csv
import json
import statistics
from pathlib import Path

from bioai_rf.artifacts import file_hashes, write_csv, write_json
from bioai_rf.config import SEEDS, STRATEGIES, ExperimentConfig
from bioai_rf.metrics import ROBUSTNESS_METRICS

MEASURES = (
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "auroc",
    "n",
    "tn",
    "fp",
    "fn",
    "tp",
    "true_normal",
    "true_pneumonia",
    "predicted_normal",
    "predicted_pneumonia",
    "mean_confidence",
    "correct_confidence",
    "incorrect_confidence",
    "confidence_accuracy_gap",
    "ece",
    "brier",
    "negative_log_likelihood",
    "high_confidence_error_frequency",
    "high_confidence_errors",
    "high_confidence_n",
    "high_confidence_coverage",
    "high_confidence_error_rate",
    "high_confidence_fraction_of_errors",
    *[
        f"delta_{metric}{'_pp' if scale == 100 else ''}"
        for metric, scale in ROBUSTNESS_METRICS.items()
    ],
)


def describe(values: list[float | None]) -> dict:
    observed = [value for value in values if value is not None]
    return {
        "n": len(observed),
        "mean": statistics.mean(observed) if observed else None,
        "sd": statistics.stdev(observed) if len(observed) > 1 else None,
    }


def value(row: dict, name: str) -> float | None:
    return float(row[name]) if row[name] not in ("", None) else None


def summarize_matched(runs: dict, groups: dict, measures=MEASURES, *, seeds=SEEDS):
    """Describe within-seed group means and paired strategy differences."""
    seed_rows, differences, aggregate = [], [], []
    for label, conditions in groups.items():
        tag = dict(label) if isinstance(label, tuple) else {"category": label}
        for metric in measures:
            by_strategy = {}
            for strategy in STRATEGIES:
                strategy_values = []
                for seed in seeds:
                    result = [
                        value(runs[strategy, seed][condition], metric) for condition in conditions
                    ]
                    strategy_values.append(statistics.mean(result) if None not in result else None)
                by_strategy[strategy] = strategy_values
                seed_rows.extend(
                    {**tag, "metric": metric, "strategy": strategy, "seed": seed, "value": result}
                    for seed, result in zip(seeds, strategy_values, strict=True)
                )
                aggregate.append(
                    {**tag, "metric": metric, "series": strategy, **describe(strategy_values)}
                )
            matched = [
                b - a if a is not None and b is not None else None
                for a, b in zip(
                    by_strategy["clean"], by_strategy["corruption_augmented"], strict=True
                )
            ]
            differences.extend(
                {**tag, "metric": metric, "seed": seed, "augmented_minus_clean": delta}
                for seed, delta in zip(seeds, matched, strict=True)
            )
            aggregate.append(
                {**tag, "metric": metric, "series": "augmented_minus_clean", **describe(matched)}
            )
    return seed_rows, differences, aggregate


def compare_research(config: ExperimentConfig, directories: list[Path]) -> Path:
    research = Path(config.output).resolve() / "research"
    if len(directories) != 6 or len({path.resolve() for path in directories}) != 6:
        raise ValueError("Pass six distinct research run directories, one per strategy and seed")
    expected_pairs = {(strategy, seed) for strategy in STRATEGIES for seed in SEEDS}
    conditions = [
        ("clean", 0),
        *(
            (category, severity)
            for category in config.dataset.corruptions
            for severity in config.dataset.severities
        ),
    ]
    runs, tracked = {}, {}
    common = None
    for directory in directories:
        run = directory.resolve()
        if run.parent != research:
            raise ValueError("Comparison accepts active research runs only")
        path = run / "evaluation"
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        freeze = json.loads((run / "freeze.json").read_text(encoding="utf-8"))
        expected_digest = file_hashes(run / "checkpoints" / "best.pt")["sha256"]
        identity = (summary.get("strategy"), summary.get("seed"))
        if (
            summary.get("protocol") != config.protocol
            or identity not in expected_pairs
            or identity in runs
            or summary["run_id"] != run.name
            or summary["checkpoint_sha256"] != expected_digest
            or freeze["checkpoint_sha256"] != expected_digest
            or summary["correction_manifest_sha256"] != config.dataset.manifest_sha256
            or summary["prediction_count"] != 9984
            or summary["conditions"] != 16
        ):
            raise ValueError(f"Incompatible or incomplete research evaluation: {run.name}")
        for key in ("initial_model_sha256", "test_protocol", "normalization", "training_signature"):
            if summary[key] != freeze[key]:
                raise ValueError(f"Evaluation provenance differs from freeze: {run.name}")
        signature = summary["training_signature"].copy()
        signature.pop("strategy")
        signature["training"] = {k: v for k, v in signature["training"].items() if k != "seed"}
        agreement = [
            signature,
            summary["test_protocol"],
            summary["normalization"],
            summary["test_archives_sha256"],
        ]
        if common is not None and agreement != common:
            raise ValueError(
                "Compared runs must share training settings, dataset and evaluation protocol"
            )
        common = agreement
        with (path / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        keyed = {(row["corruption"], int(row["severity"])): row for row in rows}
        if len(rows) != len(conditions) or set(keyed) != set(conditions):
            raise ValueError(f"Invalid condition table for {run.name}")
        runs[identity] = keyed
        tracked[identity] = {
            "run_id": run.name,
            "checkpoint_sha256": expected_digest,
            "initial_model_sha256": summary["initial_model_sha256"],
            "confusion_matrices": [
                {k: d[k] for k in ("corruption", "severity", "confusion_matrix")}
                for d in summary["details"]
            ],
        }
    for seed in SEEDS:
        if len({tracked[strategy, seed]["initial_model_sha256"] for strategy in STRATEGIES}) != 1:
            raise ValueError(f"Model initialization is unmatched for seed {seed}")
    groups = {}
    for condition in conditions:
        category, severity = condition
        classification = (
            "clean"
            if not severity
            else "withheld_during_training"
            if category == "contrast_down"
            else "encountered_by_augmented_strategy"
        )
        tag = {"corruption": category, "severity": severity, "training_exposure": classification}
        groups[tuple(tag.items())] = [condition]
    shared = tuple(
        metric
        for metric in MEASURES
        if all(metric in row for run in runs.values() for row in run.values())
    )
    seed_rows, differences, aggregate = summarize_matched(runs, groups, shared)
    output = Path(config.output) / "comparison"
    write_csv(output / "seed_metrics.csv", seed_rows)
    write_csv(output / "matched_strategy_differences.csv", differences)
    write_csv(output / "between_seed_summary.csv", aggregate)
    write_json(
        output / "comparison.json",
        {
            "protocol": config.protocol,
            "seeds": list(SEEDS),
            "predictions": 59_904,
            "underlying_test_positions": 624,
            "variability": "Sample SD over matched trained seeds; image-level uncertainty is in each run.",
            "runs": [
                {"strategy": strategy, "seed": seed, **record}
                for (strategy, seed), record in tracked.items()
            ],
        },
    )
    return output
