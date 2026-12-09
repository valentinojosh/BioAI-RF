"""Build Phase I comparison tables and figures from verified evaluation outputs."""

import math
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from bioai_rf.artifacts import file_hashes, write_csv, write_json
from bioai_rf.comparison import summarize_matched
from bioai_rf.config import CORRUPTIONS, SEEDS, STRATEGIES, load_config
from bioai_rf.final_verification import CONDITIONS, FLOAT32_METRICS
from bioai_rf.research_control import read_json
from bioai_rf.verification import write_text

CATEGORIES = {
    "clean": (("clean", 0),),
    **{name: tuple((name, severity) for severity in range(1, 6)) for name in CORRUPTIONS},
    "encountered": tuple(
        key for key in CONDITIONS if key[0] in ("gaussian_noise", "gaussian_blur")
    ),
    "all_corrupted": CONDITIONS[1:],
}
SERIES = (*STRATEGIES, "augmented_minus_clean")
SUMMARY_LABELS = {
    "clean": "Clean",
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "contrast_down": "Withheld reduced contrast",
    "encountered": "Encountered families",
    "all_corrupted": "All corrupted",
}


def summary_markdown(category_rows):
    metrics = {(r["category"], r["metric"], r["series"]): r for r in category_rows}
    lines = [
        "# Phase I results at a glance",
        "",
        "Six frozen ResNet-18 checkpoints, three matched seed pairs, 624 test positions, "
        "16 conditions per model. Family means give each severity equal weight. "
        "The difference is augmented minus clean training. ± is sample SD across seeds.",
        "",
        "| Condition | Clean balanced accuracy | Augmented balanced accuracy | Difference (pp) | AUROC difference |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for category in CATEGORIES:
        clean, augmented, difference = [
            metrics[category, "balanced_accuracy", series] for series in SERIES
        ]
        auc = metrics[category, "auroc", SERIES[-1]]["mean"]
        lines.append(
            f"| {SUMMARY_LABELS[category]} | {clean['mean']:.2%} ± {100 * clean['sd']:.2f} pp | "
            f"{augmented['mean']:.2%} ± {100 * augmented['sd']:.2f} pp | {100 * difference['mean']:+.2f} | {auc:+.4f} |"
        )
    return "\n".join(
        [
            *lines,
            "",
            "See the [scientific report](report.md) for predictive reliability, severe conditions, and limitations.",
            "",
        ]
    )


def verify_aggregate(summary, pairs, independent, groups, labels):
    """Cross-check produced aggregates from the independently recomputed condition vectors."""
    pair_columns = {
        (*tuple(row[k] for k in labels), row["metric"], row["seed"]): row["augmented_minus_clean"]
        for row in pairs
    }
    maximum = 0.0
    for record in summary:
        group = tuple(record[name] for name in labels)
        metric = record["metric"]
        estimates = np.array(
            [
                [
                    np.mean(
                        np.array(
                            [independent[strategy, seed][key][metric] for key in groups[group]],
                            dtype=float,
                        )
                    )
                    for seed in SEEDS
                ]
                for strategy in STRATEGIES
            ]
        )
        estimates = np.vstack((estimates, estimates[1] - estimates[0]))
        selected = estimates[SERIES.index(record["series"])]
        valid = selected[np.isfinite(selected)]
        if record["n"] != len(valid):
            raise ValueError(f"Aggregate valid-seed count differs for {group} {metric}")
        tolerance = 5e-6 if metric in FLOAT32_METRICS else 1e-12
        comparisons = [
            (record["mean"], float(valid.mean()) if len(valid) else None),
            (record["sd"], float(valid.std(ddof=1)) if len(valid) > 1 else None),
        ]
        if record["series"] == SERIES[-1]:
            comparisons.extend(
                (pair_columns[(*group, metric, seed)], float(v) if np.isfinite(v) else None)
                for seed, v in zip(SEEDS, selected, strict=True)
            )
        for actual, expected in comparisons:
            if actual is None and expected is None:
                continue
            if (
                actual is None
                or expected is None
                or not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance)
            ):
                raise ValueError(f"Independent aggregate mismatch for {group} {metric}")
            maximum = max(maximum, abs(actual - expected))
    return maximum


def make_tables(output, verification):
    start = perf_counter()
    recorded, independent = {}, {}
    for row in verification["condition_checks"]:
        identity, condition = (row["strategy"], row["seed"]), (row["corruption"], row["severity"])
        recorded.setdefault(identity, {})[condition] = row["recorded"]
        independent.setdefault(identity, {})[condition] = row["recalculated"]
    measures = tuple(next(iter(recorded.values()))[("clean", 0)])
    condition_groups = {(("corruption", c), ("severity", s)): ((c, s),) for c, s in CONDITIONS}
    seed, differences, between = summarize_matched(recorded, condition_groups, measures)
    cat_seed, cat_diff, category = summarize_matched(recorded, CATEGORIES, measures)
    first = verify_aggregate(
        between,
        differences,
        independent,
        {(c, s): [(c, s)] for c, s in CONDITIONS},
        ("corruption", "severity"),
    )
    second = verify_aggregate(
        category, cat_diff, independent, {(k,): v for k, v in CATEGORIES.items()}, ("category",)
    )
    changes, severe = [], []
    for (strategy, random_seed), run in recorded.items():
        baseline = run["clean", 0]
        independently_computed = independent[strategy, random_seed]
        for (corruption, severity), scores in run.items():
            if not severity:
                continue
            identity = dict(
                strategy=strategy, seed=random_seed, corruption=corruption, severity=severity
            )
            for metric in measures:
                clean, corrupted = baseline[metric], scores[metric]
                change = corrupted - clean if clean is not None and corrupted is not None else None
                a = independently_computed["clean", 0][metric]
                b = independently_computed[corruption, severity][metric]
                if (change is None) != (a is None or b is None) or (
                    change is not None
                    and abs(change - (b - a)) > (4e-6 if metric in FLOAT32_METRICS else 1e-12)
                ):
                    raise ValueError(f"Independent degradation mismatch for {identity}, {metric}")
                changes.append(
                    {
                        **identity,
                        "metric": metric,
                        "clean_value": clean,
                        "corrupted_value": corrupted,
                        "corrupted_minus_clean": change,
                    }
                )
            if severity == 5:
                concentration = (
                    max(scores["predicted_normal"], scores["predicted_pneumonia"]) / scores["n"]
                )
                severe.append(
                    {
                        **identity,
                        **scores,
                        "dominant_prediction_fraction": concentration,
                        "prediction_concentration": "single_class"
                        if concentration == 1
                        else "near_single_class"
                        if concentration >= 0.99
                        else "below_99_percent",
                    }
                )
    for name, records in (
        ("seed_metrics", seed),
        ("matched_strategy_differences", differences),
        ("between_seed_summary", between),
        ("category_seed_metrics", cat_seed),
        ("category_matched_differences", cat_diff),
        ("category_summary", category),
        ("clean_to_corrupted_changes", changes),
        ("severity_five", severe),
    ):
        write_csv(output / f"{name}.csv", records)
    write_json(
        output / "verification_summary.json",
        {
            **{
                key: verification[key]
                for key in (
                    "verified",
                    "predictions",
                    "model_conditions",
                    "checkpoint_hashes_unchanged",
                    "maximum_absolute_discrepancies",
                    "undefined_values_match",
                    "tolerances",
                )
            },
            "aggregate_verified": True,
            "maximum_aggregate_discrepancy": max(first, second),
            "verified_aggregate_rows": len(between) + len(category),
            "verified_degradation_rows": len(changes),
            "comparison_seconds": perf_counter() - start,
        },
    )
    return recorded, between, cat_diff


def analyze(repo: Path, stage: Path, output: Path) -> None:
    from bioai_rf.phase_i_figures import figures

    proof = read_json(stage / "preflight.json")
    verification = read_json(stage / "metric_verification.json")
    if not verification["verified"] or verification["experiment_id"] != proof["experiment_id"]:
        raise ValueError("A verified definitive evaluation is required")
    output.mkdir(parents=True, exist_ok=True)
    # Bind the analyses to the verified bytes, including calibration and bootstrap records.
    for model in proof["models"]:
        evaluation = repo / model["run_dir"] / "evaluation"
        for file, digest in verification["evaluation_file_sha256"][model["run_id"]].items():
            if file_hashes(evaluation / file)["sha256"] != digest:
                raise ValueError(f"Evaluation evidence changed for {model['run_id']}: {file}")
    runs, between, matched = make_tables(output, verification)
    bootstrap, calibration = [], {}
    for model in proof["models"]:
        identity = {key: model[key] for key in ("strategy", "seed")}
        summary = read_json(repo / model["run_dir"] / "evaluation/summary.json")
        calibration[model["strategy"], model["seed"]] = {}
        for condition in summary["details"]:
            tag = {key: condition[key] for key in ("corruption", "severity")}
            calibration[model["strategy"], model["seed"]][tag["corruption"], tag["severity"]] = (
                condition["calibration_bins"]
            )
            for metric, item in condition["bootstrap"].items():
                bootstrap.append(
                    {
                        **identity,
                        **tag,
                        "metric": metric,
                        "lower": item["ci95"][0],
                        "upper": item["ci95"][1],
                        "valid_replicates": item["valid_replicates"],
                    }
                )
    write_csv(output / "bootstrap_intervals.csv", bootstrap)
    epoch_zero = read_json(stage / "epoch_zero.json")
    write_json(output / "epoch_zero.json", epoch_zero)
    write_json(
        output / "provenance.json",
        {
            "experiment_id": proof["experiment_id"],
            "configuration": proof["configuration"],
            "dataset_archives": proof["dataset"]["files"],
            "pairing": proof["dataset"]["pairing"],
            "models": proof["models"],
            "training_commit": "d639e24b77fe22f7804ba77207225f898d42cdaa",
        },
    )
    start = perf_counter()
    figures(output / "figures", runs, between, matched, calibration, epoch_zero)
    for name in (
        "learning_curves",
        "validation_curves",
        "optimizer_and_timing",
        "augmentation_exposure",
    ):
        for suffix in ("png", "svg"):
            copyfile(
                stage.parent / "research_execution/figures" / f"{name}.{suffix}",
                output / "figures" / f"training_{name}.{suffix}",
            )
    normalize_svg_whitespace(output / "figures")
    figure_seconds = perf_counter() - start
    start = perf_counter()
    from bioai_rf.final_verification import rows

    category_rows = [
        {
            **row,
            "mean": float(row["mean"]) if row["mean"] else None,
            "sd": float(row["sd"]) if row["sd"] else None,
        }
        for row in rows(output / "category_summary.csv")
    ]
    write_text(output / "summary.md", summary_markdown(category_rows))
    write_json(
        stage / "analysis_timing.json",
        {
            "figure_seconds": figure_seconds,
            "summary_render_seconds": perf_counter() - start,
            "comparison_seconds": read_json(output / "verification_summary.json")[
                "comparison_seconds"
            ],
        },
    )


def main() -> None:
    repo = Path.cwd()
    config = load_config(repo / "configs/pneumonia.yaml")
    analyze(repo, Path(config.output) / "final_evaluation", repo / "results/phase_i")


def normalize_svg_whitespace(directory: Path) -> None:
    for path in directory.glob("*.svg"):
        # Matplotlib places trailing whitespace on wrapped SVG path commands.
        lines = path.read_text(encoding="utf-8").splitlines()
        write_text(path, "\n".join(line.rstrip() for line in lines) + "\n")


if __name__ == "__main__":
    main()
