"""Descriptive diagnostics based on the frozen Phase I records."""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from bioai_rf.artifacts import file_hashes
from bioai_rf.final_verification import CONDITIONS
from bioai_rf.runtime import epoch_order

STAGE = Path("outputs/robustness_v2/final_evaluation")
MANIFEST = Path("data/manifests/pneumonia-corrected.json")
FAMILIES = ("gaussian_noise", "gaussian_blur", "contrast_down")
GAUSSIANS = FAMILIES[:2]
SEEDS = (42, 123, 456)
STRATEGIES = ("clean", "corruption_augmented")
SAMPLE_SEED = 20261207
SEVERE = (("clean", 0), *((family, 5) for family in FAMILIES))


def read_json(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def emit(directory, name, rows):
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verified_sources(repo):
    protected = read_json(repo / "outputs/framework_review/preservation_before.json")[
        "protected_files"
    ]
    proof = read_json(repo / STAGE / "preflight.json")
    models = proof["models"]
    if (
        proof["experiment_id"] != "rf-c4968a007d"
        or {(m["strategy"], m["seed"]) for m in models}
        != {(strategy, seed) for strategy in STRATEGIES for seed in SEEDS}
        or len(models) != 6
    ):
        raise ValueError("Unexpected historical experiment")
    sources = [
        STAGE / "preflight.json",
        MANIFEST,
        Path("configs/pneumonia.yaml"),
        Path("docs/analysis-plan.md"),
    ]
    for model in models:
        run = Path(model["run_dir"])
        if run.parent != Path("outputs/robustness_v2/research") or run.name != model["run_id"]:
            raise ValueError("Unexpected historical run path")
        sources.extend(
            run / name
            for name in ("training_history.csv", "augmentation.json", "evaluation/predictions.csv")
        )
    identities = {}
    for source in sources:
        name = source.as_posix()
        digest = file_hashes(repo / source)["sha256"]
        if name in protected and protected[name] != digest:
            review_manifest = repo / "REVIEW_MANIFEST.json"
            if source != STAGE / "preflight.json" or not review_manifest.is_file():
                raise ValueError(f"Historical identity differs: {name}")
            # Only the final review's preflight copy is redacted; all numerical source files
            # continue to use their original protected hashes.
            review = read_json(review_manifest)
            if review.get("review_stage") != "retrospective" or review["files"].get(name) != digest:
                raise ValueError(f"Historical identity differs: {name}")
        if name not in protected and name != "docs/analysis-plan.md":
            raise ValueError(f"Historical identity missing: {name}")
        identities[name] = digest
    return models, identities


def exposure_codes(strategy, seed, epoch, size, original=0.5, noise=0.25):
    """0 denotes original, 1–5 noise, 6–10 blur."""
    code = np.zeros(size, dtype=int)
    if strategy == STRATEGIES[1]:
        draw = np.random.default_rng(np.random.SeedSequence([seed, epoch, 101])).random(size)
        transformed = draw >= original
        severity = np.random.default_rng(np.random.SeedSequence([seed, epoch, 102]))
        code[transformed] = severity.integers(1, 6, size=int(transformed.sum()))
        code[draw >= original + noise] += 5
    return code


def exposure_row(keys, counts):
    total = int(counts.sum())
    original, noise, blur = int(counts[0]), int(counts[1:6].sum()), int(counts[6:].sum())
    return {
        **keys,
        "presentations": total,
        "original": original,
        "gaussian_noise": noise,
        "gaussian_blur": blur,
        "original_fraction": original / total,
        "noise_fraction": noise / total,
        "blur_fraction": blur / total,
        **{
            f"{family}_{severity}": int(counts[offset + severity])
            for family, offset in zip(GAUSSIANS, (0, 5), strict=True)
            for severity in range(1, 6)
        },
    }


def reconstruct(history, recorded, train_indices, raw_labels, model, options, batch_size):
    if len(history) != len(recorded) or len(history) != model["completed_epochs"]:
        raise ValueError("Historical epoch coverage differs")
    output, aggregate = [], np.zeros((2, 11), dtype=int)
    for epoch, (row, logged) in enumerate(zip(history, recorded, strict=True), 1):
        indices = train_indices[epoch_order(len(train_indices), model["seed"], epoch)]
        digest = sha256(json.dumps(indices.tolist()).encode()).hexdigest()
        codes = exposure_codes(
            model["strategy"],
            model["seed"],
            epoch,
            len(indices),
            options.original_probability,
            options.noise_probability,
        )
        counts = np.bincount(11 * raw_labels[indices] + codes, minlength=22).reshape(2, 11)
        combined = counts.sum(axis=0)
        expected = logged["counts"]
        if (
            epoch != int(row["epoch"])
            or epoch != logged["epoch"]
            or digest != row["sample_order_sha256"]
            or len(indices) != int(row["train_samples"])
            or (len(indices) + batch_size - 1) // batch_size != int(row["train_batches"])
            or len(indices) != logged["presentations"]
            or logged["errors"]
            or int(combined[0]) != expected["original"]
            or int(combined[1:6].sum()) != expected["gaussian_noise"]
            or int(combined[6:].sum()) != expected["gaussian_blur"]
            or combined[1:6].tolist() != logged["severity_counts_1_to_5"]["gaussian_noise"]
            or combined[6:].tolist() != logged["severity_counts_1_to_5"]["gaussian_blur"]
        ):
            raise ValueError(f"Exposure did not reconcile: {model['run_id']} epoch {epoch}")
        aggregate += counts
        for label in (0, 1):
            output.append(
                exposure_row(
                    {
                        "strategy": model["strategy"],
                        "seed": model["seed"],
                        "epoch": epoch,
                        "true_class": label,
                        "sample_order_sha256": digest,
                        "last_batch_size": len(indices) % batch_size or batch_size,
                    },
                    counts[label],
                )
            )
    return output, aggregate


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean_if_any(values):
    return float(values.mean()) if len(values) else None


def class_metrics(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    high = confidence >= 0.90
    tn, fp, fn, tp = np.bincount(2 * labels + predictions, minlength=4).tolist()
    susceptibility = tp / (tp + fn)
    specificity = tn / (tn + fp)
    errors = ~correct
    output = {
        "n": len(labels),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "sensitivity": susceptibility,
        "specificity": specificity,
        "balanced_accuracy": (susceptibility + specificity) / 2,
        "accuracy": float(correct.mean()),
        "false_positive_rate": 1 - specificity,
        "false_negative_rate": 1 - susceptibility,
        "predicted_pneumonia_fraction": float(predictions.mean()),
        "predicted_normal_fraction": float((predictions == 0).mean()),
        "auroc": roc_auc_score(labels, probabilities[:, 1]),
        "high_confidence_n": int(high.sum()),
        "high_error_n": int((high & errors).sum()),
        "high_error_per_all": float((high & errors).mean()),
        "high_error_per_high": ratio(int((high & errors).sum()), int(high.sum())),
        "high_error_per_error": ratio(int((high & errors).sum()), int(errors.sum())),
    }
    for label, name in enumerate(("normal", "pneumonia")):
        mask = labels == label
        incorrect = mask & errors
        selected = probabilities[mask, 1]
        output.update(
            {
                f"{name}_n": int(mask.sum()),
                f"{name}_high_error_n": int((incorrect & high).sum()),
                f"{name}_high_error_per_class": ratio(
                    int((incorrect & high).sum()), int(mask.sum())
                ),
                f"{name}_high_error_per_class_error": ratio(
                    int((incorrect & high).sum()), int(incorrect.sum())
                ),
                f"{name}_mean_correct_confidence": mean_if_any(confidence[mask & correct]),
                f"{name}_mean_incorrect_confidence": mean_if_any(confidence[incorrect]),
                f"{name}_median_pneumonia_probability": float(np.median(selected)),
                f"{name}_pneumonia_probability_at_least_099": float((selected >= 0.99).mean()),
                f"{name}_pneumonia_probability_at_most_001": float((selected <= 0.01).mean()),
            }
        )
    return output


def analyze_predictions(path, model, official_labels):
    sections = defaultdict(list)
    for row in records(path):
        if (
            row["run_id"] != model["run_id"]
            or row["seed"] != str(model["seed"])
            or row["strategy"] != model["strategy"]
            or row["checkpoint_sha256"] != model["best_sha256"]
        ):
            raise ValueError("Prediction provenance differs")
        sections[row["corruption"], int(row["severity"])].append(row)
    if set(sections) != set(CONDITIONS):
        raise ValueError("Prediction condition coverage differs")
    metrics, series = [], {}
    for (family, severity), rows in sections.items():
        labels = np.array([int(r["true_class"]) for r in rows])
        probability = np.array([[float(r[f"probability_class_{j}"]) for j in (0, 1)] for r in rows])
        if (
            not np.array_equal(labels, official_labels)
            or [int(r["position"]) for r in rows] != list(range(len(official_labels)))
            or not np.isfinite(probability).all()
            or not np.allclose(probability.sum(axis=1), 1, atol=2e-7, rtol=0)
            or not np.array_equal(
                probability.argmax(axis=1), [int(r["predicted_class"]) for r in rows]
            )
            or not np.array_equal(probability.max(axis=1), [float(r["confidence"]) for r in rows])
        ):
            raise ValueError("Prediction data differs from frozen decisions")
        key = {
            "strategy": model["strategy"],
            "seed": model["seed"],
            "corruption": family,
            "severity": severity,
        }
        metrics.append({**key, **class_metrics(labels, probability)})
        if (family, severity) in SEVERE:
            series[model["strategy"], model["seed"], family, severity] = (labels, probability[:, 1])
    return metrics, series


def relative_reduction(reference_pp, alternative_pp):
    return 100 * (reference_pp - alternative_pp) / reference_pp if reference_pp > 0.1 else None


def degradation(metrics):
    ba = {
        (r["strategy"], r["seed"], r["corruption"], r["severity"]): r["balanced_accuracy"]
        for r in metrics
    }
    losses, pairs, summary = [], [], []
    for family in FAMILIES:
        for severity in (*range(1, 6), "mean"):
            rows = []
            for seed in SEEDS:
                row = {"corruption": family, "severity": severity, "seed": seed}
                levels = range(1, 6) if severity == "mean" else (severity,)
                for strategy, prefix in zip(STRATEGIES, ("clean", "augmented"), strict=True):
                    baseline = 100 * ba[strategy, seed, "clean", 0]
                    corrupted = 100 * np.mean([ba[strategy, seed, family, n] for n in levels])
                    loss = baseline - corrupted
                    losses.append(
                        {
                            "strategy": strategy,
                            "seed": seed,
                            "corruption": family,
                            "severity": severity,
                            "baseline_pct": baseline,
                            "corrupted_pct": corrupted,
                            "degradation_pp": loss,
                        }
                    )
                    row.update(
                        {
                            f"{prefix}_baseline_pct": baseline,
                            f"{prefix}_corrupted_pct": corrupted,
                            f"{prefix}_degradation_pp": loss,
                        }
                    )
                row["advantage_pp"] = row["clean_degradation_pp"] - row["augmented_degradation_pp"]
                rows.append(row)
            pairs.extend(rows)
            means = {key: float(np.mean([row[key] for row in rows])) for key in tuple(rows[0])[3:]}
            sd = {key + "_sd": float(np.std([row[key] for row in rows], ddof=1)) for key in means}
            summary.append(
                {
                    "corruption": family,
                    "severity": severity,
                    **means,
                    **sd,
                    "seeds_favoring_augmented": sum(row["advantage_pp"] > 0 for row in rows),
                    "relative_reduction_pct": relative_reduction(
                        means["clean_degradation_pp"], means["augmented_degradation_pp"]
                    ),
                }
            )
    return losses, pairs, summary


def checkpoint_summary(history, model, test_ba):
    first, final = history[0], history[-1]
    best = min(history, key=lambda row: float(row["val_loss"]))
    highest = max(history, key=lambda row: float(row["val_balanced_accuracy"]))
    if (
        int(best["epoch"]) != model["best_epoch"]
        or float(best["val_loss"]) != model["best_val_loss"]
    ):
        raise ValueError("Selected checkpoint does not match strict minimum validation loss")
    metrics = (
        "train_loss",
        "val_loss",
        "val_balanced_accuracy",
        "val_auroc",
        "val_sensitivity",
        "val_specificity",
        "learning_rate",
        "next_learning_rate",
    )
    return {
        "strategy": model["strategy"],
        "seed": model["seed"],
        "run_id": model["run_id"],
        "selected_epoch": best["epoch"],
        "max_val_ba_epoch": highest["epoch"],
        "max_val_ba": float(highest["val_balanced_accuracy"]),
        "last_epoch": final["epoch"],
        "completion_reason": model["completion_reason"],
        "clean_test_ba": test_ba,
        "selected_val_minus_clean_test_pp": 100 * (float(best["val_balanced_accuracy"]) - test_ba),
        "scheduled_updates": sum(int(r["scheduled_train_batches"]) for r in history),
        "successful_updates": sum(int(r["successful_optimizer_updates"]) for r in history),
        "skipped_updates": sum(int(r["amp_skipped_batches"]) for r in history),
        "lr_reductions": sum(
            float(r["next_learning_rate"]) < float(r["learning_rate"]) for r in history
        ),
        **{
            f"{stage}_{metric}": float(row[metric])
            for stage, row in (("first", first), ("selected", best), ("last", final))
            for metric in metrics
        },
    }


def historical_diagnostics(repo, directory, models, raw_labels, official_labels, options):
    train_indices = np.array(read_json(repo / MANIFEST)["indices"]["train"])
    all_exposure, combined_exposure, all_metrics, checkpoints, curves, probabilities = (
        [],
        [],
        [],
        [],
        [],
        {},
    )
    counts = {strategy: np.zeros((2, 11), dtype=int) for strategy in STRATEGIES}
    for model in models:
        run = repo / model["run_dir"]
        history = records(run / "training_history.csv")
        exposure, totals = reconstruct(
            history,
            read_json(run / "augmentation.json")["epochs"],
            train_indices,
            raw_labels,
            model,
            options.augmentation,
            options.training.batch_size,
        )
        all_exposure.extend(exposure)
        strategy, seed = model["strategy"], model["seed"]
        counts[strategy] += totals
        combined_exposure.extend(
            exposure_row({"strategy": strategy, "seed": seed, "true_class": label}, totals[label])
            for label in (0, 1)
        )
        metrics, series = analyze_predictions(
            run / "evaluation/predictions.csv", model, official_labels
        )
        all_metrics.extend(metrics)
        probabilities.update(series)
        original = next(row for row in metrics if row["corruption"] == "clean")
        checkpoints.append(checkpoint_summary(history, model, original["balanced_accuracy"]))
        curves.extend({"strategy": strategy, "seed": seed, **row} for row in history)
    combined_exposure.extend(
        exposure_row({"strategy": strategy, "seed": "all", "true_class": label}, totals[label])
        for strategy, totals in counts.items()
        for label in (0, 1)
    )
    losses, pairs, summary = degradation(all_metrics)
    labels, prob = probabilities["corruption_augmented", 42, "contrast_down", 5]
    fpr, tpr, _ = roc_curve(labels, prob, drop_intermediate=False)
    grids = np.linspace(0, 1, 101)
    probability_summary = [
        {
            "strategy": strategy,
            "seed": seed,
            "corruption": family,
            "severity": severity,
            "true_class": label,
            "probability": point,
            "count_le_probability": int((subset <= point).sum()),
            "fraction_le_probability": float((subset <= point).mean()),
            "n": len(subset),
        }
        for (strategy, seed, family, severity), (truth, values) in probabilities.items()
        for label in (0, 1)
        for subset in (values[truth == label],)
        for point in grids
    ]
    for name, rows in (
        ("exposure_by_epoch", all_exposure),
        ("exposure_summary", combined_exposure),
        ("class_metrics", all_metrics),
        ("degradation_by_model", losses),
        ("degradation_matched", pairs),
        ("degradation_summary", summary),
        ("probability_ecdf", probability_summary),
        ("checkpoint_selection", checkpoints),
        ("training_curves", curves),
        (
            "severe_contrast_roc",
            [
                {"false_positive_rate": x, "true_positive_rate": y}
                for x, y in zip(fpr, tpr, strict=True)
            ],
        ),
    ):
        emit(directory, name, rows)
