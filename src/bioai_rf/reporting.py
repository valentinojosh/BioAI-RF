"""Headless figures and an artifact-grounded research report."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bioai_rf.artifacts import atomic_path
from bioai_rf.config import CORRUPTIONS, PROTOCOL

COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(figure, destination: Path, name: str) -> None:
    try:
        for extension in ("png", "svg"):
            path = destination / f"{name}.{extension}"
            with atomic_path(path) as temporary:
                figure.savefig(temporary, format=extension, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def training_figures(history: list[dict], destination: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    for metric, scale, unit in (("loss", 1, "Cross-entropy"), ("accuracy", 100, "Accuracy (%)")):
        figure, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        for index, (split, label) in enumerate((("train", "Training"), ("val", "Validation"))):
            ax.plot(
                epochs,
                [scale * float(row[f"{split}_{metric}"]) for row in history],
                label=label,
                color=COLORS[index],
                marker=MARKERS[index],
                markersize=3,
            )
        ax.set(title=f"Training and validation {metric}", xlabel="Completed epoch", ylabel=unit)
        if metric == "accuracy":
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
        ax.legend()
        save_figure(figure, destination, f"training_{metric}")


def severity_axis(ax, metrics: list[dict], key: str, label: str) -> None:
    ax.axhline(float(metrics[0][key]) * 100, color="#404040", linestyle=":", label="Clean baseline")
    for (name, display), color, marker in zip(CORRUPTIONS.items(), COLORS, MARKERS, strict=True):
        rows = [row for row in metrics if row["corruption"] == name]
        ax.plot(
            [int(row["severity"]) for row in rows],
            [float(row[key]) * 100 for row in rows],
            color=color,
            marker=marker,
            label=display,
        )
    ax.set(xlabel="Severity (1 = lowest, 5 = highest)", ylabel=label, xticks=range(1, 6))
    if key == "confidence_accuracy_gap":
        ax.axhline(0, color="#c3c3c3", linewidth=1)
        cap = max(5, max(abs(float(row[key])) * 100 for row in metrics) * 1.12)
        ax.set_ylim(-cap, cap)
    else:
        ax.set_ylim(0, 100)


def severity_figures(metrics: list[dict], destination: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout="constrained")
    for ax, (key, label) in zip(
        axes,
        (
            ("accuracy", "Accuracy (%)"),
            ("balanced_accuracy", "Balanced accuracy (%)"),
            ("auroc", "AUROC (%)"),
        ),
        strict=True,
    ):
        severity_axis(ax, metrics, key, label)
        ax.set_title(label.removesuffix(" (%)"))
    axes[0].legend(loc="lower left", fontsize=8)
    figure.suptitle("Classification performance across corruption severity")
    save_figure(figure, destination, "classification")

    for key, label, title in (
        (
            "mean_confidence",
            "Mean predicted-class confidence (%)",
            "Predictive confidence by severity",
        ),
        (
            "confidence_accuracy_gap",
            "Confidence minus accuracy (percentage points)",
            "Confidence–accuracy gap by severity",
        ),
        ("ece", "Expected calibration error (percentage points)", "Calibration error by severity"),
    ):
        figure, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
        severity_axis(ax, metrics, key, label)
        ax.set_title(title)
        ax.legend()
        save_figure(figure, destination, key)

    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")
    for ax, (name, display) in zip(axes, CORRUPTIONS.items(), strict=True):
        rows = [metrics[0], *(row for row in metrics if row["corruption"] == name)]
        levels = [int(row["severity"]) for row in rows]
        for index, (key, label) in enumerate(
            (("mean_confidence", "Confidence"), ("accuracy", "Accuracy"))
        ):
            ax.plot(
                levels,
                [100 * float(row[key]) for row in rows],
                label=label,
                color=COLORS[index],
                marker=MARKERS[index],
            )
        ax.set(
            title=display,
            xticks=range(6),
            ylim=(0, 100),
            xlabel="Severity (0 = clean)",
            ylabel="Percentage (%)",
        )
    axes[0].legend(loc="lower left")
    figure.suptitle("Predictive confidence and observed accuracy")
    save_figure(figure, destination, "confidence_vs_accuracy")


def diagnostic_figures(summary: dict, destination: Path) -> None:
    details = [row for row in summary["details"] if row["severity"] in (0, 5)]
    classes = [name.capitalize() for name in summary["classes"]]
    maximum = max(max(max(row) for row in entry["confusion_matrix"]) for entry in details)
    reliability, calibration_axes = plt.subplots(2, 2, figsize=(8.6, 7.8), layout="constrained")
    confusion_fig, matrices = plt.subplots(2, 2, figsize=(8.6, 7.8), layout="constrained")
    for entry, calibration, confusion in zip(
        details, calibration_axes.flat, matrices.flat, strict=True
    ):
        name = (
            "Clean baseline"
            if not entry["severity"]
            else f"{CORRUPTIONS[entry['corruption']]} · severity 5"
        )
        bins = [bin_ for bin_ in entry["calibration_bins"] if bin_["n"]]
        calibration.plot([0, 100], [0, 100], linestyle=":", color="#444444", linewidth=1)
        calibration.scatter(
            [100 * item["confidence"] for item in bins],
            [100 * item["accuracy"] for item in bins],
            s=[12 + 220 * item["n"] / sum(row["n"] for row in bins) for item in bins],
            color=COLORS[0],
            alpha=0.8,
        )
        calibration.set(
            title=name,
            xlabel="Mean confidence (%)",
            ylabel="Observed accuracy (%)",
            xlim=(0, 101),
            ylim=(0, 101),
            aspect="equal",
        )
        matrix = np.asarray(entry["confusion_matrix"])
        image = confusion.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (row, col), value in np.ndenumerate(matrix):
            color = "white" if value >= 0.52 * maximum else "#121212"
            confusion.text(col, row, str(value), ha="center", va="center", color=color)
        confusion.set(
            title=name,
            xlabel="Predicted class",
            ylabel="True class",
            xticks=range(len(classes)),
            yticks=range(len(classes)),
            xticklabels=classes,
            yticklabels=classes,
        )
    confusion_fig.colorbar(image, ax=list(matrices.flat), shrink=0.75, label="Images")
    confusion_fig.suptitle("Confusion matrices")
    reliability.suptitle("Reliability diagrams · marker area reflects bin occupancy")
    save_figure(confusion_fig, destination, "confusion_matrices")
    save_figure(reliability, destination, "reliability")


def percentage(value: str) -> str:
    return f"{100 * float(value):.2f}%" if value else "Undefined"


def results_text(metrics: list[dict], summary: dict) -> str:
    clean = metrics[0]
    lowest = min(metrics[1:], key=lambda row: float(row["accuracy"]))
    lowest_name = CORRUPTIONS[lowest["corruption"]]
    rows = [
        "| Condition | Severity | Accuracy | Balanced accuracy | Sensitivity | Specificity | AUROC | Mean confidence | ECE | Gap (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        display = CORRUPTIONS.get(row["corruption"], "Clean baseline")
        fields = (
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "auroc",
            "mean_confidence",
            "ece",
        )
        rates = " | ".join(percentage(row[key]) for key in fields)
        rows.append(
            f"| {display} | {row['severity']} | {rates} | {100 * float(row['confidence_accuracy_gap']):+.2f} |"
        )
    summary_lines = []
    for name, display in CORRUPTIONS.items():
        category = [row for row in metrics if row["corruption"] == name]
        first, last = category[0], category[-1]
        summary_lines.append(
            f"- **{display}**. Accuracy changed from {percentage(first['accuracy'])} at severity 1 "
            f"to {percentage(last['accuracy'])} at severity 5. Over the same levels mean confidence "
            f"changed from {percentage(first['mean_confidence'])} to {percentage(last['mean_confidence'])} "
            f"and ECE from {percentage(first['ece'])} to {percentage(last['ece'])}. At severity 5, "
            f"{last['high_confidence_errors']} of {last['high_confidence_n']} high-confidence "
            f"predictions were errors ({percentage(last['high_confidence_error_rate'])})."
        )
    clean_interval = summary["details"][0]["bootstrap"].get("accuracy", {}).get("ci95")
    interval = (
        f" The clean accuracy image-level 95% bootstrap interval was "
        f"{clean_interval[0]:.2%} to {clean_interval[1]:.2%}."
        if clean_interval
        else ""
    )
    pairing = summary["pairing"]
    paired = (
        "Positional matching supported paired image-level summaries."
        if pairing["verified"]
        else "Positional matching left at least one condition with ambiguous image identities. "
        "Clean-to-corruption changes are descriptive, with per-condition intervals."
    )
    if duplicate_count := pairing.get("positions_in_byte_identical_groups", 0):
        paired += (
            f" The clean test array contains {duplicate_count} positions in byte-identical groups."
        )
    gap = float(lowest["delta_confidence_accuracy_gap_pp"])
    if gap > 0:
        interpretation = f"The confidence–accuracy gap widened by {gap:.2f} percentage points"
    elif gap < 0:
        interpretation = f"The confidence–accuracy gap narrowed by {-gap:.2f} percentage points"
    else:
        interpretation = "The confidence–accuracy gap stayed the same"
    return (
        f"The frozen model scored {percentage(clean['accuracy'])} accuracy and "
        f"{percentage(clean['balanced_accuracy'])} balanced accuracy on the clean test split.{interval} "
        f"The lowest observed accuracy was {percentage(lowest['accuracy'])} under {lowest_name.lower()} "
        f"at severity {lowest['severity']}. {interpretation} in that condition relative to the clean baseline.\n\n"
        + "\n".join(rows)
        + "\n\n"
        + "\n".join(summary_lines)
        + f"\n\n{paired} Severity 0 is the clean reference. See the "
        "[condition metrics](evaluation/metrics.csv) and [evaluation summary](evaluation/summary.json) "
        "for the remaining metrics and bootstrap details.\n"
    )


def development_report(
    run_dir: Path, config: dict, history: list[dict], status: dict, preliminary_summary: dict | None
) -> Path:
    title = (
        "Implementation smoke-test diagnostics"
        if config["profile"] == "smoke"
        else f"{config['profile'].capitalize()} training report"
    )
    best = next(row for row in history if int(row["epoch"]) == int(status["best_epoch"]))
    last = history[-1]
    details = ""
    if preliminary_summary:
        from bioai_rf.preliminary import learning_text

        p = preliminary_summary["performance"]
        details = (
            "\n## Learning and numerical behavior\n\n"
            + learning_text(preliminary_summary)
            + f"\n\nProcess wall time was {p['process_wall_seconds']:.2f}s. The median post-first-epoch "
            f"duration was {p['steady_median_seconds']:.2f}s including checkpoint writes. "
            f"Training processed {p['training_images_per_second']:.0f} presentations per second, "
            f"with peak PyTorch allocation of {p['gpu_peak_allocated_mib']:.0f} MiB.\n"
        )
    path = run_dir / "report.md"
    with atomic_path(path) as temporary:
        temporary.write_text(
            f"""# {title}

Run `{run_dir.name}`, strategy `{config["strategy"]}`, seed {config["seed"]}.

Training and checkpoint selection used the corrected development partitions. This report covers
training and clean validation. The validation-loss minimum determines the selected checkpoint.

The run completed {len(history)} epochs with {config["training_samples"]} training and
{config["validation_samples"]} validation images per epoch. Validation loss at the selected epoch
{best["epoch"]} was {float(best["val_loss"]):.4f}. Final validation balanced accuracy was
{percentage(last["val_balanced_accuracy"])}.
{details}
![Training and validation loss](figures/training_loss.png)

[Training and validation accuracy](figures/training_accuracy.png) ·
[Epoch history](training_history.csv) · [Resolved configuration](config.yaml)
""",
            encoding="utf-8",
        )
    return path


def generate_report(run_dir: Path, *, preliminary_summary: dict | None = None) -> Path:
    config = read_json(run_dir / "metadata.json")
    if config.get("protocol") != PROTOCOL or "legacy" in run_dir.resolve().parts:
        raise ValueError("Reports require an active robustness_v2 run")
    history = table(run_dir / "training_history.csv")
    status = read_json(run_dir / "training_status.json")
    evaluation = run_dir / "evaluation"
    figures = run_dir / "figures"
    if config["profile"] != "full" and evaluation.exists():
        raise ValueError("Development reports accept training and validation artifacts only")
    strategy = config["strategy"]
    normalization = config["normalization"]
    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    ):
        training_figures(history, figures)
        if not (evaluation / "summary.json").is_file():
            return development_report(run_dir, config, history, status, preliminary_summary)
        if (evaluation / "summary.json").is_file():
            summary = read_json(evaluation / "summary.json")
            if (
                any(
                    summary.get(key) != config[key]
                    for key in (
                        "protocol",
                        "strategy",
                        "seed",
                        "initial_model_sha256",
                        "correction_manifest_sha256",
                    )
                )
                or summary["run_id"] != run_dir.name
            ):
                raise ValueError("Evaluation does not belong to the current research run")
            metrics = table(evaluation / "metrics.csv")
            severity_figures(metrics, figures)
            diagnostic_figures(summary, figures)
            title = "Evaluating predictive confidence and model robustness under image degradation in pediatric chest radiography"
            abstract = (
                f"We compared one validation-selected ResNet-18 across {summary['conditions']} conditions "
                f"on {summary['underlying_images']} underlying pediatric radiographs. "
                f"The evaluation recorded {summary['prediction_count']:,} predictions. "
                "The benchmark measures the behavior of a model under predefined artificial degradation."
            )
            results = results_text(metrics, summary)
            visual = (
                "![Classification performance across severity](figures/classification.png)\n\n"
                "![Predictive confidence and observed accuracy](figures/confidence_vs_accuracy.png)\n\n"
                "![Reliability diagrams](figures/reliability.png)\n\n"
                "[Mean confidence](figures/mean_confidence.png) · "
                "[Confidence–accuracy gap](figures/confidence_accuracy_gap.png) · "
                "[Calibration error](figures/ece.png) · [Confusion matrices](figures/confusion_matrices.png)"
            )
    best = int(status["best_epoch"])
    validation = next(row for row in history if int(row["epoch"]) == best)
    body = f"""# {title}

Run ID `{run_dir.name}`, strategy `{strategy}`, seed {config["seed"]}.

## Abstract

{abstract}

## Introduction and related research

Image degradation can affect classification accuracy and the interpretation of confidence. MedMNIST+
standardizes multiple imaging datasets and supplies official splits. MedMNIST-C applies modality-specific
corruptions at five severities. The Phase I study uses that benchmark to examine calibration alongside
discrimination and classification, with an exploratory focus on pediatric radiographs.

## Research question and hypothesis

Does controlled Gaussian corruption during training improve robustness and calibration, including
under reduced contrast withheld during both strategies? The planned matched-seed comparison
evaluates both corrupted-image gains and possible clean-image trade-offs.

## Dataset and methodology

The classifier is a randomly initialized ResNet-18 with a two-logit head. All layers train with
unweighted cross-entropy and AdamW. Both strategies use the same corrected development splits and
the same training-only grayscale population moments after division by 255. For this run those
moments were mean {normalization["mean"]:.6f} and standard deviation {normalization["std"]:.6f}.
Normalized grayscale is repeated across three channels.

The validation split selects the lowest-loss checkpoint. The run completed {len(history)} epochs,
used {config["training_samples"]} training and {config["validation_samples"]} validation images per
epoch, and recorded `{status["status"]}` as its stopping state. At epoch {best} the selected validation
loss was {float(validation["val_loss"]):.4f}, accuracy was {percentage(validation["val_accuracy"])},
and balanced accuracy was {percentage(validation["val_balanced_accuracy"])}. See the
[training history](training_history.csv) and [resolved configuration](config.yaml) for run details.

![Training and validation loss over completed epochs](figures/training_loss.png)

[Training and validation accuracy](figures/training_accuracy.png)

## Metrics

Argmax determines the predicted class. Pneumonia is the positive class. AUROC uses the probability of
pneumonia, and balanced accuracy averages sensitivity and specificity. The confidence–accuracy gap
subtracts accuracy from mean predicted-class confidence. ECE weights each equal-width confidence
bin by its sample count. The binary Brier score uses the pneumonia probability. The high-confidence
error rate conditions on the predictions at or above the preset threshold. Coverage and the proportion
of all predictions that were high-confidence errors are recorded separately.

## Results

{results}

{visual}

## Discussion

Severity describes a parameter level within a corruption family. A level of 5 in two families can
produce different absolute changes in the underlying pixel values. Confidence, accuracy, and
calibration each describe a different property of the frozen model. The severity curves should be
read alongside class-sensitive metrics and the class distributions.

## Limitations

This report describes one run on a standardized dataset with artificial degradation.
The data are imbalanced and the model may reflect properties of the source cohort. A test image
appears once per condition, and patient identifiers are unavailable. Image-level bootstrap intervals
are conditional on this checkpoint and cannot account for patient clustering or training-seed
variability. The dataset audit records exact overlap exclusions and near-duplicate screening.
Results are for research and education. Clinical diagnosis and treatment are outside
the study scope.

## Future research and conclusion

Independent cohorts and repeated training seeds would test the stability of the observed results.
The condition-level tables characterize this run under its fixed benchmark and preprocessing
choices. The analysis supports conclusions only within that scope.

## References

- Yang et al. [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8) and [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652).
- Di Salvo et al. [MedMNIST-C paper](https://arxiv.org/abs/2406.17536) and [MedMNIST-C v0.1.0](https://doi.org/10.5281/zenodo.11471504).
- Kermany et al. [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010).
- He et al. [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90).
- Guo et al. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
"""
    report_path = run_dir / "report.md"
    with atomic_path(report_path) as temporary:
        temporary.write_text(body, encoding="utf-8")
    return report_path
