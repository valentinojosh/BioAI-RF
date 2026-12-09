"""Publication figures for the verified Phase I comparison."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from bioai_rf.config import SEEDS, STRATEGIES
from bioai_rf.reporting import plt, save_figure

COLORS = {"clean": "#0072B2", "corruption_augmented": "#B34E13"}
LABELS = {"clean": "Clean training", "corruption_augmented": "Augmented training"}
FAMILIES = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "contrast_down": "Reduced contrast (withheld)",
}
SEED_MARKERS = ("o", "s", "^")


def curve_grid(directory, name, specifications, intervals):
    fig, axes = plt.subplots(
        len(specifications),
        3,
        figsize=(12, 2.65 * len(specifications) + 0.8),
        squeeze=False,
        layout="constrained",
        sharey=name == "confidence",
    )
    for i, (metric, label, proportion) in enumerate(specifications):
        for j, (category, title) in enumerate(FAMILIES.items()):
            ax = axes[i, j]
            for strategy in STRATEGIES:
                series = [
                    intervals[c, s, metric, strategy]
                    for c, s in [("clean", 0), *((category, s) for s in range(1, 6))]
                ]
                means = np.array([row["mean"] for row in series], dtype=float)
                sd = np.array([row["sd"] for row in series], dtype=float)
                ax.plot(
                    range(6),
                    means,
                    color=COLORS[strategy],
                    marker="o",
                    markersize=3,
                    label=LABELS[strategy],
                )
                ax.fill_between(
                    range(6), means - sd, means + sd, color=COLORS[strategy], alpha=0.14
                )
            ax.set_xticks(range(6), ("Clean", "1", "2", "3", "4", "5"))
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(label)
            if i == len(specifications) - 1:
                ax.set_xlabel("Official severity")
            if proportion:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if metric == "confidence_accuracy_gap":
                ax.axhline(0, color="0.6", lw=0.8)
            ax.grid(alpha=0.2)
        if name != "confidence":
            bounds = [ax.get_ylim() for ax in axes[i]]
            lower, upper = min(a for a, _ in bounds), max(b for _, b in bounds)
            if proportion and metric != "confidence_accuracy_gap" or metric == "auroc":
                lower, upper = max(0, lower), min(1, upper)
            for ax in axes[i]:
                ax.set_ylim(lower, upper)
    if name == "confidence":
        lower, upper = axes[0, 0].get_ylim()
        axes[0, 0].set_ylim(max(0, lower), min(1, upper))
    axes[0, 0].legend(loc="best", fontsize=7, title="Shading is ±1 seed SD", title_fontsize=7)
    save_figure(fig, directory, name)


def reliability_figures(directory, calibration, runs):
    cases = [("clean", 0), *((family, 5) for family in FAMILIES)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.8), layout="constrained")
    for ax, condition in zip(axes.flat, cases, strict=True):
        ax.plot([0.5, 1], [0.5, 1], c=".5", ls="--", lw=1)
        for strategy in STRATEGIES:
            for seed in SEEDS:
                active = [row for row in calibration[strategy, seed][condition] if row["n"]]
                x, y = [row["confidence"] for row in active], [row["accuracy"] for row in active]
                ax.plot(x, y, color=COLORS[strategy], alpha=0.32, lw=0.8)
                ax.scatter(
                    x,
                    y,
                    s=[8 + row["n"] / 11 for row in active],
                    color=COLORS[strategy],
                    alpha=0.40,
                    marker=SEED_MARKERS[SEEDS.index(seed)],
                )
        title = "Clean" if condition[1] == 0 else f"{FAMILIES[condition[0]]}, severity 5"
        ax.set(
            title=title,
            xlim=(0.49, 1.02),
            ylim=(-0.02, 1.02),
            xlabel="Mean confidence in bin",
            ylabel="Observed accuracy in bin",
        )
        ax.grid(alpha=0.2)
    axes[0, 0].legend(
        handles=[
            *[Line2D([0], [0], color=COLORS[s], label=LABELS[s]) for s in STRATEGIES],
            *[
                Line2D([0], [0], color=".35", marker=marker, ls="none", label=f"Seed {seed}")
                for seed, marker in zip(SEEDS, SEED_MARKERS, strict=True)
            ],
        ],
        ncol=2,
        fontsize=7,
        loc="lower left",
    )
    fig.suptitle(
        "Reliability by checkpoint · marker shape identifies seed and size reflects bin occupancy",
        fontsize=11,
    )
    save_figure(fig, directory, "reliability_diagrams")
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), layout="constrained")
    for i, strategy in enumerate(STRATEGIES):
        for j, condition in enumerate(cases):
            ax = axes[i, j]
            counts = np.mean(
                [
                    [runs[strategy, seed][condition][key] for key in ("tn", "fp", "fn", "tp")]
                    for seed in SEEDS
                ],
                axis=0,
            ).reshape(2, 2)
            ax.imshow(counts, cmap="Blues", vmin=0, vmax=390)
            for row, column in np.ndindex(2, 2):
                ax.text(
                    column,
                    row,
                    f"{counts[row, column]:.1f}",
                    ha="center",
                    va="center",
                    color="white" if counts[row, column] > 240 else "#162836",
                )
            if i == 0:
                ax.set_title(
                    "Clean"
                    if j == 0
                    else FAMILIES[condition[0]].replace(" (withheld)", "\n(withheld)"),
                    fontsize=9,
                )
            ax.set_xticks([0, 1], ["Normal", "Pneumonia"], fontsize=8)
            ax.set_yticks([0, 1], ["Normal", "Pneumonia"] if j == 0 else ["", ""], fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{LABELS[strategy]}\nTrue class", fontsize=8)
            if i == 1:
                ax.set_xlabel("Predicted class", fontsize=8)
    fig.suptitle("Mean confusion counts per checkpoint · clean and severity five", fontsize=11)
    save_figure(fig, directory, "confusion_matrices")


def difference_figures(directory, matched, epoch_zero):
    labels = {
        "clean": "Clean",
        "encountered": "Noise + blur",
        "contrast_down": "Withheld contrast",
        "all_corrupted": "All corrupted",
    }
    metric_labels = {
        "balanced_accuracy": "Balanced accuracy (pp; higher favors augmentation)",
        "auroc": "AUROC (higher favors augmentation)",
        "ece": "ECE (pp; lower favors augmentation)",
        "high_confidence_error_frequency": "High-confidence error frequency (pp; lower favors augmentation)",
        "negative_log_likelihood": "NLL (lower favors augmentation)",
        "brier": "Brier (lower favors augmentation)",
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.3), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, metric_labels.items(), strict=True):
        scale = 100 if "pp;" in title else 1
        for i, category in enumerate(labels):
            values = [
                next(
                    item["augmented_minus_clean"]
                    for item in matched
                    if item["category"] == category
                    and item["metric"] == metric
                    and item["seed"] == seed
                )
                for seed in SEEDS
            ]
            for j, (seed, value) in enumerate(zip(SEEDS, values, strict=True)):
                if value is not None:
                    ax.scatter(
                        scale * value,
                        i + (j - 1) * 0.16,
                        marker=SEED_MARKERS[j],
                        color="#0072B2",
                        s=25,
                        label=f"Seed {seed}" if i == 0 else None,
                    )
            valid = [v for v in values if v is not None]
            if valid:
                ax.scatter(
                    scale * np.mean(valid),
                    i,
                    marker="D",
                    color="#B34E13",
                    s=26,
                    label="Mean" if i == 0 else None,
                )
        ax.axvline(0, color="0.5", lw=0.9)
        ax.set_yticks(range(len(labels)), list(labels.values()), fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8, wrap=True)
        ax.grid(axis="x", alpha=0.22)
    fig.suptitle("Within-seed effects · augmented minus clean training")
    axes[0, 0].legend(loc="best", fontsize=7)
    save_figure(fig, directory, "matched_seed_effects")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    for ax, (metric, title) in zip(
        axes,
        [
            ("balanced_accuracy", "Balanced accuracy"),
            ("auroc", "AUROC"),
            ("loss", "Validation cross-entropy"),
        ],
        strict=True,
    ):
        for j, record in enumerate(epoch_zero["models"]):
            base = record["validation"]["negative_log_likelihood" if metric == "loss" else metric]
            for strategy in STRATEGIES:
                ax.plot(
                    [0, 1],
                    [base, record["first_epoch"][strategy][metric]],
                    color=COLORS[strategy],
                    marker=SEED_MARKERS[j],
                    lw=1.2,
                    alpha=0.78,
                )
        ax.set_xticks([0, 1], ["Untrained", "First epoch"])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
    axes[0].legend(
        handles=[Line2D([0], [0], color=COLORS[s], label=LABELS[s]) for s in STRATEGIES], fontsize=7
    )
    fig.suptitle(
        "Epoch-zero diagnostic on corrected clean validation · marker shape identifies seed",
        fontsize=11,
    )
    save_figure(fig, directory, "epoch_zero")


def figures(directory, runs, between, matched, calibration, epoch_zero):
    intervals = {(r["corruption"], r["severity"], r["metric"], r["series"]): r for r in between}
    curve_grid(
        directory,
        "classification",
        [("balanced_accuracy", "Balanced accuracy", True), ("auroc", "AUROC", False)],
        intervals,
    )
    curve_grid(
        directory,
        "confidence",
        [("mean_confidence", "Mean confidence", True), ("accuracy", "Accuracy", True)],
        intervals,
    )
    curve_grid(
        directory,
        "calibration",
        [
            ("ece", "ECE", True),
            ("brier", "Brier score", False),
            ("negative_log_likelihood", "NLL", False),
            ("confidence_accuracy_gap", "Signed confidence gap", True),
        ],
        intervals,
    )
    curve_grid(
        directory,
        "high_confidence_errors",
        [
            ("high_confidence_error_frequency", "Errors / all predictions", True),
            ("high_confidence_coverage", "High confidence / all predictions", True),
            ("high_confidence_error_rate", "Errors / high confidence", True),
        ],
        intervals,
    )
    reliability_figures(directory, calibration, runs)
    difference_figures(directory, matched, epoch_zero)
