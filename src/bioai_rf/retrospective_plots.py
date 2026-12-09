"""Draw retrospective figures from their machine-readable tables."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bioai_rf.retrospective import FAMILIES, SEEDS, SEVERE, STRATEGIES, records

PALETTE = ("#245982", "#994322")
STRATEGY_LABELS = ("Conventional clean", "Gaussian augmented")
CLASS_LABELS = ("Normal", "Pneumonia")
NAMES = dict(zip(FAMILIES, ("Gaussian noise", "Gaussian blur", "Reduced contrast"), strict=True))
NAMES["clean"] = "Original images"


def save(fig, directory, name, *, private=False):
    destination = directory / name
    fig.savefig(destination.with_suffix(".png"), dpi=190, bbox_inches="tight")
    if not private:
        fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def line_with_band(ax, x, y, spread, index):
    ax.plot(
        x,
        y,
        color=PALETTE[index],
        marker=("o", "s")[index],
        linestyle=("-", "--")[index],
        label=STRATEGY_LABELS[index],
    )
    ax.fill_between(x, y - spread, y + spread, color=PALETTE[index], alpha=0.15)


def degradation_figure(directory, destination):
    rows = records(directory / "degradation_summary.csv")
    fig, axes = plt.subplots(
        2, 3, figsize=(10.1, 5.5), sharex=True, sharey="row", layout="constrained"
    )
    for j, family in enumerate(FAMILIES):
        subset = [row for row in rows if row["corruption"] == family and row["severity"] != "mean"]
        for i, prefix in enumerate(("clean", "augmented")):
            for axis, metric in zip(axes[:, j], ("corrupted_pct", "degradation_pp"), strict=True):
                key = f"{prefix}_{metric}"
                values = np.array([float(r[key]) for r in subset])
                spread = np.array([float(r[key + "_sd"]) for r in subset])
                line_with_band(axis, range(1, 6), values, spread, i)
        axes[0, j].set_title(NAMES[family])
        axes[1, j].axhline(0, color="#555555", linewidth=0.8)
        axes[1, j].set_xticks(range(1, 6))
        axes[1, j].set_xlabel("Severity")
    axes[0, 0].set_ylabel("A  Balanced accuracy (%)")
    axes[1, 0].set_ylabel("B  Loss from own baseline (pp)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Absolute classification performance and baseline-relative degradation", weight="bold"
    )
    save(fig, destination, "degradation")


def probability_figures(directory, destination):
    rows = records(directory / "probability_ecdf.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[row["corruption"], int(row["seed"]), row["strategy"], int(row["true_class"])].append(
            row
        )
    fig, axes = plt.subplots(
        3, 4, figsize=(11.4, 6.7), sharex=True, sharey=True, layout="constrained"
    )
    for i, seed in enumerate(SEEDS):
        for j, (family, _) in enumerate(SEVERE):
            axis = axes[i, j]
            axis.axvline(0.5, color="#777777", linewidth=0.8, linestyle=":")
            for strategy_index, strategy in enumerate(STRATEGIES):
                for label in (0, 1):
                    selected = groups[family, seed, strategy, label]
                    axis.step(
                        [float(r["probability"]) for r in selected],
                        [float(r["fraction_le_probability"]) for r in selected],
                        color=PALETTE[strategy_index],
                        linestyle=("-", "--")[label],
                        label=f"{STRATEGY_LABELS[strategy_index]}, {CLASS_LABELS[label]}",
                    )
            if i == 0:
                axis.set_title(NAMES[family] + (" 5" if family != "clean" else ""), fontsize=10)
            if j == 0:
                axis.set_ylabel(f"Seed {seed}\nCumulative fraction")
            if i == 2:
                axis.set_xlabel("Pneumonia probability")
    axes[0, 0].legend(fontsize=6, loc="center right")
    save(fig, destination, "probability_distributions")
    roc = records(directory / "severe_contrast_roc.csv")
    row = next(
        r
        for r in records(directory / "class_metrics.csv")
        if (r["strategy"], r["seed"], r["corruption"], r["severity"])
        == ("corruption_augmented", "42", "contrast_down", "5")
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.35), layout="constrained")
    axes[0].plot(
        [float(r["false_positive_rate"]) for r in roc],
        [float(r["true_positive_rate"]) for r in roc],
        color=PALETTE[1],
    )
    axes[0].plot([0, 1], [0, 1], color="#777777", linestyle=":")
    axes[0].scatter(
        float(row["false_positive_rate"]),
        float(row["sensitivity"]),
        label="Existing 0.5 decision rule",
        color="#111111",
        marker="x",
        zorder=3,
    )
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=f"A  Ranking (AUROC {float(row['auroc']):.3f})",
        ylim=(-0.03, 1.06),
    )
    axes[0].legend(fontsize=8, loc="lower right")
    matrix = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
    axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=420)
    for x, y in np.ndindex(matrix.shape):
        axes[1].text(
            y,
            x,
            matrix[x, y],
            ha="center",
            va="center",
            color="white" if matrix[x, y] > 220 else "#111111",
            fontsize=14,
        )
    axes[1].set(
        xticks=(0, 1),
        yticks=(0, 1),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"B  Decisions (balanced accuracy {float(row['balanced_accuracy']):.1%})",
    )
    save(fig, destination, "severe_contrast")


def class_figure(directory, destination):
    rows = records(directory / "class_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for axis, key, title in zip(
        axes,
        ("sensitivity", "specificity", "high_error_per_all"),
        ("A  Sensitivity", "B  Specificity", "C  High-confidence errors / all"),
        strict=True,
    ):
        for i, strategy in enumerate(STRATEGIES):
            for j, (family, level) in enumerate(SEVERE):
                values = [
                    100 * float(r[key])
                    for r in rows
                    if r["strategy"] == strategy
                    and (r["corruption"], int(r["severity"])) == (family, level)
                ]
                offset = (-0.13, 0.13)[i]
                axis.scatter([j + offset] * len(values), values, color=PALETTE[i], alpha=0.55)
                axis.plot(
                    [j + offset - 0.08, j + offset + 0.08],
                    [np.mean(values)] * 2,
                    color=PALETTE[i],
                    lw=2,
                    label=STRATEGY_LABELS[i] if j == 0 else None,
                )
        axis.set(
            xticks=range(4),
            xticklabels=("Original", "Noise 5", "Blur 5", "Contrast 5"),
            title=title,
            ylabel="Percent",
        )
        axis.tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=7, loc="lower left")
    save(fig, destination, "class_reliability")


def image_figure(directory, destination):
    rows = records(directory / "image_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), sharex=True, layout="constrained")
    for j, family in enumerate(FAMILIES[:2]):
        for i, (metric, label) in enumerate(
            (("mae", "Mean absolute change"), ("ssim", "Structural similarity"))
        ):
            axis = axes[i, j]
            for source, style in (("dynamic", "-"), ("published", "--")):
                for truth in (0, 1):
                    sources = [
                        r
                        for r in rows
                        if r["split"] == "test"
                        and r["source"] == source
                        and r["corruption"] == family
                        and int(r["true_class"]) == truth
                    ]
                    axis.plot(
                        range(1, 6),
                        [float(r[metric]) for r in sources],
                        style,
                        color=PALETTE[truth],
                        marker=("o", "s")[truth],
                        markersize=3,
                        label=f"{CLASS_LABELS[truth]}, {source}",
                    )
            axis.set_ylabel(label)
            axis.set_xticks(range(1, 6))
            if i == 0:
                axis.set_title(NAMES[family])
            else:
                axis.set_xlabel("Severity")
    axes[0, 0].legend(fontsize=7)
    save(fig, destination, "image_statistics")


def exposure_and_selection(directory, destination):
    exposure = records(directory / "exposure_summary.csv")
    checkpoint = records(directory / "checkpoint_selection.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.5), layout="constrained")
    rows = [r for r in exposure if r["strategy"] == STRATEGIES[1] and r["seed"] == "all"]
    for label, row in enumerate(rows):
        proportions = [
            100 * float(row[key])
            for key in ("original_fraction", "noise_fraction", "blur_fraction")
        ]
        axes[0].bar(
            np.arange(3) + (label - 0.5) * 0.29,
            proportions,
            width=0.29,
            color=PALETTE[label],
            label=CLASS_LABELS[label],
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=("Original", "Noise", "Blur"),
        ylabel="Within-class exposure (%)",
        title="A  Augmented-run exposure",
    )
    axes[0].legend(fontsize=8)
    for i, strategy in enumerate(STRATEGIES):
        for row in (r for r in checkpoint if r["strategy"] == strategy):
            axes[1].plot(
                [0, 1],
                [
                    100 * float(row["selected_val_balanced_accuracy"]),
                    100 * float(row["clean_test_ba"]),
                ],
                color=PALETTE[i],
                marker=("o", "s")[i],
                linestyle=("-", "--")[i],
                alpha=0.75,
                label=STRATEGY_LABELS[i] if row["seed"] == "42" else None,
            )
    axes[1].set(
        xticks=(0, 1),
        xticklabels=("Selected validation", "Original-image test"),
        ylabel="Balanced accuracy (%)",
        title="B  Selected checkpoint performance",
    )
    axes[1].legend(fontsize=7)
    save(fig, destination, "exposure_checkpoint")


def draw(directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "svg.hashsalt": "bioai-rf-retrospective",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    for plot in (
        degradation_figure,
        probability_figures,
        class_figure,
        image_figure,
        exposure_and_selection,
    ):
        plot(directory, destination)


def draw_private(directory, selections, panels):
    for label, indices in selections.items():
        fig, axes = plt.subplots(4, 11, figsize=(14, 5.9), layout="constrained")
        titles = (
            "Original",
            *(f"Noise {n}" for n in range(1, 6)),
            *(f"Blur {n}" for n in range(1, 6)),
        )
        for i, index in enumerate(indices[:4]):
            for j, (axis, pixels) in enumerate(zip(axes[i], panels[int(index)], strict=True)):
                axis.imshow(pixels, cmap="gray", vmin=0, vmax=255)
                axis.set_xticks([])
                axis.set_yticks([])
                if not i:
                    axis.set_title(titles[j])
                if not j:
                    axis.set_ylabel(f"Index {index}")
        fig.suptitle(
            f"{CLASS_LABELS[label]} training sources | Private review only\n"
            "PneumoniaMNIST (MedMNIST+, DOI 10.5281/zenodo.10519652). "
            "Transformed using MedMNIST-C 0.1.0 Gaussian methods. Fixed 0–255 display.",
            fontsize=11,
        )
        save(fig, directory, f"private_panel_{CLASS_LABELS[label].lower()}", private=True)
