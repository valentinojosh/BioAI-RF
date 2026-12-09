"""Make document-size vector figures from retained Phase I results."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path("results/phase_i")
DIAGNOSTICS = Path("outputs/retrospective_review/diagnostic-run")
WIDTH = 6.55
ARMS = ("clean", "corruption_augmented")
ARM_LABELS = ("Conventional clean training", "Gaussian-augmented training")
COLORS = ("#175779", "#8B3D24")
FAMILIES = ("gaussian_noise", "gaussian_blur", "contrast_down")
FAMILY_LABELS = ("Gaussian noise", "Gaussian blur", "Reduced contrast")
INK, GRID = "#202a33", "#dbe1e6"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def figure_style():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "bioai-rf-publication-design",
        }
    )


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for extension, options in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 300}),
    ):
        fig.savefig(directory / f"{name}.{extension}", **options)
    svg = directory / f"{name}.svg"
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def severity_curves(data, directory, *, metric, destination):
    values = {
        (r["corruption"], int(r["severity"]), r["series"]): (float(r["mean"]), float(r["sd"]))
        for r in data
        if r["metric"] == metric and r["series"] in ARMS
    }
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.58), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.978, top=0.832, bottom=0.29, wspace=0.17)
    x = np.arange(6)
    percent = metric == "balanced_accuracy"
    for index, (axis, family, title) in enumerate(zip(axes, FAMILIES, FAMILY_LABELS, strict=True)):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=0.65)
        axis.set_title(f"{'ABC'[index]}   {title}", loc="left", pad=8)
        axis.set_xticks(x)
        axis.set_xlim(-0.24, 5.24)
        for arm, color, marker, style, label in zip(
            ARMS, COLORS, ("o", "s"), ("-", "--"), ARM_LABELS, strict=True
        ):
            matched = [values["clean", 0, arm], *(values[family, i, arm] for i in x[1:])]
            center, spread = np.asarray(matched).T * (100 if percent else 1)
            axis.fill_between(
                x, center - spread, center + spread, color=color, alpha=0.13, linewidth=0
            )
            axis.plot(
                x,
                center,
                color=color,
                marker=marker,
                linestyle=style,
                markersize=3.5,
                linewidth=1.45,
                label=label,
            )
        axis.set_ylim(*(43, 91) if percent else (0.70, 1.01))
        if percent:
            axis.set_yticks([50, 60, 70, 80, 90])
        else:
            axis.set_yticks([0.70, 0.80, 0.90, 1.0])
    axes[0].set_ylabel("Balanced accuracy (%)" if percent else "AUROC", labelpad=5)
    fig.text(0.56, 0.155, "Severity (0 = original images)", ha="center", size=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=2,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.008),
        frameon=False,
        handlelength=2.45,
        columnspacing=1.55,
    )
    save(fig, directory, destination)


def matched_advantages(diag, destination):
    matched = rows(diag / "degradation_matched.csv")
    summary = rows(diag / "degradation_summary.csv")
    fig, axis = plt.subplots(figsize=(WIDTH, 2.53))
    fig.subplots_adjust(left=0.245, right=0.972, top=0.89, bottom=0.30)
    axis.axvline(0, color="#68737e", linestyle="--", linewidth=0.9)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    markers = {42: "o", 123: "s", 456: "^"}
    for index, family in enumerate(FAMILIES):
        group = [r for r in matched if r["corruption"] == family and r["severity"] == "mean"]
        mean = next(r for r in summary if r["corruption"] == family and r["severity"] == "mean")
        axis.errorbar(
            float(mean["advantage_pp"]),
            index + 0.16,
            xerr=float(mean["advantage_pp_sd"]),
            marker="D",
            markersize=5,
            capsize=3,
            color=COLORS[0],
            linewidth=1.35,
            label="Mean ± sample SD" if index == 0 else None,
        )
        for position, row in enumerate(sorted(group, key=lambda r: int(r["seed"]))):
            seed = int(row["seed"])
            axis.scatter(
                float(row["advantage_pp"]),
                index - 0.10 - position * 0.08,
                marker=markers[seed],
                s=24,
                facecolors="white",
                edgecolors=INK,
                linewidths=0.95,
                zorder=4,
                label=f"Seed {seed}" if index == 0 else None,
            )
    axis.set(
        yticks=range(3),
        yticklabels=FAMILY_LABELS,
        ylim=(2.52, -0.49),
        xlim=(-5.5, 7.9),
        xticks=[-5, -2.5, 0, 2.5, 5, 7.5],
    )
    axis.set_xlabel("Conventional loss minus augmented loss (percentage points)", labelpad=5)
    axis.tick_params(axis="y", length=0, pad=8)
    fig.legend(
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.60, 0.006),
        frameon=False,
        columnspacing=1.0,
        handlelength=1.45,
    )
    save(fig, destination, "matched-degradation")


def ranking_and_decisions(diag, destination):
    roc = rows(diag / "severe_contrast_roc.csv")
    result = next(
        r
        for r in rows(diag / "class_metrics.csv")
        if (r["strategy"], r["seed"], r["corruption"], r["severity"])
        == ("corruption_augmented", "42", "contrast_down", "5")
    )
    fig = plt.figure(figsize=(WIDTH, 2.93))
    ranking = fig.add_axes((0.113, 0.22, 0.371, 0.615))
    matrix = fig.add_axes((0.682, 0.22, 0.292, 0.615))
    ranking.plot(
        [float(r["false_positive_rate"]) for r in roc],
        [float(r["true_positive_rate"]) for r in roc],
        color=COLORS[0],
        linewidth=1.6,
    )
    ranking.plot([0, 1], [0, 1], color="#818991", linestyle=":", linewidth=0.9)
    ranking.plot(
        float(result["false_positive_rate"]),
        float(result["sensitivity"]),
        marker="X",
        color=COLORS[1],
        linestyle="none",
        markersize=7.4,
        label="Fixed decision rule",
    )
    ranking.set(
        xlim=(-0.025, 1.05),
        ylim=(-0.015, 1.06),
        xticks=[0, 0.25, 0.50, 0.75, 1],
        yticks=[0, 0.25, 0.50, 0.75, 1],
        xlabel="False-positive rate",
        ylabel="True-positive rate",
    )
    ranking.set_title("A   Score ranking", loc="left", pad=8)
    ranking.text(
        0.27, 0.77, f"AUROC = {float(result['auroc']):.4f}", transform=ranking.transAxes, size=10
    )
    ranking.legend(loc="lower right", frameon=False, borderaxespad=0.1, handletextpad=0.55)
    matrix.set(
        xlim=(0, 2),
        ylim=(2, 0),
        xticks=[0.5, 1.5],
        yticks=[0.5, 1.5],
        xticklabels=["Normal", "Pneumonia"],
        yticklabels=["Normal", "Pneumonia"],
        xlabel="Predicted class",
        ylabel="True class",
    )
    matrix.set_title("B   Fixed decisions", loc="left", pad=8)
    matrix.tick_params(length=0, pad=4)
    for spine in matrix.spines.values():
        spine.set_visible(False)
    counts = [[int(result["tn"]), int(result["fp"])], [int(result["fn"]), int(result["tp"])]]
    for y, row in enumerate(counts):
        for x, count in enumerate(row):
            matrix.add_patch(
                Rectangle(
                    (x, y),
                    1,
                    1,
                    linewidth=1,
                    edgecolor="white",
                    facecolor=plt.cm.Blues(0.1 + 0.80 * count / 390),
                )
            )
            matrix.text(
                x + 0.5,
                y + 0.51,
                str(count),
                va="center",
                ha="center",
                size=14,
                color="white" if count >= 230 else INK,
                weight="bold",
            )
    fig.text(
        0.828,
        0.044,
        f"Balanced accuracy = {float(result['balanced_accuracy']):.2%}",
        ha="center",
        size=9.5,
    )
    save(fig, destination, "ranking-and-decisions")


def architecture(destination):
    fig = plt.figure(figsize=(WIDTH, 3.62))
    axis = fig.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, WIDTH), ylim=(0, 3.62))
    axis.axis("off")
    cards = (
        (0.15, 2.45, "Prepare data", "Verify archives and provider.\nRecord data corrections."),
        (
            3.47,
            2.45,
            "Register experiment",
            "Save the configuration and\nstrategy × seed assignments.",
        ),
        (
            3.47,
            1.31,
            "Train and resume",
            "Verify checkpoint identity.\nRecover from a completed epoch.",
        ),
        (
            0.15,
            1.31,
            "Evaluate frozen models",
            "Use the registered checkpoint.\nRecord each prediction.",
        ),
        (0.15, 0.17, "Verify and compare", "Recompute metrics from the\nsaved probabilities."),
        (
            3.47,
            0.17,
            "Report and export",
            "Package results, source, and\nfile verification records.",
        ),
    )
    w, h = 2.93, 0.89
    for x, y, title, body in cards:
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.05,rounding_size=.07",
                linewidth=0.85,
                edgecolor="#698194",
                facecolor="#f0f5f7",
            )
        )
        axis.text(x + 0.13, y + 0.69, title, va="top", size=11, weight="bold")
        axis.text(x + 0.13, y + 0.46, body, va="top", size=9.8, linespacing=1.14)
    for x, y, end_x, end_y in (
        (3.15, 2.90, 3.38, 2.90),
        (4.935, 2.38, 4.935, 2.28),
        (3.39, 1.76, 3.15, 1.76),
        (1.615, 1.25, 1.615, 1.14),
        (3.15, 0.62, 3.38, 0.62),
    ):
        axis.annotate(
            "",
            xy=(end_x, end_y),
            xytext=(x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "shrinkA": 0,
                "shrinkB": 0,
                "linewidth": 0.95,
                "color": "#526c7d",
                "mutation_scale": 9,
            },
        )
    save(fig, destination, "publication-lifecycle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=DIAGNOSTICS)
    args = parser.parse_args()
    figure_style()
    destination = ROOT / "figures/manuscript"
    severity = rows(ROOT / "between_seed_summary.csv")
    severity_curves(severity, destination, metric="balanced_accuracy", destination="robustness")
    matched_advantages(args.diagnostics, destination)
    ranking_and_decisions(args.diagnostics, destination)
    severity_curves(severity, destination, metric="auroc", destination="supplement-auroc")
    architecture(Path("docs/figures"))


if __name__ == "__main__":
    main()
