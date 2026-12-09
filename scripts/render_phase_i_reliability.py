"""Render separate strategy panels using recorded benchmark calibration bins."""

from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from bioai_rf.artifacts import file_hashes
from bioai_rf.config import SEEDS, STRATEGIES
from bioai_rf.phase_i_analysis import normalize_svg_whitespace
from bioai_rf.phase_i_figures import COLORS, LABELS, SEED_MARKERS
from bioai_rf.reporting import plt, save_figure
from bioai_rf.research_control import read_json


def render(repo: Path):
    stage = repo / "outputs/robustness_v2/final_evaluation"
    proof = read_json(stage / "preflight.json")
    verified = read_json(stage / "metric_verification.json")
    bundled = repo / "REVIEW_MANIFEST.json"
    archived_hashes = read_json(bundled)["files"] if bundled.is_file() else {}
    if not verified["verified"] or verified["experiment_id"] != proof["experiment_id"]:
        raise ValueError("The figure requires verified historical calibration evidence")
    panels = (
        ("clean", 0, "Original clean"),
        ("gaussian_noise", 5, "Gaussian noise · severity 5"),
        ("gaussian_blur", 5, "Gaussian blur · severity 5"),
        ("contrast_down", 5, "Withheld reduced contrast · severity 5"),
    )
    summaries = {}
    for model in proof["models"]:
        name = model["run_id"]
        path = repo / model["run_dir"] / "evaluation/summary.json"
        allowed = {
            verified["evaluation_file_sha256"][name]["summary.json"],
            archived_hashes.get(path.relative_to(repo).as_posix()),
        }
        if file_hashes(path)["sha256"] not in allowed:
            raise ValueError(f"Calibration evidence changed for {name}")
        summaries[model["strategy"], model["seed"]] = {
            (row["corruption"], row["severity"]): row["calibration_bins"]
            for row in read_json(path)["details"]
        }
    figure, axes = plt.subplots(
        4, 2, figsize=(8.3, 11.6), sharex=True, sharey=True, layout="constrained"
    )
    for i, (corruption, severity, label) in enumerate(panels):
        for j, strategy in enumerate(STRATEGIES):
            axis = axes[i, j]
            axis.plot([0.5, 1], [0.5, 1], color="#656565", linestyle="--", linewidth=0.9)
            for seed, marker in zip(SEEDS, SEED_MARKERS, strict=True):
                bins = [row for row in summaries[strategy, seed][corruption, severity] if row["n"]]
                axis.scatter(
                    [row["confidence"] for row in bins],
                    [row["accuracy"] for row in bins],
                    s=[15 + 0.15 * row["n"] for row in bins],
                    marker=marker,
                    facecolor=COLORS[strategy],
                    edgecolor="white",
                    linewidth=0.35,
                    alpha=0.75,
                )
            axis.set_title(f"{chr(65 + 2 * i + j)}  {label}", fontsize=9.0, loc="left")
            axis.set(
                xlim=(0.48, 1.035),
                ylim=(-0.045, 1.045),
                xticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1),
                yticks=(0, 0.25, 0.5, 0.75, 1),
            )
            axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.grid(alpha=0.16)
    for axis, strategy in zip(axes[-1], STRATEGIES, strict=True):
        axis.set_xlabel(f"Mean confidence · {LABELS[strategy]}")
    figure.supylabel("Observed accuracy within occupied bin")
    figure.suptitle("Reliability by checkpoint and official test condition", fontsize=13)
    axes[0, 1].legend(
        handles=[
            Line2D([0], [0], marker=marker, color="0.35", linestyle="none", label=f"Seed {seed}")
            for seed, marker in zip(SEEDS, SEED_MARKERS, strict=True)
        ],
        loc="lower left",
        fontsize=8,
        frameon=True,
        ncol=3,
    )
    destination = repo / "results/phase_i/figures"
    save_figure(figure, destination, "reliability_diagrams")
    normalize_svg_whitespace(destination)


if __name__ == "__main__":
    render(Path.cwd())
