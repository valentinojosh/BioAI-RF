"""Bounded implementation verification using corrected training data only."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bioai_rf.artifacts import atomic_path, write_json
from bioai_rf.augmentation import OfficialGaussian, TrainingAugmentation
from bioai_rf.config import PROTOCOL, ExperimentConfig
from bioai_rf.datasets.base import DatasetAdapter


def write_text(path: Path, text: str) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(text, encoding="utf-8")


def audit_markdown(audit: dict, path: Path) -> None:
    correction = audit["correction"]
    groups = audit["cross_partition"]
    near = audit["near_duplicate_screen"]
    counts = "\n".join(
        f"- {name}: {value['n']} images, class counts {value['class_counts']}."
        for name, value in correction["corrected"].items()
    )
    findings = "\n".join(
        f"- {name}: {value['groups']} exact groups, {value['records']} affected records."
        for name, value in groups.items()
    )
    screening = "\n".join(
        f"- {name}: {value['candidates']} candidates, {value['strong_candidates']} strong."
        for name, value in near["pairs"].items()
    )
    write_text(
        path,
        f"""# Corrected PneumoniaMNIST audit

The official archives were verified by their published MD5 and local SHA-256 hashes.
The machine-readable audit records all original counts, duplicate groups, source labels,
checksums, and preserved original indices.

## Exact cross-partition matches

{findings}

The correction retains all training images and excludes validation indices
`{[r["index"] for r in correction["excluded_validation"]]}` with consistent labels.
Remaining train–validation exact groups: {correction["remaining_train_val_exact_groups"]}.
Unresolved exact integrity issues: {len(audit["unresolved_integrity_issues"])}.
Within-partition duplicate groups: {audit["within_partition_group_counts"]}.

## Corrected development partitions

{counts}

Manifest SHA-256 `{audit["corrected_manifest_sha256"]}`.

## Near-duplicate screen

{near["method"]}

{screening}

{near["limitation"]} {audit["patient_identity"]}
""",
    )


def verify_augmentation(config: ExperimentConfig, adapter: DatasetAdapter, output: Path) -> dict:
    import matplotlib
    import torch

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    torch.set_num_threads(min(4, torch.get_num_threads()))
    provider = OfficialGaussian(config.augmentation)
    samples = adapter.split("train")
    chosen = [int(np.flatnonzero(samples.labels == label)[0]) for label in range(2)]
    figure, axes = plt.subplots(2, 11, figsize=(19, 4.7), layout="constrained")
    rows = []
    for row, i in enumerate(chosen):
        image, source_index = samples.images[i], adapter.original_indices("train")[i]
        label = int(samples.labels[i])
        original = image.copy()
        axes[row, 0].imshow(image[..., 0], cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"Original\ntrain-{source_index:04d}", fontsize=8)
        column = 1
        for name, label_short in (("gaussian_noise", "Noise"), ("gaussian_blur", "Blur")):
            for severity in range(1, 6):
                method = provider.bind(np.random.RandomState(42))
                started = perf_counter()
                changed = provider.apply(method, image, name, severity)
                elapsed = perf_counter() - started
                repeated = provider.apply(
                    provider.bind(np.random.RandomState(42)), image, name, severity
                )
                same_source = np.array_equal(image, original) and int(samples.labels[i]) == label
                repeatable = np.array_equal(changed, repeated)
                distance = float(np.abs(image.astype(np.int16) - changed).mean())
                if not same_source or not repeatable or not distance:
                    raise ValueError(
                        f"Official augmentation verification failed for {name} severity {severity}"
                    )
                rows.append(
                    {
                        "original_training_index": source_index,
                        "label": label,
                        "corruption": name,
                        "severity": severity,
                        "input_shape": list(image.shape),
                        "output_shape": list(changed.shape),
                        "input_range": [int(image.min()), int(image.max())],
                        "output_range": [int(changed.min()), int(changed.max())],
                        "mean_absolute_pixel_change": distance,
                        "source_and_label_unchanged": same_source,
                        "same_seed_equal_pixels": repeatable,
                        "seconds": elapsed,
                    }
                )
                axes[row, column].imshow(changed[..., 0], cmap="gray", vmin=0, vmax=255)
                axes[row, column].set_title(f"{label_short} {severity}", fontsize=8)
                column += 1
    for ax in axes.flat:
        ax.set_axis_off()
    attribution = (
        "Local review only · training radiographs from PneumoniaMNIST (MedMNIST+ v3.0, "
        "Yang et al., CC BY 4.0), modified using Di Salvo et al. MedMNIST-C 0.1.0"
    )
    figure.suptitle("Official Gaussian corruption verification at 224 × 224")
    figure.supxlabel(attribution, fontsize=9)
    try:
        with atomic_path(output / "augmentation_panel.png") as temporary:
            figure.savefig(temporary, format="png", dpi=140)
    finally:
        plt.close(figure)
    result = {
        "status": "verified",
        "provenance": provider.provenance(),
        "figure_attribution": attribution,
        "checks": rows,
    }
    write_json(output / "augmentation_verification.json", result)
    return result


def verify_loaders(config: ExperimentConfig, adapter: DatasetAdapter, output: Path) -> dict:
    import torch

    from bioai_rf.runtime import epoch_order, loader

    torch.set_num_threads(min(4, torch.get_num_threads()))
    samples = adapter.split("train")
    order = epoch_order(len(samples), config.training.seed, 1)
    result = {}
    provider = OfficialGaussian(config.augmentation)
    for name, selected in (("clean", None), ("corruption_augmented", provider)):
        batches = loader(samples, config.training, order=order)
        batch_plan = list(batches.batch_sampler)
        observed = [i for batch in batch_plan for i in batch]
        if observed != order or batches.drop_last:
            raise ValueError("Full corrected training loader dropped or reordered sample indices")
        images, labels = next(iter(batches))
        augmentation = TrainingAugmentation(config.augmentation, selected, config.training.seed, 1)
        images = augmentation.batch(images)
        result[name] = {
            "samples": len(batches.dataset),
            "planned_batches": len(batch_plan),
            "planned_final_batch": len(batch_plan[-1]),
            "batches_exercised": 1,
            "batch_image_shape": list(images.shape),
            "batch_label_shape": list(labels.shape),
            "optimizer_updates": 0,
            "first_batch_augmentation": augmentation.report(),
        }
    write_json(output, result)
    return result


def compare_smoke(clean: Path, augmented: Path, output: Path) -> dict:
    def inspect(run: Path, strategy: str) -> dict:
        metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("protocol"),
            metadata["profile"],
            metadata["strategy"],
            metadata["seed"],
        ) != (PROTOCOL, "smoke", strategy, 42):
            raise ValueError(f"Expected a revised seed-42 {strategy} smoke run")
        with (run / "training_history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))

        def read(name: str) -> dict:
            return json.loads((run / name).read_text(encoding="utf-8"))

        return {
            "run_id": run.name,
            "history": history,
            "subset": read("smoke_subset.json"),
            "checkpoint": read("checkpoint_metadata.json"),
            "augmentation": read("augmentation.json"),
            "timing": read("timing.json"),
            "status": read("training_status.json"),
        }

    a, b = inspect(clean, "clean"), inspect(augmented, "corruption_augmented")
    if a["subset"] != b["subset"] or [r["sample_order_sha256"] for r in a["history"]] != [
        r["sample_order_sha256"] for r in b["history"]
    ]:
        raise ValueError("The two smoke runs used different sample subsets or orders")
    if a["checkpoint"]["initial_model_sha256"] != b["checkpoint"]["initial_model_sha256"]:
        raise ValueError("Smoke models do not have matched starting states")
    if a["checkpoint"]["learned_model_sha256"] == b["checkpoint"]["learned_model_sha256"]:
        raise ValueError("Smoke models did not diverge after different training inputs")
    if any(
        run["checkpoint"]["completed_epochs"] != 2
        or run["checkpoint"]["resumed_after_epochs"] != [0, 1]
        for run in (a, b)
    ):
        raise ValueError(
            "Smoke comparison requires two epochs per arm with a restart after epoch one"
        )
    result = {
        "purpose": "Implementation smoke diagnostics",
        "same_initial_state": True,
        "same_subsets_and_order": True,
        "different_learned_states": True,
        "strategies": {"clean": a, "corruption_augmented": b},
    }
    write_json(output, result)
    lines = []
    for strategy, run in result["strategies"].items():
        last = run["history"][-1]
        lines.append(
            f"| {strategy} | {run['run_id']} | {last['train_loss']} | {last['val_loss']} | "
            f"{run['augmentation']['total']['counts']} |"
        )
    write_text(
        output.with_suffix(".md"),
        "# Seed-42 GPU smoke verification\n\n"
        "Both runs used the same starting state, original indices, and order. "
        "Each was restarted after epoch one and finished epoch two. "
        "The final parameter hashes differ. These are engineering diagnostics.\n\n"
        "| Strategy | Run | Final training loss | Final validation loss | Presentations |\n"
        "| --- | --- | ---: | ---: | --- |\n" + "\n".join(lines) + "\n",
    )
    return result
