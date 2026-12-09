"""Audit and summarize explicit seed-42 clean-validation runs."""

import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from bioai_rf.artifacts import file_hashes, write_json
from bioai_rf.config import ExperimentConfig
from bioai_rf.verification import write_text

LABELS = {"clean": "Clean", "corruption_augmented": "Corruption-augmented"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def number(row: dict, key: str) -> float | None:
    raw = row.get(key)
    return float(raw) if raw not in (None, "") else None


def verify_checkpoints(
    config: ExperimentConfig, run: Path, metadata: dict, history: list[dict], augmentation: dict
) -> dict:
    import torch

    from bioai_rf.checkpoints import check_compatibility, load_checkpoint
    from bioai_rf.models import build_model, state_digest

    torch.set_num_threads(min(4, torch.get_num_threads()))
    directory = run / "checkpoints"
    latest = load_checkpoint(directory / "latest.pt")
    best = load_checkpoint(directory / "best.pt")
    keys = (
        "protocol",
        "strategy",
        "seed",
        "initial_model_sha256",
        "correction_manifest_sha256",
        "normalization",
        "augmentation_provider",
        "training_signature",
        "augmentation_rng",
    )
    expected = {k: metadata[k] for k in keys}
    check_compatibility(
        latest, {"run_id": run.name, "kind": "resume", "profile": "preliminary", **expected}
    )
    check_compatibility(best, {"run_id": run.name, "kind": "selected", **expected})
    model = build_model(config.model, seed=metadata["seed"])
    if state_digest(model) != latest["initial_model_sha256"]:
        raise ValueError(f"Initial checkpoint state cannot be reproduced for {run.name}")
    for checkpoint in (latest, best):
        if not all(
            torch.isfinite(tensor).all().item() for tensor in checkpoint["model_state"].values()
        ):
            raise ValueError(f"Non-finite tensors in {run.name}")
    model.load_state_dict(latest["model_state"])
    digest = state_digest(model)
    latest_hash = file_hashes(directory / "latest.pt")["sha256"]
    best_hash = file_hashes(directory / "best.pt")["sha256"]
    recorded_metadata = run / "checkpoint_metadata.json"
    if recorded_metadata.is_file():
        saved_meta = read_json(recorded_metadata)
        check_compatibility(
            saved_meta,
            {
                "initial_model_sha256": latest["initial_model_sha256"],
                "learned_model_sha256": digest,
                "latest_sha256": latest_hash,
            },
        )
        check_compatibility(saved_meta["best"], {"checkpoint_sha256": best_hash})
    best_row = min(history, key=lambda r: float(r["val_loss"]))
    recorded = latest["history"]
    if (
        latest["epoch"] != len(history)
        or len(recorded) != len(history)
        or best["epoch"] != int(best_row["epoch"])
        or best["val_loss"] != float(best_row["val_loss"])
        or (latest["best_epoch"], latest["best_loss"]) != (best["epoch"], best["val_loss"])
        or latest["scheduler"]["last_epoch"] != len(history)
        or latest["augmentation_history"] != augmentation["epochs"]
    ):
        raise ValueError(f"Persisted checkpoint history differs from reports for {run.name}")
    for saved, exported in zip(recorded, history, strict=True):
        if any(exported[k] != ("" if v is None else str(v)) for k, v in saved.items()):
            raise ValueError(f"CSV history differs from the checkpoint for {run.name}")
    if not all(
        k in latest for k in ("optimizer", "scheduler", "scaler", "rng", "early_best", "stale")
    ):
        raise ValueError(f"Missing resumption state for {run.name}")
    updates = sum(int(r["successful_optimizer_updates"]) for r in history)
    optimizer_steps = {int(value["step"].item()) for value in latest["optimizer"]["state"].values()}
    if (
        optimizer_steps != {updates}
        or metadata["amp"]
        and latest["scaler"]["scale"] != recorded[-1]["amp_scale_end"]
    ):
        raise ValueError(f"Optimizer or AMP state differs from recorded diagnostics for {run.name}")
    configured = config.training_signature("full")
    configured["strategy"] = metadata["strategy"]
    if latest["training_signature"] != configured:
        raise ValueError(
            f"Current configuration is incompatible with future continuation for {run.name}"
        )
    return {
        **expected,
        "run_id": run.name,
        "completed_epochs": latest["epoch"],
        "learned_model_sha256": digest,
        "latest_sha256": latest_hash,
        "best": {
            "epoch": best["epoch"],
            "validation_loss": best["val_loss"],
            "checkpoint_sha256": best_hash,
        },
        "optimizer_steps_per_parameter": updates,
        "scheduler_last_epoch": latest["scheduler"]["last_epoch"],
        "optimizer_state_entries": len(latest["optimizer"]["state"]),
        "scaler": latest["scaler"],
        "early_stopping": {"best": latest["early_best"], "stale": latest["stale"]},
        "parameters_finite": True,
        "continuation_signature_compatible": True,
    }


def performance(history: list[dict], timing: dict, augmentation: dict, process: dict) -> dict:
    writes = timing["checkpoint_writes"]
    complete = [row["complete_epoch_seconds"] for row in writes]
    if len(complete) != len(history):
        raise ValueError("Checkpoint timing rows do not match completed epochs")
    steady = complete[1:] or complete
    train = sum(float(row["train_seconds"]) for row in history)
    validation = sum(float(row["validation_seconds"]) for row in history)
    train_images = sum(int(row["train_samples"]) for row in history)
    validation_images = sum(int(row["validation_samples"]) for row in history)
    wall = process["process_wall_seconds"]
    return {
        "process_wall_seconds": wall,
        "first_epoch_seconds": complete[0],
        "epoch_mean_seconds": mean(complete),
        "epoch_median_seconds": median(complete),
        "epoch_min_seconds": min(complete),
        "epoch_max_seconds": max(complete),
        "steady_median_seconds": median(steady),
        "steady_min_seconds": min(steady),
        "steady_max_seconds": max(steady),
        "train_seconds": train,
        "training_images_per_second": train_images / train,
        "train_batch_stream_seconds": sum(float(row["train_batch_seconds"]) for row in history),
        "validation_seconds": validation,
        "validation_images_per_second": validation_images / validation,
        "augmentation_seconds": augmentation["total"]["seconds"],
        "checkpoint_seconds": sum(row["seconds"] for row in writes),
        "checkpoint_median_seconds": median(row["seconds"] for row in writes),
        "non_epoch_wall_seconds": max(0.0, wall - sum(complete)),
        "setup_dataset_seconds": sum(
            row["dataset_preparation_seconds"] for row in timing["sessions"]
        ),
        "setup_model_seconds": sum(
            row["model_initialization_seconds"] for row in timing["sessions"]
        ),
        "gpu_peak_allocated_mib": max(float(row["gpu_peak_mib"] or 0) for row in history),
        "gpu_peak_reserved_mib": max(float(row["gpu_reserved_peak_mib"] or 0) for row in history),
        "gpu_utilization_samples_pct": [number(r, "gpu_util_pct") for r in history],
        "gpu_temperature_samples_c": [number(r, "gpu_temp_c") for r in history],
        "train_images": train_images,
        "validation_images": validation_images,
    }


def read_run(config: ExperimentConfig, run: Path) -> dict:
    run = run.resolve()
    metadata = read_json(run / "metadata.json")
    if (
        run.parent != Path(config.output).resolve() / "preliminary"
        or (metadata["protocol"], metadata["profile"], metadata["seed"])
        != (config.protocol, "preliminary", 42)
        or metadata["strategy"] not in LABELS
        or metadata["correction_manifest_sha256"] != config.dataset.manifest_sha256
        or (run / "evaluation").exists()
        or (run / "freeze.json").exists()
    ):
        raise ValueError("Preliminary review requires an active, unfrozen seed-42 development run")
    with (run / "training_history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    status = read_json(run / "training_status.json")
    if not history or len(history) != status["completed_epochs"] or len(history) > 10:
        raise ValueError("Invalid total preliminary epoch count")
    if any(
        (
            int(row["train_samples"]),
            int(row["validation_samples"]),
            int(row["train_batches"]),
            int(row["validation_batches"]),
        )
        != (4708, 516, 148, 17)
        for row in history
    ):
        raise ValueError("A preliminary epoch did not cover the approved full development workload")
    augmentation = read_json(run / "augmentation.json")
    for epoch, row in zip(augmentation["epochs"], history, strict=True):
        counts = epoch["counts"]
        if (
            set(counts) != {"original", "gaussian_noise", "gaussian_blur"}
            or sum(counts.values()) != int(row["train_samples"])
            or epoch["presentations"] != int(row["train_samples"])
            or epoch["errors"]
            or any(
                len(levels) != 5 or sum(levels) != counts[name]
                for name, levels in epoch["severity_counts_1_to_5"].items()
            )
            or metadata["strategy"] == "clean"
            and counts["original"] != epoch["presentations"]
        ):
            raise ValueError(f"Invalid augmentation exposure history for {run.name}")
    checkpoint = verify_checkpoints(config, run, metadata, history, augmentation)
    write_json(run / "checkpoint_verification.json", checkpoint)
    timing = read_json(run / "timing.json")
    process_path = run / "process_timing.json"
    process = (
        read_json(process_path)
        if process_path.is_file()
        else {"process_wall_seconds": sum(row["wall_seconds"] for row in timing["sessions"])}
    )
    timed = performance(history, timing, augmentation, process)
    timed["wall_time_source"] = (
        "external process stopwatch" if process_path.is_file() else "internal trainer sessions"
    )
    return {
        "run_id": run.name,
        "strategy": metadata["strategy"],
        "history": history,
        "status": status,
        "checkpoint": checkpoint,
        "augmentation": augmentation,
        "performance": timed,
    }


def projections(results: dict[str, dict]) -> list[dict]:
    measured = {name: result["performance"] for name, result in results.items()}
    already = sum(p["process_wall_seconds"] for p in measured.values())
    rows = []
    for target in (30, 50, 75, 100):
        per_strategy = {}
        for name, p in measured.items():
            complete = len(results[name]["history"])
            remaining_epochs = 3 * target - complete
            setup = 3 * p["non_epoch_wall_seconds"]
            per_strategy[name] = {
                "one_run_seconds": target * p["steady_median_seconds"]
                + p["non_epoch_wall_seconds"],
                "three_runs_seconds": 3 * target * p["steady_median_seconds"] + setup,
                "remaining_seconds": remaining_epochs * p["steady_median_seconds"] + setup,
                "remaining_epochs": remaining_epochs,
                "setup_seconds": setup,
                "remaining_checkpoint_seconds_included": remaining_epochs
                * p["checkpoint_median_seconds"],
                "remaining_low_seconds": remaining_epochs * p["steady_min_seconds"] * 0.9 + setup,
                "remaining_high_seconds": remaining_epochs * p["steady_max_seconds"] * 1.1 + setup,
            }
        rows.append(
            {
                "epochs_per_model": target,
                "by_strategy": per_strategy,
                "already_measured_seconds": already,
                **{
                    key: sum(p[key] for p in per_strategy.values())
                    for key in (
                        "three_runs_seconds",
                        "remaining_epochs",
                        "remaining_seconds",
                        "remaining_low_seconds",
                        "remaining_high_seconds",
                    )
                },
            }
        )
    return rows


def review_figures(results: dict[str, dict], directory: Path) -> None:
    from bioai_rf.reporting import COLORS, plt, save_figure

    panels = {
        "learning_curves": (
            ("train_loss", "Training loss"),
            ("val_loss", "Validation loss"),
            ("train_accuracy", "Training accuracy"),
            ("val_accuracy", "Validation accuracy"),
            ("val_balanced_accuracy", "Validation balanced accuracy"),
            ("val_auroc", "Validation AUROC"),
        ),
        "validation_classes": (
            ("val_sensitivity", "Pneumonia sensitivity"),
            ("val_specificity", "Normal specificity"),
            ("val_predicted_normal", "Predicted normal images"),
            ("val_predicted_pneumonia", "Predicted pneumonia images"),
        ),
        "optimizer_and_timing": (
            ("learning_rate", "AdamW learning rate"),
            ("seconds", "Epoch before checkpoint (s)"),
            ("successful_optimizer_updates", "Successful optimizer updates"),
            ("amp_skipped_batches", "Skipped optimizer updates"),
        ),
    }
    for filename, specs in panels.items():
        figure, axes = plt.subplots(
            len(specs) // 2, 2, figsize=(9.5, 2.8 * (len(specs) // 2)), layout="constrained"
        )
        for ax, (key, label) in zip(axes.flat, specs, strict=True):
            for k, (strategy, result) in enumerate(results.items()):
                rows = result["history"]
                epochs = [int(row["epoch"]) for row in rows]
                ax.plot(
                    epochs,
                    [number(row, key) for row in rows],
                    label=LABELS[strategy],
                    color=COLORS[k],
                    marker=("o", "s")[k],
                    markersize=3,
                )
            ax.set(
                title=label,
                xlabel="Completed epoch",
                xticks=range(1, max(len(r["history"]) for r in results.values()) + 1),
            )
            if "accuracy" in key or key in {"val_auroc", "val_sensitivity", "val_specificity"}:
                ax.set_ylim(0, 1.02)
            if key == "val_balanced_accuracy":
                ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
            ax.grid(alpha=0.22)
        axes.flat[0].legend(fontsize=8)
        save_figure(figure, directory, filename)
    if "corruption_augmented" in results:
        augmented = results["corruption_augmented"]["augmentation"]
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
        total = augmented["total"]
        axes[0].bar(["Original", "Noise", "Blur"], list(total["counts"].values()), color=COLORS[:3])
        axes[0].set(title="Training presentations", ylabel="Images across completed epochs")
        for index, (key, values) in enumerate(total["severity_counts_1_to_5"].items()):
            axes[1].plot(
                range(1, 6),
                values,
                label=key.replace("_", " ").capitalize(),
                color=COLORS[index + 1],
                marker=("o", "s")[index],
            )
        axes[1].set(
            title="Corruption exposures by severity", xlabel="Official severity", xticks=range(1, 6)
        )
        axes[1].legend()
        save_figure(figure, directory, "augmentation_exposure")


def learning_text(result: dict) -> str:
    history = result["history"]
    first, last = history[0], history[-1]
    best = result["checkpoint"]["best"]
    collapsed = [
        row["epoch"]
        for row in history
        if min(int(row["val_predicted_normal"]), int(row["val_predicted_pneumonia"])) == 0
    ]
    warnings = [
        row["epoch"]
        for row in history
        if row["excessive_skipping"] == "True" or row["unchanged_parameter_regions"]
    ]
    learning = (
        float(last["train_loss"]) < float(first["train_loss"])
        and float(last["val_balanced_accuracy"]) > 0.5
        and last["epoch"] not in collapsed
    )
    signal = (
        "The loss trajectory and final clean balanced accuracy provide a preliminary learning signal."
        if learning
        else "These clean-validation and loss observations warrant review before advancing."
    )
    return (
        f"Training loss changed from {float(first['train_loss']):.4f} to {float(last['train_loss']):.4f}. "
        f"Validation loss changed from {float(first['val_loss']):.4f} to {float(last['val_loss']):.4f}. "
        f"The minimum was {best['validation_loss']:.4f} at epoch {best['epoch']}. "
        f"Balanced accuracy went from {float(first['val_balanced_accuracy']):.2%} to "
        f"{float(last['val_balanced_accuracy']):.2%}, and AUROC from {float(first['val_auroc']):.4f} to "
        f"{float(last['val_auroc']):.4f}. {signal}\n\n"
        f"At the final recorded epoch, sensitivity was {float(last['val_sensitivity']):.2%} and "
        f"specificity {float(last['val_specificity']):.2%}. Predicted counts were "
        f"{last['val_predicted_normal']} normal and {last['val_predicted_pneumonia']} pneumonia. "
        f"Single-class validation epochs were {', '.join(collapsed) if collapsed else 'absent'}. "
        f"Numerical-warning epochs were {', '.join(warnings) if warnings else 'absent'}. "
        f"The recorded AdamW rates were {', '.join(dict.fromkeys(row['learning_rate'] for row in history))}. "
        f"The checkpoint contains {result['checkpoint']['optimizer_steps_per_parameter']} optimizer updates per parameter."
    )


def preliminary_review(config: ExperimentConfig, clean: Path, augmented: Path | None) -> Path:
    began = perf_counter()
    paths = {"clean": clean, **({"corruption_augmented": augmented} if augmented else {})}
    results = {strategy: read_run(config, path) for strategy, path in paths.items()}
    for strategy, result in results.items():
        if result["strategy"] != strategy:
            raise ValueError("Preliminary runs were passed to the wrong strategy argument")
    if augmented:
        a, b = results.values()
        if a["checkpoint"]["initial_model_sha256"] != b["checkpoint"][
            "initial_model_sha256"
        ] or any(
            x["sample_order_sha256"] != y["sample_order_sha256"]
            for x, y in zip(a["history"], b["history"], strict=False)
        ):
            raise ValueError(
                "Initial state or underlying sample order differed between the preliminary runs"
            )
    destination = Path(config.output) / "preliminary_review"
    review_figures(results, destination / "figures")
    for strategy, run in paths.items():
        from bioai_rf.reporting import generate_report

        started = perf_counter()
        generate_report(run, preliminary_summary=results[strategy])
        results[strategy]["performance"]["reporting_seconds"] = perf_counter() - started
    comparison = "\n\n".join(
        f"## {LABELS[name]}\n\n{learning_text(result)}" for name, result in results.items()
    )
    exposure = ""
    if augmented:
        total = results["corruption_augmented"]["augmentation"]["total"]
        counts = total["counts"]
        exposure = (
            f"The augmented arm delivered {counts['original']:,} original, {counts['gaussian_noise']:,} "
            f"noise, and {counts['gaussian_blur']:,} blur presentations with {total['errors']} augmentation errors. "
            "[Exposure counts and severity distribution](figures/augmentation_exposure.png)"
        )
    write_text(
        destination / "preliminary_comparison.md",
        f"""# Seed-42 preliminary comparison

The reviewed run(s) used 4,708 corrected development training images and 516 clean validation
images per completed epoch. Both arms use randomly initialized ResNet-18, the same sample order and
normalization, and one stage-specific validation protocol. The augmented arm mixes original images,
Gaussian noise, and Gaussian blur. Reduced contrast is reserved for future evaluation.

{comparison}

{exposure}

The majority-only clean-validation baseline is 73.84% accuracy and 50% balanced accuracy.
Inspect the loss and class curves, the strict validation-loss minimum, and any later divergence
between training and validation before advancing. This report contains no corrupted-condition
performance observations. The earlier benchmark exposure and unverified patient-level independence
remain relevant to later interpretation.

![Learning curves](figures/learning_curves.png)

[Class-sensitive diagnostics](figures/validation_classes.png) · [Optimization and timing](figures/optimizer_and_timing.png)

[Runtime assessment](runtime_projection.md)
""",
    )
    if augmented:
        forecasts = projections(results)
        write_runtime_report(destination, results, forecasts)
    else:
        forecasts = []
        write_text(
            destination / "runtime_projection.md",
            "# Runtime assessment\n\nBoth strategies are required for a six-model projection.\n",
        )
    write_json(
        destination / "preliminary_summary.json",
        {
            "strategies": results,
            "runtime_projection": forecasts,
            "reporting_wall_seconds": perf_counter() - began,
            "matched_initial_state_and_sample_order": bool(augmented),
        },
    )
    return destination


def write_runtime_report(destination: Path, results: dict, forecasts: list[dict]) -> None:
    perf_lines = []
    for name, result in results.items():
        p = result["performance"]
        perf_lines.append(
            f"- **{LABELS[name]}**. {p['process_wall_seconds']:.2f}s process wall time. First epoch "
            f"{p['first_epoch_seconds']:.2f}s. Complete epochs mean/median/range "
            f"{p['epoch_mean_seconds']:.2f}/{p['epoch_median_seconds']:.2f}/"
            f"{p['epoch_min_seconds']:.2f}–{p['epoch_max_seconds']:.2f}s. The steady median was "
            f"{p['steady_median_seconds']:.2f}s. Training {p['training_images_per_second']:.0f} images/s, "
            f"validation {p['validation_images_per_second']:.0f} images/s. "
            f"Dataset preparation {p['setup_dataset_seconds']:.2f}s, model initialization "
            f"{p['setup_model_seconds']:.2f}s, batch stream spans {p['train_batch_stream_seconds']:.2f}s, "
            f"augmentation {p['augmentation_seconds']:.2f}s, validation {p['validation_seconds']:.2f}s, "
            f"checkpoint writes {p['checkpoint_seconds']:.2f}s, and report {p['reporting_seconds']:.2f}s."
        )
    table = [
        "| Target | One clean / augmented (min) | All six (min) | Remaining epochs | Remaining clean / augmented (min) | Remaining combined and range (min) | Startup / remaining checkpoint overhead (min) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in forecasts:
        c, a = row["by_strategy"].values()
        table.append(
            f"| {row['epochs_per_model']} | {c['one_run_seconds'] / 60:.1f} / {a['one_run_seconds'] / 60:.1f} | "
            f"{row['three_runs_seconds'] / 60:.1f} | {row['remaining_epochs']} | "
            f"{c['remaining_seconds'] / 60:.1f} / {a['remaining_seconds'] / 60:.1f} | "
            f"{row['remaining_seconds'] / 60:.1f} ({row['remaining_low_seconds'] / 60:.1f}–{row['remaining_high_seconds'] / 60:.1f}) | "
            f"{(c['setup_seconds'] + a['setup_seconds']) / 60:.1f} / "
            f"{(c['remaining_checkpoint_seconds_included'] + a['remaining_checkpoint_seconds_included']) / 60:.1f} |"
        )
    write_text(
        destination / "runtime_projection.md",
        "# Preliminary runtime measurement and projection\n\n"
        + "\n".join(perf_lines)
        + "\n\n"
        + f"Already completed measured process time across both strategies was {forecasts[0]['already_measured_seconds']:.2f}s. "
        "Epochs include validation and checkpoint writes. Augmentation and CUDA batch stream spans overlap parts of training wall time. "
        "The GPU utilization and temperature readings are one snapshot per epoch.\n\n"
        + "\n".join(table)
        + "\n\n"
        "Projections assume six sequential runs on the same RTX 3070, using post-first-epoch "
        "medians and measured fixed process overhead. Remaining time credits both completed seed-42 runs. "
        "The range uses observed post-first-epoch minima and maxima expanded by 10%. "
        "It is a sensitivity range, not a prediction interval. Checkpoint writes are already included "
        "in epoch time and will vary with validation improvement and storage. Continuation copy and "
        "system contention may affect setup time. No stopping epoch is assumed. For the six-model "
        "workload, use separately authorized, resumable PowerShell runs to avoid an agent waiting "
        "on compute.\n",
    )
