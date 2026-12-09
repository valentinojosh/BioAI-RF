"""Verify explicit definitive checkpoints and summarize clean-validation training."""

import hashlib
import math
import pickle
from dataclasses import asdict, replace
from pathlib import Path

import torch

from bioai_rf.artifacts import file_hashes, timestamp, write_json
from bioai_rf.augmentation import WHEEL_SHA256, OfficialGaussian
from bioai_rf.checkpoints import check_compatibility, load_checkpoint
from bioai_rf.config import SEEDS, STRATEGIES, ExperimentConfig
from bioai_rf.models import PREPROCESSING, build_model, state_digest
from bioai_rf.preliminary import read_json
from bioai_rf.reporting import table
from bioai_rf.runtime import epoch_order
from bioai_rf.verification import write_text

EXPECTED_WORK = {
    "train_samples": 4708,
    "validation_samples": 516,
    "scheduled_train_batches": 148,
    "train_batches": 148,
    "validation_batches": 17,
}
LAYERS = ("early_conv", "intermediate_block", "head")
CATEGORIES = ("original", "gaussian_noise", "gaussian_blur")
STRATEGY_LABELS = {"clean": "Clean", "corruption_augmented": "Augmented"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _approved_identity(
    config: ExperimentConfig, run: Path, strategy: str, seed: int
) -> tuple[dict, dict]:
    manifest_path = Path(config.dataset.manifest)
    require(
        file_hashes(manifest_path)["sha256"] == config.dataset.manifest_sha256,
        "Approved correction manifest checksum changed",
    )
    dataset = read_json(manifest_path)
    require(
        dataset["approved_by_policy"] and dataset["remaining_train_val_exact_groups"] == 0,
        "Correction manifest no longer certifies clean development partitions",
    )
    expected_config = replace(
        config, strategy=strategy, training=replace(config.training, seed=seed)
    )
    augmented = strategy == "corruption_augmented"
    provider = OfficialGaussian(config.augmentation) if augmented else None
    expected = {
        "protocol": config.protocol,
        "run_id": run.name,
        "strategy": strategy,
        "seed": seed,
        "model_initialization": "random",
        "preprocessing": PREPROCESSING,
        "dataset_sha256": dataset["source_sha256"],
        "correction_manifest_sha256": config.dataset.manifest_sha256,
        "normalization": dataset["normalization"],
        "class_names": ["normal", "pneumonia"],
        "positive_class": 1,
        "augmentation_wheel_sha256": WHEEL_SHA256 if augmented else None,
        "augmentation_provider": provider.provenance() if provider else {"mode": "identity"},
        "training_signature": expected_config.training_signature("full"),
        "test_protocol": {
            "calibration": asdict(config.calibration),
            "corruptions": list(config.dataset.corruptions),
            "severities": list(config.dataset.severities),
        },
    }
    return expected, dataset


def _verify_validation(row: dict, val_counts: list[int], label: str) -> None:
    tn, fp, fn, tp = [row[key] for key in ("val_tn", "val_fp", "val_fn", "val_tp")]
    require(
        all(type(x) is int and x >= 0 for x in (tn, fp, fn, tp)),
        f"{label} invalid confusion counts",
    )
    require(
        [tn + fp, fn + tp] == val_counts
        and tn + fn == row["val_predicted_normal"]
        and tp + fp == row["val_predicted_pneumonia"],
        f"{label} confusion counts, label counts or prediction counts differ",
    )
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    expected = {
        "val_accuracy": (tn + tp) / sum(val_counts),
        "val_balanced_accuracy": (sensitivity + specificity) / 2,
        "val_sensitivity": sensitivity,
        "val_specificity": specificity,
        "val_precision": tp / (tp + fp) if tp + fp else None,
        "val_f1": 2 * tp / (2 * tp + fp + fn),
    }
    for key, value in expected.items():
        actual = row[key]
        if value is None:
            require(actual is None, f"{label} invalid {key}")
        else:
            require(
                type(actual) in (float, int) and math.isclose(actual, value, rel_tol=1e-12),
                f"{label} {key} is inconsistent with confusion counts",
            )
    require(
        0 <= row["val_auroc"] <= 1 and 0 <= row["train_accuracy"] <= 1,
        f"{label} invalid AUROC or training accuracy",
    )


def _verify_history(
    config: ExperimentConfig, latest: dict, dataset: dict, amp: bool, preliminary_epochs: int
) -> dict:
    history = latest["history"]
    target = config.profiles.full_epochs
    require(
        type(latest["epoch"]) is int and 1 <= latest["epoch"] == len(history) <= target,
        "Invalid completed epoch count in the latest checkpoint",
    )
    require(
        dataset["corrected"]["train"]["n"] == EXPECTED_WORK["train_samples"]
        and dataset["corrected"]["val"]["n"] == EXPECTED_WORK["validation_samples"],
        "Unexpected approved development workload",
    )
    indices = dataset["indices"]["train"]
    options = config.training
    lr, best_loss, early_loss = options.learning_rate, math.inf, math.inf
    best_epoch = stale = scheduler_bad_epochs = updates = skips = 0
    previous_scale = None
    previous_warning = previous_unchanged = stopped = False
    numerical_warnings = []
    for epoch, row in enumerate(history, 1):
        label = f"Epoch {epoch}"
        profile = "preliminary" if epoch <= preliminary_epochs else "full"
        check_compatibility(row, {"epoch": epoch, "profile": profile, **EXPECTED_WORK})
        _verify_validation(row, dataset["corrected"]["val"]["class_counts"], label)
        order = epoch_order(len(indices), latest["seed"], epoch)
        # Hash the original image indices exactly as recorded by the training loop.
        encoded = "[" + ", ".join(str(indices[index]) for index in order) + "]"
        require(
            hashlib.sha256(encoded.encode()).hexdigest() == row["sample_order_sha256"],
            f"{label} sample order does not match the approved seed and partition",
        )
        require(
            all(
                row[key] == 0
                for key in (
                    "nonfinite_loss_batches",
                    "nonfinite_output_batches",
                    "nonfinite_probability_rows",
                )
            ),
            f"{label} contains non-finite numerical records",
        )
        require(
            all(
                math.isfinite(row[key]) and row[key] >= 0
                for key in (
                    "train_loss",
                    "val_loss",
                    "seconds",
                    "train_seconds",
                    "validation_seconds",
                    *(f"{layer}_max_abs_update" for layer in LAYERS),
                )
            ),
            f"{label} contains invalid loss, timing or parameter diagnostics",
        )
        if amp:
            for key in ("amp_scale_start", "amp_scale_end"):
                require(
                    type(row[key]) in (float, int) and math.isfinite(row[key]) and row[key] > 0,
                    f"{label} missing or invalid AMP scale",
                )
            require(
                previous_scale is None or row["amp_scale_start"] == previous_scale,
                f"{label} AMP scaler trajectory is discontinuous",
            )
            previous_scale = row["amp_scale_end"]
        updated = row["successful_optimizer_updates"]
        skipped = row["amp_skipped_batches"]
        require(
            type(updated) is int
            and type(skipped) is int
            and skipped >= 0
            and updated > 0
            and updated + skipped == row["train_batches"]
            and (amp or skipped == 0),
            f"{label} optimizer updates do not account for all training batches",
        )
        fraction = skipped / row["train_batches"]
        unchanged = row["unchanged_parameter_regions"]
        require(
            math.isclose(row["skipped_update_fraction"], fraction)
            and row["excessive_skipping"] is (fraction > 0.05)
            and bool(unchanged) == any(row[f"{layer}_max_abs_update"] == 0 for layer in LAYERS),
            f"{label} numerical warning fields do not match recorded measurements",
        )
        warning = row["excessive_skipping"]
        require(
            not (warning and previous_warning or unchanged and previous_unchanged),
            f"{label} contains consecutive numerical warnings",
        )
        if warning or unchanged:
            numerical_warnings.append(
                {
                    "epoch": epoch,
                    "excessive_skipping": warning,
                    "unchanged_parameter_regions": unchanged,
                }
            )
        previous_warning, previous_unchanged = warning, unchanged
        updates += updated
        skips += skipped

        require(row["learning_rate"] == lr, f"{label} learning-rate trajectory changed")
        validation_loss = row["val_loss"]
        if validation_loss < best_loss:
            best_epoch, best_loss = epoch, validation_loss
        if validation_loss < early_loss - options.improvement_tolerance:
            early_loss, stale, scheduler_bad_epochs = validation_loss, 0, 0
        else:
            stale += 1
            scheduler_bad_epochs += 1
        if scheduler_bad_epochs > options.scheduler_patience:
            lowered = max(options.minimum_lr, lr * options.scheduler_factor)
            if lr - lowered > 1e-8:
                lr = lowered
            scheduler_bad_epochs = 0
        stopped = epoch >= options.minimum_epochs and stale >= options.early_stopping_patience
        check_compatibility(
            row,
            {
                "best_epoch": best_epoch,
                "best_val_loss": best_loss,
                "stale_epochs": stale,
                "early_stopping": stopped,
                "next_learning_rate": lr,
            },
        )
        require(
            not stopped or epoch == len(history),
            f"{label} was eligible for stopping before the final epoch",
        )
    check_compatibility(
        latest,
        {
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "early_best": early_loss,
            "stale": stale,
        },
    )
    check_compatibility(
        latest["scheduler"],
        {
            "last_epoch": len(history),
            "best": early_loss,
            "num_bad_epochs": scheduler_bad_epochs,
            "_last_lr": [lr],
        },
    )
    reason = "early_stopping" if stopped else "epoch_target"
    require(
        stopped or len(history) == target,
        "Run stopped before the epoch target without approved early stopping",
    )
    return {
        "completion_reason": reason,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "optimizer_updates": updates,
        "skipped_optimizer_updates": skips,
        "numerical_warnings": numerical_warnings,
        "learning_rate": lr,
        "amp_scale": previous_scale,
    }


def _verify_augmentations(run: Path, latest: dict, strategy: str) -> dict:
    augmentation = read_json(run / "augmentation.json")
    require(
        augmentation["epochs"] == latest["augmentation_history"]
        and len(augmentation["epochs"]) == latest["epoch"],
        "Augmentation history differs from the latest checkpoint",
    )
    totals = dict.fromkeys(CATEGORIES, 0)
    all_levels = {name: [0] * 5 for name in CATEGORIES[1:]}
    seconds = 0.0
    for epoch, row in enumerate(augmentation["epochs"], 1):
        counts = row["counts"]
        require(
            set(counts) == set(CATEGORIES)
            and all(type(count) is int and count >= 0 for count in counts.values())
            and row["epoch"] == epoch
            and row["presentations"] == sum(counts.values()) == EXPECTED_WORK["train_samples"]
            and row["errors"] == 0
            and math.isfinite(row["seconds"])
            and row["seconds"] >= 0
            and (strategy != "clean" or counts["original"] == row["presentations"]),
            f"Invalid augmentation exposure for epoch {epoch}",
        )
        require(
            set(row["severity_counts_1_to_5"]) == set(all_levels),
            f"Invalid corruption categories at epoch {epoch}",
        )
        for name, levels in row["severity_counts_1_to_5"].items():
            require(
                len(levels) == 5
                and all(type(count) is int and count >= 0 for count in levels)
                and sum(levels) == counts[name],
                f"Corruption severity counts differ at epoch {epoch}",
            )
            all_levels[name] = [a + b for a, b in zip(all_levels[name], levels, strict=True)]
        for name, count in counts.items():
            totals[name] += count
        seconds += row["seconds"]
    require(
        strategy == "clean" or all(totals[name] > 0 for name in CATEGORIES[1:]),
        "Augmented training lacks an approved corruption exposure",
    )
    presentations = sum(totals.values())
    evidence = {
        "counts": totals,
        "presentations": presentations,
        "severity_counts_1_to_5": all_levels,
        "errors": 0,
        "seconds": seconds,
        "proportions": {name: count / presentations for name, count in totals.items()},
    }
    check_compatibility(augmentation["total"], evidence)
    return evidence


def _verify_model_state(
    config: ExperimentConfig, latest: dict, best: dict, evidence: dict, amp: bool
) -> dict:
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = build_model(config.model, seed=latest["seed"])
    require(
        state_digest(model) == latest["initial_model_sha256"],
        "Recorded random initialization hash differs",
    )
    reference = model.state_dict()
    digests = {}
    for role, state in (("latest", latest), ("best", best)):
        weights = state["model_state"]
        require(
            weights.keys() == reference.keys()
            and all(
                isinstance(value, torch.Tensor)
                and value.shape == reference[key].shape
                and value.dtype == reference[key].dtype
                and torch.isfinite(value).all().item()
                for key, value in weights.items()
            ),
            f"{role} checkpoint model tensors have an invalid shape, dtype or value",
        )
        model.load_state_dict(weights)
        digests[f"{role}_model_sha256"] = state_digest(model)
    optimizer = latest["optimizer"]
    groups = optimizer["param_groups"]
    require(len(groups) == 1, "Unexpected number of AdamW parameter groups")
    group = groups[0]
    params = group["params"]
    check_compatibility(
        group, {"lr": evidence["learning_rate"], "weight_decay": config.training.weight_decay}
    )
    require(
        len(params) == len(set(params)) == len(list(model.parameters()))
        and set(optimizer["state"]) == set(params)
        and {item["step"].item() for item in optimizer["state"].values()}
        == {evidence["optimizer_updates"]},
        "AdamW states do not match the recorded optimizer steps and trainable parameters",
    )
    require(
        not amp or latest["scaler"]["scale"] == evidence["amp_scale"],
        "Saved AMP scaler does not match the final epoch",
    )
    require(
        {"torch", "cuda", "numpy", "python"} <= latest["rng"].keys(),
        "Saved RNG state is incomplete",
    )
    return digests


def _verify_continuation(
    config: ExperimentConfig,
    run: Path,
    preliminary: Path | None,
    metadata: dict,
    latest: dict,
    best_hash: str,
) -> dict | None:
    startup = [event for event in metadata["sessions"] if event["profile"] == "full"]
    require(
        bool(startup)
        and all(event["target_epochs"] == config.profiles.full_epochs for event in startup),
        "Missing or incompatible full training session metadata",
    )
    source_epochs = config.profiles.preliminary_epochs if preliminary else 0
    require(
        startup[0]["resumed_after_epoch"] == source_epochs,
        "Research session did not start from the intended epoch",
    )
    if preliminary is None:
        require(
            not (run / "continuation.json").exists(),
            "Fresh seed has unexpected continuation provenance",
        )
        return None
    preliminary = preliminary.resolve()
    require(
        preliminary.parent == Path(config.output).resolve() / "preliminary",
        "Invalid preliminary source path",
    )
    latest_source_path = preliminary / "checkpoints" / "latest.pt"
    base = load_checkpoint(latest_source_path)
    base_best = file_hashes(preliminary / "checkpoints" / "best.pt")["sha256"]
    check_compatibility(
        base,
        {
            "kind": "resume",
            "profile": "preliminary",
            "run_id": preliminary.name,
            "epoch": source_epochs,
            "training_signature": latest["training_signature"],
            "initial_model_sha256": latest["initial_model_sha256"],
            "augmentation_provider": latest["augmentation_provider"],
            "correction_manifest_sha256": latest["correction_manifest_sha256"],
            "normalization": latest["normalization"],
        },
    )
    source_steps = sum(row["successful_optimizer_updates"] for row in base["history"])
    require(
        {item["step"].item() for item in base["optimizer"]["state"].values()} == {source_steps}
        and base["scheduler"]["last_epoch"] == source_epochs,
        "Preliminary optimizer and scheduler state does not establish continuation",
    )
    source = {
        "preliminary_run_id": preliminary.name,
        "preliminary_latest_sha256": file_hashes(latest_source_path)["sha256"],
        "preliminary_best_sha256": base_best,
        "resumed_after_epoch": source_epochs,
        "optimizer_steps_per_parameter": source_steps,
        "scheduler_last_epoch": source_epochs,
    }
    check_compatibility(
        read_json(run / "continuation.json"),
        {
            **source,
            "scaler_before_continuation": base["scaler"],
            "early_stopping_before_continuation": {
                "best": base["early_best"],
                "stale": base["stale"],
            },
        },
    )
    require(
        startup[0]["resumed_checkpoint_sha256"] == source["preliminary_latest_sha256"],
        "First full session checkpoint hash does not match the approved preliminary source",
    )
    require(
        base["history"] == latest["history"][:source_epochs]
        and base["augmentation_history"] == latest["augmentation_history"][:source_epochs]
        and latest["history"][source_epochs]["epoch"] == source_epochs + 1,
        "The preliminary epoch histories were changed or not preserved",
    )
    if latest["best_epoch"] <= source_epochs:
        require(
            best_hash == base_best,
            "Preliminary-selected best checkpoint was not preserved byte-for-byte",
        )
    return source


def _epoch_timings(run: Path, latest: dict) -> tuple[dict, list[float]]:
    timing = read_json(run / "timing.json")
    measured = {}
    for item in timing["checkpoint_writes"]:
        epoch, seconds = item["epoch"], item["complete_epoch_seconds"]
        require(
            type(epoch) is int
            and 1 <= epoch <= latest["epoch"]
            and epoch not in measured
            and math.isfinite(seconds)
            and seconds >= 0,
            "Invalid or repeated epoch timing record",
        )
        measured[epoch] = seconds
    epoch_seconds = [measured.get(row["epoch"], row["seconds"]) for row in latest["history"]]
    return {
        "complete_epoch_seconds_or_history_fallback": sum(epoch_seconds),
        "epochs_with_checkpoint_timing": len(measured),
        "recorded_session_wall_seconds": sum(row["wall_seconds"] for row in timing["sessions"]),
        "final_checkpoint_training_loop_seconds": latest["total_seconds"],
    }, epoch_seconds


def verify_run(
    config: ExperimentConfig, run: Path, strategy: str, seed: int, preliminary: Path | None = None
) -> dict:
    """Validate one completed research run without opening test images or running inference."""
    run = run.resolve()
    preliminary_epochs = config.profiles.preliminary_epochs if preliminary else 0
    require(
        run.parent == Path(config.output).resolve() / "research",
        "Research run is outside the active namespace",
    )
    require(
        strategy in STRATEGIES and seed in SEEDS and (seed == 42) == (preliminary is not None),
        "Research strategy, seed or preliminary source is incompatible",
    )
    for name in ("numerical_failure.json", "augmentation_failure.json"):
        require(not (run / name).exists(), f"Unresolved engineering failure recorded in {name}")
    expected, dataset = _approved_identity(config, run, strategy, seed)
    status = read_json(run / "training_status.json")
    metadata = read_json(run / "metadata.json")
    development = read_json(run / "training_dataset.json")
    freeze = read_json(run / "freeze.json")
    latest_path, best_path = (run / "checkpoints" / name for name in ("latest.pt", "best.pt"))
    latest, best = load_checkpoint(latest_path), load_checkpoint(best_path)
    # The run id copied with a seed-42 preliminary-selected best may retain its original name.
    best_run_id = (
        preliminary.name if preliminary and best["epoch"] <= preliminary_epochs else run.name
    )
    amp = config.training.device == "cuda" and config.training.mixed_precision
    initial = latest["initial_model_sha256"]
    common = {**expected, "initial_model_sha256": initial}
    check_compatibility(
        metadata,
        {
            **common,
            "profile": "full",
            "amp": amp,
            "target_epochs": config.profiles.full_epochs,
            "training_samples": EXPECTED_WORK["train_samples"],
            "validation_samples": EXPECTED_WORK["validation_samples"],
        },
    )
    check_compatibility(
        development, {key: common[key] for key in ("correction_manifest_sha256", "normalization")}
    )
    require(
        development["files"][0]["sha256"] == dataset["source_sha256"]
        and all(
            development["splits"][name]["n"] == dataset["corrected"][name]["n"]
            and development["splits"][name]["class_counts"]
            == dataset["corrected"][name]["class_counts"]
            for name in ("train", "val")
        ),
        "Persisted development dataset identity does not match approved manifest",
    )
    check_compatibility(latest, {**common, "kind": "resume", "profile": "full"})
    check_compatibility(best, {**common, "kind": "selected", "run_id": best_run_id})
    evidence = _verify_history(config, latest, dataset, amp, preliminary_epochs)
    check_compatibility(
        status,
        {
            "status": evidence["completion_reason"],
            "profile": "full",
            "completed_epochs": latest["epoch"],
            "best_epoch": evidence["best_epoch"],
            "best_val_loss": evidence["best_val_loss"],
            "total_seconds": latest["total_seconds"],
        },
    )
    check_compatibility(
        best, {"epoch": evidence["best_epoch"], "val_loss": evidence["best_val_loss"]}
    )
    latest_hash, best_hash = (file_hashes(path)["sha256"] for path in (latest_path, best_path))
    check_compatibility(
        read_json(run / "checkpoint_metadata.json"),
        {
            **{
                key: common[key]
                for key in (
                    "protocol",
                    "strategy",
                    "seed",
                    "initial_model_sha256",
                    "normalization",
                    "correction_manifest_sha256",
                    "augmentation_provider",
                )
            },
            "profile": "full",
            "latest_sha256": latest_hash,
            "completed_epochs": latest["epoch"],
            "best": {
                "epoch": evidence["best_epoch"],
                "validation_loss": evidence["best_val_loss"],
                "checkpoint_sha256": best_hash,
            },
        },
    )
    selected = run / "checkpoints" / f"best-epoch-{evidence['best_epoch']:03d}.pt"
    require(
        file_hashes(selected)["sha256"] == best_hash,
        "Published best checkpoint differs from its selection",
    )
    check_compatibility(
        freeze,
        {
            **common,
            "epoch": evidence["best_epoch"],
            "validation_loss": evidence["best_val_loss"],
            "checkpoint_sha256": best_hash,
            "stopping_reason": evidence["completion_reason"],
        },
    )
    require(bool(freeze["frozen_at"]), "Freeze timestamp is missing")
    rows = table(run / "training_history.csv")
    require(len(rows) == latest["epoch"], "Training history CSV length differs from checkpoint")
    for row, recorded in zip(rows, latest["history"], strict=True):
        require(
            all(
                row.get(key) == ("" if value is None else str(value))
                for key, value in recorded.items()
            ),
            f"Training history CSV differs at epoch {recorded['epoch']}",
        )
    timings, epoch_seconds = _epoch_timings(run, latest)
    state_hashes = _verify_model_state(config, latest, best, evidence, amp)
    continuation = _verify_continuation(config, run, preliminary, metadata, latest, best_hash)
    return {
        **evidence,
        **state_hashes,
        "run_dir": str(run),
        "run_id": run.name,
        "strategy": strategy,
        "seed": seed,
        "completed_epochs": latest["epoch"],
        "initial_model_sha256": initial,
        "correction_manifest_sha256": config.dataset.manifest_sha256,
        "normalization": expected["normalization"],
        "latest_checkpoint": str(latest_path),
        "latest_sha256": latest_hash,
        "best_checkpoint": str(best_path),
        "best_sha256": best_hash,
        "timing": timings,
        "epoch_seconds": epoch_seconds,
        "history": latest["history"],
        "augmentation": _verify_augmentations(run, latest, strategy),
        "continuation": continuation,
    }


def _verified_models(config: ExperimentConfig, manifest: dict, repo: Path) -> list[dict]:
    planned = {(strategy, seed) for strategy in STRATEGIES for seed in SEEDS}
    entries = manifest["models"]
    require(
        manifest["protocol"] == config.protocol
        and len(entries) == len(planned)
        and {(item["strategy"], item["seed"]) for item in entries} == planned,
        "Manifest must explicitly identify all six research strategy-seed pairs",
    )
    source_paths = [repo / item["run_dir"] for item in entries]
    require(
        len({path.resolve() for path in source_paths}) == len(planned),
        "Manifest references one research directory more than once",
    )
    records = []
    for item, path in zip(entries, source_paths, strict=True):
        require(
            item["status"] == "complete",
            f"Model {item['strategy']} seed {item['seed']} is incomplete",
        )
        source = repo / item["preliminary_dir"] if item["preliminary_dir"] else None
        check_compatibility(
            read_json(path / "orchestration.json"),
            {
                "experiment_id": manifest["experiment_id"],
                **{k: item[k] for k in ("run_id", "strategy", "seed")},
            },
        )
        evidence = verify_run(config, path, item["strategy"], item["seed"], source)
        check_compatibility(
            evidence,
            {
                **item["checkpoint_hashes"],
                "completed_epochs": item["completed_epochs"],
                "completion_reason": item["completion_reason"],
            },
        )
        for key in ("run_dir", "latest_checkpoint", "best_checkpoint"):
            evidence[key] = Path(evidence[key]).relative_to(repo).as_posix()
        records.append(evidence)
    for seed in SEEDS:
        left, right = [row for row in records if row["seed"] == seed]
        require(
            left["initial_model_sha256"] == right["initial_model_sha256"]
            and all(
                a["sample_order_sha256"] == b["sample_order_sha256"]
                for a, b in zip(left["history"], right["history"], strict=False)
            ),
            f"Matched initial state or overlapping sample order differs for seed {seed}",
        )
    return records


def _metric_snapshot(row: dict) -> dict:
    return {
        key: row[key]
        for key in (
            "epoch",
            "val_loss",
            "val_accuracy",
            "val_balanced_accuracy",
            "val_auroc",
            "val_sensitivity",
            "val_specificity",
            "val_precision",
            "val_f1",
            "val_tp",
            "val_tn",
            "val_fp",
            "val_fn",
            "val_predicted_normal",
            "val_predicted_pneumonia",
        )
    }


def _plot_records(records: list[dict], directory: Path) -> None:
    from bioai_rf.reporting import COLORS, plt, save_figure

    panels = {
        "learning_curves": (
            ("train_loss", "Training loss"),
            ("train_accuracy", "Training accuracy"),
        ),
        "validation_curves": (
            ("val_loss", "Clean validation loss"),
            ("val_accuracy", "Clean validation accuracy"),
            ("val_balanced_accuracy", "Clean validation balanced accuracy"),
            ("val_auroc", "Clean validation AUROC"),
        ),
        "optimizer_and_timing": (
            ("learning_rate", "AdamW learning rate"),
            ("epoch_seconds", "Epoch wall time (s)"),
            ("successful_optimizer_updates", "Executed optimizer updates"),
            ("amp_skipped_batches", "Skipped optimizer updates"),
        ),
    }
    styles = ("-", "--", ":")
    for name, specs in panels.items():
        figure, axes = plt.subplots(
            len(specs) // 2, 2, figsize=(10.5, 3.5 * (len(specs) // 2)), layout="constrained"
        )
        for ax, (key, title) in zip(axes.flat, specs, strict=True):
            for record in records:
                strategy, seed, rows = record["strategy"], record["seed"], record["history"]
                values = (
                    record["epoch_seconds"] if key == "epoch_seconds" else [r[key] for r in rows]
                )
                ax.plot(
                    [r["epoch"] for r in rows],
                    values,
                    color=COLORS[STRATEGIES.index(strategy)],
                    linestyle=styles[SEEDS.index(seed)],
                    label=f"{STRATEGY_LABELS[strategy]} · {seed}",
                )
            ax.set(title=title, xlabel="Completed epoch")
            ax.grid(alpha=0.22)
            if "accuracy" in key or key == "val_auroc":
                ax.set_ylim(0.0, 1.02)
        axes.flat[0].legend(ncols=2, fontsize=7)
        save_figure(figure, directory, name)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    labels = [f"{STRATEGY_LABELS[r['strategy']]}\n{r['seed']}" for r in records]
    bottom = [0] * len(records)
    for index, category in enumerate(CATEGORIES):
        values = [r["augmentation"]["counts"][category] for r in records]
        axes[0].bar(
            labels,
            values,
            bottom=bottom,
            label=category.replace("_", " ").title(),
            color=COLORS[index],
        )
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    for record in records:
        if record["strategy"] == "corruption_augmented":
            for index, (category, levels) in enumerate(
                record["augmentation"]["severity_counts_1_to_5"].items()
            ):
                seed = record["seed"]
                axes[1].plot(
                    range(1, 6),
                    levels,
                    color=COLORS[index + 1],
                    linestyle=styles[SEEDS.index(seed)],
                    label=f"{category.replace('gaussian_', '').title()} · {seed}",
                )
    axes[0].set(title="Total training presentations", ylabel="Image presentations")
    axes[1].set(
        title="Gaussian augmentation by severity", xlabel="Official severity", xticks=range(1, 6)
    )
    for ax in axes:
        ax.legend(fontsize=7)
    save_figure(figure, directory, "augmentation_exposure")


def _training_report(output: Path, report: dict) -> None:
    rows = [
        "| Strategy | Seed | Epochs | Stop | Best epoch | Best loss | Best balanced acc. | Final balanced acc. | Final AUROC | Updates | Skips |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["models"]:
        selected, final = r["selected_validation"], r["final_validation"]
        rows.append(
            f"| {STRATEGY_LABELS[r['strategy']]} | {r['seed']} | {r['completed_epochs']} | "
            f"{r['completion_reason'].replace('_', ' ')} | {r['best_epoch']} | {r['best_val_loss']:.4f} | "
            f"{selected['val_balanced_accuracy']:.2%} | {final['val_balanced_accuracy']:.2%} | "
            f"{final['val_auroc']:.4f} | {r['optimizer_updates']:,} | {r['skipped_optimizer_updates']:,} |"
        )
    diagnostics = []
    for r in report["models"]:
        times, counts = r["timing"], r["augmentation"]["counts"]
        warnings = ", ".join(str(item["epoch"]) for item in r["numerical_warnings"]) or "none"
        diagnostics.append(
            f"- **{STRATEGY_LABELS[r['strategy']]} seed {r['seed']}**. Run `{r['run_id']}`. "
            f"{times['complete_epoch_seconds_or_history_fallback']:.1f} seconds across recorded epochs. "
            f"{counts['original']:,} original, {counts['gaussian_noise']:,} noise and "
            f"{counts['gaussian_blur']:,} blur presentations. Numerical warning epochs were {warnings}. "
            f"Selected SHA-256 `{r['best_sha256']}`."
        )
    write_text(
        output / "training_report.md",
        "# Definitive training completion report\n\n"
        f"Experiment `{report['experiment_id']}` completed and verified all six planned research models. "
        "The two seed-42 histories retain their original ten preliminary epochs. The remaining seed pairs "
        "started from their recorded random initializations. All assessment used training records and clean validation. "
        "Corruption robustness and final test performance are reserved for the separate evaluation stage.\n\n"
        + "\n".join(rows)
        + "\n\n## Run diagnostics\n\n"
        + "\n".join(diagnostics)
        + "\n\n"
        "Recorded epoch time includes checkpoint overhead where the timing observation was saved. "
        "Missing timing observations use the corresponding recorded training epoch duration. "
        "The structured completion file contains repository-relative checkpoint paths, both file hashes, "
        "selected and final confusion counts, augmentation totals and detailed timing.\n\n"
        "![Training curves](figures/learning_curves.png)\n\n"
        "[Clean validation curves](figures/validation_curves.png) · "
        "[Optimizer and timing](figures/optimizer_and_timing.png) · "
        "[Augmentation exposure](figures/augmentation_exposure.png)\n",
    )


def verify_experiment(config: ExperimentConfig, manifest: dict, repo: Path, output: Path) -> dict:
    """Authenticate the six manifest-bound runs and generate training-only review evidence."""
    repo = repo.resolve()
    report = {
        "verified": False,
        "protocol": config.protocol,
        "experiment_id": manifest["experiment_id"],
    }
    try:
        records = _verified_models(config, manifest, repo)
        _plot_records(records, output / "figures")
        models = []
        for record in records:
            fields = {
                key: value
                for key, value in record.items()
                if key not in ("history", "epoch_seconds")
            }
            history = record["history"]
            models.append(
                {
                    **fields,
                    "selected_validation": _metric_snapshot(history[record["best_epoch"] - 1]),
                    "final_validation": _metric_snapshot(history[-1]),
                }
            )
        report.update(models=models, verified_at=timestamp())
        _training_report(output, report)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        EOFError,
        RuntimeError,
        pickle.UnpicklingError,
    ) as exc:
        write_json(output / "completion.json", {**report, "verified": False, "error": str(exc)})
        raise
    report["verified"] = True
    write_json(output / "completion.json", report)
    return report
