"""Validation-driven ResNet training with Windows-friendly epoch recovery."""

import json
import logging
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import yaml
from torch import nn

from bioai_rf.artifacts import (
    atomic_path,
    exclusive,
    file_hashes,
    new_run,
    run_log,
    timestamp,
    write_json,
)
from bioai_rf.augmentation import WHEEL_SHA256, OfficialGaussian, TrainingAugmentation
from bioai_rf.checkpoints import (
    CheckpointManager,
    check_compatibility,
    load_checkpoint,
    restore_rng,
    rng_state,
)
from bioai_rf.config import ExperimentConfig
from bioai_rf.datasets.base import DatasetAdapter, Samples
from bioai_rf.diagnostics import BatchTiming, OptimizerUpdates, numerical_warnings
from bioai_rf.metrics import classification
from bioai_rf.models import PREPROCESSING, Preprocess, build_model, state_digest
from bioai_rf.research_control import (
    finish_atomic_write,
    identity,
    mark_managed,
    promote_preliminary,
    training_gate,
)
from bioai_rf.runtime import (
    device_for,
    environment,
    epoch_order,
    loader,
    seed_all,
    subset_indices,
    telemetry,
)

LOG = logging.getLogger("bioai_rf")
NAMESPACES = {"smoke": "smoke", "preliminary": "preliminary", "full": "research"}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def epoch_pass(
    model,
    batches,
    preprocess,
    device,
    loss_fn,
    *,
    optimizer=None,
    scaler=None,
    progress=None,
    augmentation=None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    amp = scaler is not None and scaler.is_enabled()
    loss_total = torch.zeros((), device=device)
    collected_labels = []
    collected_probabilities = []
    updates = OptimizerUpdates()
    timing = BatchTiming(device)
    processed = 0
    invalid = torch.zeros(2, device=device, dtype=torch.int32)
    scale_before = scaler.get_scale() if training and amp else None
    with updates.track(optimizer), torch.set_grad_enabled(training):
        for index, (images, labels) in enumerate(batches, 1):
            if augmentation is not None:
                images = augmentation.batch(images)
            batch_start = timing.start()
            labels = labels.to(device, non_blocking=True)
            images = preprocess(images.to(device, non_blocking=True))
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            invalid[0] += ~torch.isfinite(loss.detach())
            invalid[1] += ~torch.isfinite(logits.detach()).all()
            loss_total += loss.detach().float() * len(labels)
            collected_labels.append(labels.detach())
            collected_probabilities.append(logits.detach().float().softmax(dim=1))
            timing.end(batch_start)
            processed += 1
            if progress:
                progress(index, len(batches))
    targets = torch.cat(collected_labels).cpu().numpy()
    probs = torch.cat(collected_probabilities).cpu().numpy()
    mean_loss = float(loss_total.item() / len(targets))
    invalid_loss, invalid_output = invalid.cpu().tolist()
    return {
        "loss": mean_loss,
        "labels": targets,
        "probabilities": probs,
        "batches": processed,
        "scheduled_batches": len(batches),
        "successful_optimizer_updates": updates.completed,
        "amp_scale_start": scale_before,
        "amp_scale_end": scaler.get_scale() if training and amp else None,
        "nonfinite_loss_batches": invalid_loss,
        "nonfinite_output_batches": invalid_output,
        "nonfinite_probability_rows": int((~np.isfinite(probs).all(axis=1)).sum()),
        "batch_seconds_excluding_loader_and_augmentation": timing.seconds(),
    }


def verify_pass(result: dict, run_dir: Path, epoch: int, split: str, expected_samples: int) -> None:
    findings = {
        key: result[key]
        for key in (
            "nonfinite_loss_batches",
            "nonfinite_output_batches",
            "nonfinite_probability_rows",
        )
    }
    if any(findings.values()) or not np.isfinite(result["loss"]):
        write_json(run_dir / "numerical_failure.json", {"epoch": epoch, "split": split, **findings})
        raise ValueError(f"Non-finite {split} loss or outputs at epoch {epoch}")
    if (
        result["batches"] != result["scheduled_batches"]
        or len(result["labels"]) != expected_samples
    ):
        raise ValueError(f"Incomplete {split} workload at epoch {epoch}")


class Trainer:
    def __init__(self, config: ExperimentConfig, adapter: DatasetAdapter) -> None:
        self.config = config
        self.adapter = adapter

    def train(
        self,
        profile: str,
        resume: Path | None = None,
        *,
        smoke_epochs: int | None = None,
        budget_seconds: int | None = None,
        run_id: str | None = None,
        experiment_id: str | None = None,
        expected_resume_sha256: str | None = None,
        register_checkpoint=None,
    ) -> Path:
        config = self.config
        target = config.profiles.epochs(profile)
        session_start = perf_counter()
        if budget_seconds is not None and (
            profile != "preliminary" or not 1 <= budget_seconds <= 1800
        ):
            raise ValueError("A 1–1800 second budget applies only to preliminary training")
        if profile != "full" and config.training.seed != 42:
            raise ValueError("Smoke and preliminary stages require seed 42")
        if smoke_epochs is not None:
            if profile != "smoke" or not 1 <= smoke_epochs <= 2:
                raise ValueError("Smoke epoch target must be 1 or 2 and applies only to smoke")
            target = smoke_epochs
        root = Path(config.output).resolve()
        if any((run_id, experiment_id, expected_resume_sha256)) and (
            profile not in ("full", "smoke")
            or not (run_id and experiment_id)
            or (resume is None) != (expected_resume_sha256 is None)
        ):
            raise ValueError(
                "Managed identity and checkpoint hash require an explicit research or smoke experiment"
            )
        ownership = (
            {
                "experiment_id": identity(experiment_id),
                "run_id": identity(run_id),
                "strategy": config.strategy,
                "seed": config.training.seed,
            }
            if experiment_id
            else None
        )
        with training_gate(root, config.training.device, experiment_id):
            return self._dispatch(
                profile,
                target,
                resume,
                session_start,
                budget_seconds,
                ownership,
                expected_resume_sha256,
                register_checkpoint,
            )

    def _dispatch(
        self,
        profile,
        target,
        resume,
        session_start,
        budget_seconds,
        ownership,
        expected_resume_sha256,
        register_checkpoint,
    ) -> Path:
        config = self.config
        device = device_for(config.training.device)
        root = Path(config.output).resolve()
        namespace = root / NAMESPACES[profile]
        if len(self.adapter.metadata.classes) != config.model.classes:
            raise ValueError("Model class count disagrees with the dataset")
        if resume is not None:
            resume = resume.resolve()
            run_dir = resume.parent.parent
            allowed = {namespace, root / "preliminary"} if profile == "full" else {namespace}
            if resume != run_dir / "checkpoints" / "latest.pt" or run_dir.parent not in allowed:
                raise ValueError(
                    "Resume requires latest.pt from a compatible active stage; smoke and legacy are isolated"
                )
            if ownership and run_dir.name != ownership["run_id"]:
                raise ValueError("Checkpoint run directory differs from the declared managed run")
            if expected_resume_sha256 and file_hashes(resume)["sha256"] != expected_resume_sha256:
                raise ValueError("Resume checkpoint differs from the verified launcher hash")
            if run_dir.parent != namespace:
                previous = load_checkpoint(resume)
                check_compatibility(
                    previous,
                    {
                        "run_id": run_dir.name,
                        "kind": "resume",
                        "training_signature": config.training_signature(profile),
                    },
                )
                destination = namespace / run_dir.name
                promote_preliminary(run_dir, destination, previous, ownership)
                run_dir = destination
                resume = run_dir / "checkpoints" / "latest.pt"
        elif ownership:
            run_dir = namespace / ownership["run_id"]
            with finish_atomic_write():
                run_dir.mkdir(parents=True)
                mark_managed(run_dir, ownership)
        else:
            run_dir = new_run(namespace, f"{config.strategy}-{config.training.seed}")
        with exclusive(run_dir / ".training.lock"), run_log(run_dir / "logs" / "train.log"):
            mark_managed(run_dir, ownership)
            LOG.info("Training run %s", run_dir)
            if (run_dir / "freeze.json").exists():
                raise ValueError(
                    "This research run has been frozen. Start a new run to train again."
                )
            self._run(
                run_dir,
                profile,
                target,
                device,
                resume,
                session_start,
                budget_seconds,
                register_checkpoint,
            )
        return run_dir

    def _run(
        self,
        run_dir: Path,
        profile: str,
        target: int,
        device: torch.device,
        resume: Path | None,
        session_start: float,
        budget_seconds: int | None,
        register_checkpoint=None,
    ) -> None:
        config, adapter = self.config, self.adapter
        options = config.training
        manager = CheckpointManager(run_dir)
        amp = device.type == "cuda" and options.mixed_precision
        state = load_checkpoint(resume) if resume else None
        resume_digest = file_hashes(resume)["sha256"] if resume else None
        if state is not None:
            check_compatibility(
                state,
                {
                    "kind": "resume",
                    "run_id": run_dir.name,
                    "training_signature": config.training_signature(profile),
                },
            )
            if state["epoch"] > target:
                raise ValueError(
                    "The configured epoch target is below the checkpoint's completed epoch"
                )
        seed_all(options)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        validated = adapter.validate(include_corruptions=False)
        normalization = validated["normalization"]
        manifest_sha = validated["correction_manifest_sha256"]
        if manifest_sha != config.dataset.manifest_sha256:
            raise ValueError("Dataset manifest does not match the approved training configuration")
        train, validation = adapter.split("train"), adapter.split("val")
        training_indices = adapter.original_indices("train")
        validation_indices = adapter.original_indices("val")
        if profile == "smoke":
            train_selected = subset_indices(train.labels, config.profiles.smoke_train, options.seed)
            val_selected = subset_indices(
                validation.labels, config.profiles.smoke_validation, options.seed + 1
            )
            train = Samples(train.images[train_selected], train.labels[train_selected])
            validation = Samples(validation.images[val_selected], validation.labels[val_selected])
            training_indices = [training_indices[i] for i in train_selected]
            validation_indices = [validation_indices[i] for i in val_selected]
        data_seconds = perf_counter() - session_start
        initializing = perf_counter()
        model = build_model(config.model, seed=options.seed)
        initial_hash = state_digest(model)
        model = model.to(device)
        synchronize(device)
        model_seconds = perf_counter() - initializing
        provider = (
            OfficialGaussian(config.augmentation)
            if config.strategy == "corruption_augmented"
            else None
        )
        fixed = {
            "run_id": run_dir.name,
            "class_names": list(adapter.metadata.classes),
            "positive_class": adapter.metadata.positive_class,
            "dataset_sha256": validated["files"][0]["sha256"],
            "preprocessing": PREPROCESSING,
            "protocol": config.protocol,
            "strategy": config.strategy,
            "seed": options.seed,
            "initial_model_sha256": initial_hash,
            "model_initialization": config.model.initialization,
            "correction_manifest_sha256": manifest_sha,
            "normalization": normalization,
            "augmentation_wheel_sha256": WHEEL_SHA256 if provider else None,
            "augmentation_provider": provider.provenance() if provider else {"mode": "identity"},
            "augmentation_rng": "seed/epoch substreams 101 selection, 102 severity, 103 corruption",
            "training_signature": config.training_signature(profile),
            "test_protocol": {
                "calibration": asdict(config.calibration),
                "corruptions": list(config.dataset.corruptions),
                "severities": list(config.dataset.severities),
            },
        }
        if state is not None:
            check_compatibility(state, {"kind": "resume", **fixed})
            manager.publish(state)
        write_json(run_dir / "training_dataset.json", validated)
        if profile == "smoke":
            write_json(
                run_dir / "smoke_subset.json",
                {
                    "train_original_indices": training_indices,
                    "validation_original_indices": validation_indices,
                    "train_labels": train.labels.tolist(),
                    "validation_labels": validation.labels.tolist(),
                },
            )
        preprocess = Preprocess(normalization["mean"], normalization["std"]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=options.scheduler_patience,
            factor=options.scheduler_factor,
            min_lr=options.minimum_lr,
            threshold=options.improvement_tolerance,
            threshold_mode="abs",
        )
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        history, best_epoch, best_loss, early_best, stale, prior_seconds = (
            [],
            0,
            float("inf"),
            float("inf"),
            0,
            0.0,
        )
        augmentation_history = []
        timing_path = run_dir / "timing.json"
        timing = (
            json.loads(timing_path.read_text(encoding="utf-8"))
            if resume and timing_path.exists()
            else {"sessions": [], "checkpoint_writes": []}
        )
        if state is not None:
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            restore_rng(state["rng"])
            history = state["history"]
            augmentation_history = state["augmentation_history"]
            best_epoch, best_loss = state["best_epoch"], state["best_loss"]
            early_best, stale = state["early_best"], state["stale"]
            prior_seconds = state["total_seconds"]
        with atomic_path(run_dir / "config.yaml") as temporary:
            temporary.write_text(
                yaml.safe_dump(config.resolved(), sort_keys=False), encoding="utf-8"
            )
        metadata_path = run_dir / "metadata.json"
        sessions = []
        if resume and metadata_path.is_file():
            prior = json.loads(metadata_path.read_text(encoding="utf-8"))
            sessions = prior.get("sessions") or [
                {
                    key: prior[key]
                    for key in ("profile", "prepared_at", "environment", "target_epochs")
                }
            ]
        session = {
            "profile": profile,
            "prepared_at": timestamp(),
            "environment": environment(),
            "target_epochs": target,
            "resumed_after_epoch": len(history),
            "resumed_checkpoint_sha256": resume_digest,
            "dataset_preparation_seconds": data_seconds,
            "model_initialization_seconds": model_seconds,
        }
        write_json(
            metadata_path,
            {
                **fixed,
                **session,
                "sessions": [*sessions, session],
                "device": str(device),
                "amp": amp,
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "training_samples": len(train),
                "validation_samples": len(validation),
            },
        )

        started = perf_counter()
        loss_fn = nn.CrossEntropyLoss()
        # The validation order and preprocessing are fixed across epochs and profiles.
        val_batches = loader(validation, options)
        status_path = run_dir / "training_status.json"
        reason = "epoch_target"
        stopped = (
            len(history) >= options.minimum_epochs and stale >= options.early_stopping_patience
        )
        bounds = range(len(history) + 1, target + 1)
        if stopped:
            reason = "early_stopping"
        try:
            for epoch in bounds if not stopped else ():
                writes = timing["checkpoint_writes"]
                recent = [row["seconds"] for row in history[-3:]]
                projected = (
                    (median(recent) + median([r["seconds"] for r in writes[-3:]] or [0]))
                    * (target - epoch + 1)
                    if len(recent) >= 3
                    else 0
                )
                if (
                    budget_seconds is not None
                    and perf_counter() - session_start + projected >= budget_seconds
                ):
                    reason = "wall_budget"
                    LOG.warning(
                        "Stopping at epoch boundary with %d completed epochs (%s)",
                        len(history),
                        reason,
                    )
                    break
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                began = perf_counter()
                checks = {
                    "head": model.fc.weight,
                    "early_conv": model.conv1.weight,
                    "intermediate_block": model.layer2[0].conv1.weight,
                }
                before = {name: value.detach().clone() for name, value in checks.items()}
                order = epoch_order(len(train), options.seed, epoch)
                augmentation = TrainingAugmentation(
                    config.augmentation, provider, options.seed, epoch
                )
                lr = optimizer.param_groups[0]["lr"]

                def progress(index: int, count: int, current: int = epoch) -> None:
                    if index == 1 or index % options.progress_batches == 0 or index == count:
                        LOG.info(
                            "Epoch %d/%d | training batch %d/%d", current, target, index, count
                        )

                try:
                    training = epoch_pass(
                        model,
                        loader(train, options, order=order, seed_offset=epoch),
                        preprocess,
                        device,
                        loss_fn,
                        optimizer=optimizer,
                        scaler=scaler,
                        progress=progress,
                        augmentation=augmentation,
                    )
                except (RuntimeError, ValueError, OSError):
                    if augmentation.errors:
                        write_json(
                            run_dir / "augmentation_failure.json",
                            {"epoch": epoch, **augmentation.report()},
                        )
                    raise
                synchronize(device)
                training_seconds = perf_counter() - began
                verify_pass(training, run_dir, epoch, "train", len(train))
                if (
                    not torch.stack(
                        [parameter.detach().isfinite().all() for parameter in model.parameters()]
                    )
                    .all()
                    .item()
                ):
                    write_json(
                        run_dir / "numerical_failure.json",
                        {"epoch": epoch, "nonfinite_model_parameters": True},
                    )
                    raise ValueError(f"Non-finite model parameters at epoch {epoch}")
                changes = dict(
                    zip(
                        checks,
                        torch.stack(
                            [
                                (value.detach() - before[name]).abs().max()
                                for name, value in checks.items()
                            ]
                        )
                        .cpu()
                        .tolist(),
                        strict=True,
                    )
                )
                diagnostic = numerical_warnings(
                    training["batches"], training["successful_optimizer_updates"], changes
                )
                previous = history[-1] if history else {}
                if diagnostic["excessive_skipping"]:
                    LOG.warning(
                        "Epoch %d: %.2f%% optimizer updates skipped",
                        epoch,
                        diagnostic["skipped_update_fraction"] * 100,
                    )
                if diagnostic["unchanged_parameter_regions"]:
                    LOG.warning(
                        "Epoch %d: no parameter change in %s",
                        epoch,
                        diagnostic["unchanged_parameter_regions"],
                    )
                if (
                    not diagnostic["successful_optimizer_updates"]
                    or diagnostic["excessive_skipping"]
                    and previous.get("excessive_skipping")
                    or diagnostic["unchanged_parameter_regions"]
                    and previous.get("unchanged_parameter_regions")
                    or profile == "smoke"
                    and diagnostic["unchanged_parameter_regions"]
                ):
                    write_json(
                        run_dir / "numerical_failure.json",
                        {"epoch": epoch, **diagnostic, "layer_updates": changes},
                    )
                    raise ValueError(f"Optimizer stability safeguard stopped epoch {epoch}")
                validation_started = perf_counter()
                valid = epoch_pass(
                    model,
                    val_batches,
                    preprocess,
                    device,
                    loss_fn,
                    scaler=scaler,
                )
                synchronize(device)
                validation_seconds = perf_counter() - validation_started
                verify_pass(valid, run_dir, epoch, "validation", len(validation))
                scores, confusion = classification(
                    valid["labels"], valid["probabilities"], adapter.metadata.positive_class
                )
                val_loss = valid["loss"]
                scheduler.step(val_loss)
                improved = val_loss < best_loss
                if improved:
                    best_loss, best_epoch = val_loss, epoch
                if val_loss < early_best - options.improvement_tolerance:
                    early_best, stale = val_loss, 0
                else:
                    stale += 1
                stopped = (
                    epoch >= options.minimum_epochs and stale >= options.early_stopping_patience
                )
                p = adapter.metadata.positive_class
                n = 1 - p
                tn, fp, fn, tp = (int(confusion[a, b]) for a, b in ((n, n), (n, p), (p, n), (p, p)))
                seconds = perf_counter() - began
                total = prior_seconds + perf_counter() - started
                eta = (target - epoch) * (sum(row["seconds"] for row in history) + seconds) / epoch
                gpu = telemetry() if device.type == "cuda" else {}
                row = {
                    "epoch": epoch,
                    "profile": profile,
                    "train_loss": training["loss"],
                    "val_loss": val_loss,
                    "train_accuracy": float(
                        (training["probabilities"].argmax(1) == training["labels"]).mean()
                    ),
                    "val_accuracy": scores["accuracy"],
                    "val_balanced_accuracy": scores["balanced_accuracy"],
                    "val_auroc": scores["auroc"],
                    **{
                        f"val_{name}": scores[name]
                        for name in ("sensitivity", "specificity", "precision", "f1")
                    },
                    "val_predicted_normal": tn + fn,
                    "val_predicted_pneumonia": fp + tp,
                    "val_tn": tn,
                    "val_fp": fp,
                    "val_fn": fn,
                    "val_tp": tp,
                    "learning_rate": lr,
                    "next_learning_rate": optimizer.param_groups[0]["lr"],
                    "seconds": seconds,
                    "total_seconds": total,
                    "eta_seconds": 0 if stopped else eta,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_loss,
                    "stale_epochs": stale,
                    "early_stopping": stopped,
                    "head_max_abs_update": changes.get("head"),
                    "early_conv_max_abs_update": changes.get("early_conv"),
                    "intermediate_block_max_abs_update": changes.get("intermediate_block"),
                    "train_samples": len(training["labels"]),
                    "train_batches": training["batches"],
                    "scheduled_train_batches": training["scheduled_batches"],
                    "validation_batches": valid["batches"],
                    "validation_samples": len(valid["labels"]),
                    **diagnostic,
                    **{
                        k: training[k]
                        for k in (
                            "amp_scale_start",
                            "amp_scale_end",
                            "nonfinite_loss_batches",
                            "nonfinite_output_batches",
                            "nonfinite_probability_rows",
                        )
                    },
                    "train_seconds": training_seconds,
                    "train_batch_seconds": training[
                        "batch_seconds_excluding_loader_and_augmentation"
                    ],
                    "validation_seconds": validation_seconds,
                    "sample_order_sha256": sha256(
                        json.dumps([training_indices[i] for i in order]).encode()
                    ).hexdigest(),
                    "gpu_allocated_mib": torch.cuda.memory_allocated(device) / 1024**2
                    if amp or device.type == "cuda"
                    else None,
                    "gpu_peak_mib": torch.cuda.max_memory_allocated(device) / 1024**2
                    if device.type == "cuda"
                    else None,
                    "gpu_reserved_peak_mib": torch.cuda.max_memory_reserved(device) / 1024**2
                    if device.type == "cuda"
                    else None,
                    "gpu_total_used_mib": gpu.get("vram_used_mib"),
                    "gpu_util_pct": gpu.get("gpu_util_pct"),
                    "gpu_temp_c": gpu.get("gpu_temp_c"),
                }
                history.append(row)
                augmentation_history.append({"epoch": epoch, **augmentation.report()})
                state = {
                    "epoch": epoch,
                    "profile": profile,
                    "model_state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": rng_state(device),
                    "best_epoch": best_epoch,
                    "best_loss": best_loss,
                    "early_best": early_best,
                    "stale": stale,
                    "total_seconds": total,
                    "history": history,
                    "augmentation_history": augmentation_history,
                }
                saving = perf_counter()
                with finish_atomic_write():
                    manager.commit(state, fixed, improved=improved)
                    if register_checkpoint is not None:
                        register_checkpoint(run_dir, state)
                    timing["checkpoint_writes"].append(
                        {
                            "epoch": epoch,
                            "seconds": perf_counter() - saving,
                            "complete_epoch_seconds": perf_counter() - began,
                        }
                    )
                    write_json(timing_path, timing)
                LOG.info(
                    "Epoch %d complete | train loss %.4f | validation loss %.4f | "
                    "balanced accuracy %.4f | updates %d/%d | %.1fs | best epoch %d | ETA %.1f min",
                    epoch,
                    training["loss"],
                    val_loss,
                    scores["balanced_accuracy"],
                    diagnostic["successful_optimizer_updates"],
                    training["batches"],
                    seconds,
                    best_epoch,
                    row["eta_seconds"] / 60,
                )
                if stopped:
                    reason = "early_stopping"
                    break
        except (KeyboardInterrupt, RuntimeError, ValueError, OSError) as exc:
            persisted = load_checkpoint(manager.latest)["epoch"] if manager.latest.is_file() else 0
            reason = "interrupted" if isinstance(exc, KeyboardInterrupt) else "engineering_stop"
            write_json(
                status_path,
                {
                    "status": reason,
                    "reason": str(exc),
                    "completed_epochs": persisted,
                    "profile": profile,
                    "time": timestamp(),
                },
            )
            LOG.warning("%s. The most recent saved epoch is %d", reason, persisted)
            raise
        timing["sessions"].append(
            {
                **{
                    key: session[key]
                    for key in (
                        "resumed_after_epoch",
                        "dataset_preparation_seconds",
                        "model_initialization_seconds",
                    )
                },
                "wall_seconds": perf_counter() - session_start,
            }
        )
        write_json(timing_path, timing)
        write_json(
            status_path,
            {
                "status": reason,
                "profile": profile,
                "time": timestamp(),
                "completed_epochs": len(history),
                "best_epoch": best_epoch,
                "best_val_loss": best_loss,
                "total_seconds": state["total_seconds"] if state else 0,
            },
        )
        if state is not None:
            write_json(
                run_dir / "checkpoint_metadata.json",
                {
                    "protocol": config.protocol,
                    "strategy": config.strategy,
                    "seed": options.seed,
                    "initial_model_sha256": initial_hash,
                    "learned_model_sha256": state_digest(model),
                    "latest_sha256": file_hashes(manager.latest)["sha256"],
                    "best": manager.freeze(state),
                    "profile": profile,
                    "normalization": normalization,
                    "correction_manifest_sha256": manifest_sha,
                    "augmentation_provider": fixed["augmentation_provider"],
                    "completed_epochs": len(history),
                    "resumed_after_epochs": [
                        entry["resumed_after_epoch"] for entry in [*sessions, session]
                    ],
                },
            )
        if profile == "full":
            write_json(
                run_dir / "freeze.json",
                {
                    **manager.freeze(state),
                    **fixed,
                    "frozen_at": timestamp(),
                    "stopping_reason": reason,
                },
            )
