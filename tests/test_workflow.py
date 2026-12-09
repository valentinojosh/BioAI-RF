import csv
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from bioai_rf import evaluation, research_results, training
from bioai_rf.artifacts import file_hashes
from bioai_rf.checkpoints import check_compatibility, load_checkpoint
from bioai_rf.cli import main
from bioai_rf.config import (
    CORRUPTIONS,
    CalibrationConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    Profiles,
    TrainingConfig,
)
from bioai_rf.datasets.base import DatasetAdapter, DatasetMetadata, Samples
from bioai_rf.models import build_model, state_digest
from bioai_rf.reporting import generate_report


class SyntheticDataset(DatasetAdapter):
    metadata = DatasetMetadata(
        "synthetic-test",
        "binary-class",
        ("negative", "positive"),
        1,
        1,
        16,
        {"train": 5, "val": 5, "test": 5},
        CORRUPTIONS,
        (1, 2, 3, 4, 5),
    )

    def __init__(self):
        self.requested = []

    def acquire(self):
        return []

    def validate(self, *, include_corruptions):
        result = {
            "files": [{"sha256": "fixture"}],
            "normalization": {"mean": 0.45, "std": 0.2},
            "correction_manifest_sha256": DatasetConfig().manifest_sha256,
            "splits": {name: {"n": 5, "class_counts": [3, 2]} for name in ("train", "val")},
        }
        if include_corruptions:
            result["pairing"] = {"verified": False}
        return result

    def split(self, name):
        self.requested.append(name)
        images = np.repeat(np.array([0, 1, 20, 200, 229], dtype=np.uint8), 256)
        return Samples(images.reshape(-1, 16, 16, 1), np.array([0, 0, 0, 1, 1]))

    def corrupted(self, name, severity):
        return self.split("test")


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1)
        self.layer2 = nn.Sequential(nn.Module())
        self.layer2[0].conv1 = nn.Conv2d(3, 3, kernel_size=1)
        self.fc = nn.Linear(3, 2)

    def forward(self, inputs):
        return self.fc(self.layer2[0].conv1(self.conv1(inputs)).mean(dim=(2, 3)))


@pytest.mark.integration
@pytest.mark.parametrize("stop_reason", ["epoch_target", "early_stopping"])
def test_resume_frozen_evaluation_and_report(tmp_path, monkeypatch, stop_reason):
    torch.set_num_threads(1)

    def seeded_model(config, *, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return SmallModel()

    monkeypatch.setattr(training, "build_model", seeded_model)
    monkeypatch.setattr(evaluation, "build_model", seeded_model)
    early = stop_reason == "early_stopping"
    config = ExperimentConfig(
        DatasetConfig(),
        ModelConfig(),
        TrainingConfig(
            device="cpu",
            batch_size=2,
            minimum_epochs=2,
            early_stopping_patience=1 if early else 15,
            improvement_tolerance=20.0 if early else 1e-4,
        ),
        Profiles(preliminary_epochs=1, full_epochs=3 if early else 2),
        CalibrationConfig(bootstrap_replicates=12),
        str(tmp_path),
    )
    adapter = SyntheticDataset()
    trainer = training.Trainer(config, adapter)
    run = trainer.train("preliminary")
    latest = run / "checkpoints" / "latest.pt"
    best = run / "checkpoints" / "best.pt"
    first_state = load_checkpoint(latest)
    assert first_state["epoch"] == 1
    assert first_state["initial_model_sha256"]
    row = first_state["history"][0]
    assert row["successful_optimizer_updates"] == row["scheduled_train_batches"] == 3
    assert row["amp_skipped_batches"] == 0
    assert row["val_tp"] + row["val_tn"] + row["val_fp"] + row["val_fn"] == 5
    assert row["val_predicted_normal"] + row["val_predicted_pneumonia"] == 5
    assert all(
        row[f"{part}_max_abs_update"] > 0 for part in ("head", "early_conv", "intermediate_block")
    )
    assert (run / "checkpoint_metadata.json").exists()
    report_text = generate_report(run).read_text(encoding="utf-8")
    assert "Preliminary training report" in report_text
    assert "clean validation" in report_text
    assert "frozen model" not in report_text and "condition-level" not in report_text
    assert adapter.requested == ["train", "val"]
    with pytest.raises(ValueError, match="completed full"):
        evaluation.Evaluator(config, adapter).evaluate(best)
    incompatible = replace(config, training=replace(config.training, learning_rate=0.01))
    with pytest.raises(ValueError, match="training_signature"):
        training.Trainer(incompatible, adapter).train("full", latest)
    with pytest.raises(ValueError, match="training_signature"):
        training.Trainer(replace(config, strategy="corruption_augmented"), adapter).train(
            "full", latest
        )
    assert load_checkpoint(latest)["epoch"] == 1
    source_latest_sha = file_hashes(latest)["sha256"]
    research = trainer.train("full", latest)
    assert research == tmp_path / "research" / run.name
    assert file_hashes(latest)["sha256"] == source_latest_sha
    latest = research / "checkpoints" / "latest.pt"
    best = research / "checkpoints" / "best.pt"
    continued = load_checkpoint(latest)
    assert continued["epoch"] == 2
    assert continued["history"][0] == first_state["history"][0]
    assert continued["optimizer"]["state"][0]["step"].item() == 6
    verify_synthetic_result(config, run, research, adapter, monkeypatch, stop_reason)
    if early:
        return
    with pytest.raises(ValueError, match="frozen"):
        trainer.train("full", latest)
    evaluator = evaluation.Evaluator(config, adapter)
    destination = evaluator.evaluate(best)
    with (destination / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 80  # 16 conditions, each with a non-divisible batch of five.
    assert len({(r["corruption"], r["severity"], r["sample_id"]) for r in rows}) == 80
    assert len({r["checkpoint_sha256"] for r in rows}) == 1
    with pytest.raises(ValueError, match="already exists"):
        evaluator.evaluate(best)
    report = generate_report(research)
    assert "80 predictions" in report.read_text(encoding="utf-8")
    assert len(list((research / "figures").glob("*.png"))) == 9
    assert len(list((research / "figures").glob("*.svg"))) == 9


def verify_synthetic_result(config, preliminary, run, adapter, monkeypatch, stop_reason):
    dataset = {
        "source_sha256": "fixture",
        "corrected": adapter.validate(include_corruptions=False)["splits"],
        "indices": {"train": adapter.original_indices("train")},
    }
    monkeypatch.setattr(research_results, "build_model", training.build_model)
    monkeypatch.setattr(
        research_results,
        "EXPECTED_WORK",
        {
            "train_samples": 5,
            "validation_samples": 5,
            "scheduled_train_batches": 3,
            "train_batches": 3,
            "validation_batches": 3,
        },
    )
    monkeypatch.setattr(
        research_results,
        "_approved_identity",
        lambda *args: (
            {
                "protocol": config.protocol,
                "strategy": "clean",
                "seed": 42,
                "normalization": {"mean": 0.45, "std": 0.2},
                "correction_manifest_sha256": config.dataset.manifest_sha256,
                "augmentation_provider": {"mode": "identity"},
            },
            dataset,
        ),
    )
    result = research_results.verify_run(config, run, "clean", 42, preliminary)
    assert result["completion_reason"] == stop_reason
    assert result["optimizer_updates"] == 6
    assert result["continuation"]["optimizer_steps_per_parameter"] == 3
    if stop_reason == "epoch_target":
        with pytest.raises(ValueError, match="without approved early stopping"):
            research_results._verify_history(
                replace(config, profiles=replace(config.profiles, full_epochs=3)),
                load_checkpoint(run / "checkpoints" / "latest.pt"),
                dataset,
                False,
                1,
            )
    candidate = run / "checkpoints" / f"best-epoch-{result['best_epoch']:03d}.pt"
    original = candidate.read_bytes()
    candidate.write_bytes(b"invalid selection")
    try:
        with pytest.raises(ValueError, match="differs from its selection"):
            research_results.verify_run(config, run, "clean", 42, preliminary)
    finally:
        candidate.write_bytes(original)


def test_model_shape_and_checkpoint_contract():
    model = build_model(ModelConfig())
    assert model.fc.out_features == 2 and all(p.requires_grad for p in model.parameters())
    assert state_digest(model) == state_digest(build_model(ModelConfig(), seed=42))
    assert state_digest(model) != state_digest(build_model(ModelConfig(), seed=123))
    model.eval()
    with torch.inference_mode():
        assert model(torch.zeros((2, 3, 224, 224))).shape == (2, 2)
    with pytest.raises(ValueError, match="class_names"):
        check_compatibility({"class_names": ["a", "b"]}, {"class_names": ["b", "a"]})


def test_cli_reports_configuration_error(tmp_path, caplog):
    config = tmp_path / "config.yaml"
    config.write_text("dataset: {resolution: 28}")
    assert main(["data", "validate", "--config", str(config)]) == 1
    assert "Phase I" in caplog.text
    with pytest.raises(SystemExit) as error:
        main(["train", "--profile", "unknown"])
    assert error.value.code == 2


@pytest.mark.integration
def test_smoke_boundaries_and_parameter_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "build_model", lambda *args, **kwargs: SmallModel())
    config = ExperimentConfig(
        DatasetConfig(),
        ModelConfig(),
        TrainingConfig(device="cpu", batch_size=2),
        Profiles(smoke_train=4, smoke_validation=4),
        CalibrationConfig(),
        str(tmp_path),
    )
    adapter = SyntheticDataset()
    trainer = training.Trainer(config, adapter)
    run = trainer.train("smoke", smoke_epochs=1)
    checkpoint = run / "checkpoints" / "latest.pt"
    recent = load_checkpoint(checkpoint)
    assert recent["augmentation_history"][0]["counts"] == {
        "original": 4,
        "gaussian_noise": 0,
        "gaussian_blur": 0,
    }
    for key in ("head", "early_conv", "intermediate_block"):
        assert recent["history"][0][f"{key}_max_abs_update"] > 0
    with pytest.raises(ValueError, match="smoke and legacy"):
        trainer.train("preliminary", checkpoint)
    with pytest.raises(ValueError, match="training_signature"):
        training.Trainer(replace(config, strategy="corruption_augmented"), adapter).train(
            "smoke", checkpoint
        )
    with pytest.raises(ValueError, match="completed full"):
        evaluation.Evaluator(config, adapter).evaluate(run / "checkpoints" / "best.pt")
    assert trainer.train("smoke", checkpoint) == run
    report = generate_report(run)
    assert "Implementation smoke-test diagnostics" in report.read_text(encoding="utf-8")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "metadata.json").write_text('{"profile":"full"}')
    with pytest.raises(ValueError, match="robustness_v2"):
        generate_report(legacy)
    torch.save({"format_version": 1}, legacy / "latest.pt")
    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        load_checkpoint(legacy / "latest.pt")
    assert "test" not in adapter.requested


def test_explicit_stage_boundaries(caplog):
    assert main(["train", "--profile", "preliminary"]) == 1
    assert main(["train", "--profile", "full", "--authorize", "preliminary"]) == 1
    assert "explicit authorization" in caplog.text
    for args in (["evaluate", "--checkpoint", "best.pt"], ["run"]):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
