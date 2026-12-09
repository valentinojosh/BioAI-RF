from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from bioai_rf import evaluation, experiment_results, experiments, training
from bioai_rf.artifacts import file_hashes, write_json
from bioai_rf.config import (
    CalibrationConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    Profiles,
    TrainingConfig,
)
from bioai_rf.datasets.base import DatasetAdapter, DatasetMetadata, Samples
from bioai_rf.experiment_inputs import ExperimentPlan, prepare
from bioai_rf.experiments import Experiment
from bioai_rf.research_control import read_json


class FixtureAdapter(DatasetAdapter):
    metadata = DatasetMetadata(
        "fixture",
        "binary-class",
        ("normal", "pneumonia"),
        1,
        1,
        8,
        {"train": 8, "val": 8, "test": 8},
        {"synthetic_shift": "Synthetic shift"},
        (1,),
    )

    def acquire(self):
        raise AssertionError("Synthetic tests never acquire data")

    def validate(self, *, include_corruptions):
        return {
            "files": [{"sha256": "fixture-source"}],
            "normalization": {"mean": 0.45, "std": 0.2},
            "correction_manifest_sha256": DatasetConfig().manifest_sha256,
            "splits": {x: {"n": 8, "class_counts": [4, 4]} for x in self.metadata.splits},
            "pairing": {"verified": False},
        }

    def split(self, name):
        assert name in self.metadata.splits
        levels = np.array([5, 26, 48, 76, 160, 185, 200, 244], dtype=np.uint8)
        return Samples(
            np.tile(levels[:, None, None, None], (1, 8, 8, 1)), np.array([0] * 4 + [1] * 4)
        )

    def corrupted(self, name, severity):
        assert (name, severity) == ("synthetic_shift", 1)
        samples = self.split("test")
        return Samples(samples.images // 2 + 32, samples.labels)


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1)
        self.layer2 = nn.Sequential(nn.Module())
        self.layer2[0].conv1 = nn.Conv2d(3, 3, kernel_size=1)
        self.fc = nn.Linear(3, 2)

    def forward(self, inputs):
        return self.fc(self.layer2[0].conv1(self.conv1(inputs)).mean(dim=(2, 3)))


class FixtureProvider:
    def __init__(self, _):
        pass

    def provenance(self):
        return {"provider": "synthetic fixture"}

    def bind(self, _):
        return {}

    def apply(self, methods, image, category, severity):
        return image.copy()


@pytest.fixture
def study(tmp_path, monkeypatch):
    torch.set_num_threads(1)

    def fixture_model(model, *, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return SmallModel()

    for module in (training, evaluation, experiments):
        monkeypatch.setattr(module, "build_model", fixture_model)
    monkeypatch.setattr(training, "OfficialGaussian", FixtureProvider)
    config = ExperimentConfig(
        DatasetConfig(name="fixture", corruptions=("synthetic_shift",), severities=(1,)),
        ModelConfig(),
        TrainingConfig(device="cpu", batch_size=4, minimum_epochs=2),
        Profiles(full_epochs=2, smoke_train=8, smoke_validation=8),
        CalibrationConfig(bootstrap_replicates=5),
        "unused",
    )
    workspace = tmp_path / "isolated workspace"
    workspace.mkdir()
    source = workspace / "configuration.yaml"
    source.write_text("# isolated test settings\n", encoding="utf-8")
    preparation = {
        "archives": [{"sha256": "fixture-source"}],
        "normalization": {"mean": 0.45, "std": 0.2},
        "provider": {"provider": "synthetic fixture"},
    }

    def select(name):
        return Experiment(
            workspace,
            name,
            config_loader=lambda _path, device=None: replace(
                config, training=replace(config.training, device=device or "cpu")
            ),
            adapter_factory=lambda _: FixtureAdapter(),
            input_verifier=lambda _: preparation,
        )

    return workspace, source, select


def test_synthetic_persistent_lifecycle_and_retryable_reporting(study, monkeypatch):
    workspace, source, select = study
    service = select("synthetic-full")
    plan = ExperimentPlan("full", ("clean", "corruption_augmented"), (42,), "matched")
    service.create(plan, source)
    assert not (workspace / "outputs/robustness_v2").exists()
    with pytest.raises(ValueError, match="completed full experiment"):
        experiment_results.evaluate_experiment(service)
    trained = service.train()
    assert all(row["checkpoint"]["epoch"] == 2 for row in trained["runs"])
    assert len({row["completion"]["initial_model_sha256"] for row in trained["runs"]}) == 1
    before = file_hashes(service.state)["sha256"]
    service.train(resume=True)
    assert [len(row["attempts"]) for row in read_json(service.state)["runs"]] == [1, 1]
    assert before and (service.root / "research").is_dir()
    experiment_results.evaluate_experiment(service)
    verified = experiment_results.verify_experiment(service)
    assert verified["verified_prediction_rows"] == 32 and verified["evaluated_models_verified"] == 2
    experiment_results.evaluate_experiment(service)
    original = experiment_results.build_report

    def broken_report(*args):
        raise ValueError("fixture report rendering failure")

    monkeypatch.setattr(experiment_results, "build_report", broken_report)
    with pytest.raises(ValueError, match="rendering failure"):
        experiment_results.report_experiment(service)
    assert list((service.root / "reports").iterdir()) == []
    monkeypatch.setattr(experiment_results, "build_report", original)
    report = experiment_results.report_experiment(service)
    assert (report.parent / "matched_differences.csv").is_file()
    archive = experiment_results.export_experiment(service, workspace / "fixture.zip")
    with ZipFile(archive) as data:
        assert (
            data.testzip() is None
            and sum(name.endswith("predictions.csv") for name in data.namelist()) == 2
        )
        assert not any(name.endswith(".pt") for name in data.namelist())
    first = trained["runs"][0]
    prediction_file = service.run_path("full", first) / "evaluation/predictions.csv"
    body = prediction_file.read_text(encoding="utf-8")
    prediction_file.write_text("\n".join(body.splitlines()[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="row count"):
        experiment_results.verify_experiment(service)
    prediction_file.write_text(body.replace("synthetic-full", "wrong-experiment"), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction identity"):
        experiment_results.verify_experiment(service)


def test_bounded_pause_and_registered_checkpoint_recovery(study):
    _, source, select = study
    service = select("fixture-smoke")
    plan = ExperimentPlan("smoke", ("clean",), (42,), "none")
    service.create(plan, source)
    paused = service.train(pause_after_one=True)
    assert paused["training_status"] == "paused" and paused["runs"][0]["checkpoint"]["epoch"] == 1
    with pytest.raises(ValueError, match="Use experiment resume"):
        service.train()
    finished = service.train(resume=True)
    assert (
        finished["training_status"] == "complete"
        and finished["runs"][0]["attempts"][1]["resumed_after_epoch"] == 1
    )
    assert (service.root / "smoke").exists()
    path = service.run_path("smoke", finished["runs"][0]) / "checkpoints/latest.pt"
    path.write_bytes(b"substituted checkpoint")
    with pytest.raises(ValueError, match="checkpoint is missing or changed"):
        service.train(resume=True)


def test_failure_before_first_checkpoint_and_explicit_retry(study, monkeypatch):
    _, source, select = study
    service = select("fixture-retry")
    plan = ExperimentPlan("smoke", ("clean",), (42,), "none")
    record = service.create(plan, source)
    original = experiments.Trainer.train

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(experiments.Trainer, "train", interrupted)
    with pytest.raises(KeyboardInterrupt):
        service.train()
    with pytest.raises(ValueError, match="No checkpoint to resume"):
        service.train(resume=True)
    monkeypatch.setattr(experiments.Trainer, "train", original)
    run_id = record["runs"][0]["run_id"]
    assert service.train(resume=True, retry=run_id)["training_status"] == "complete"


def test_configuration_isolation_identity_and_locking(study):
    workspace, source, select = study
    plan = ExperimentPlan("smoke", ("clean",), (42,), "none")
    historical = workspace / "outputs/robustness_v2/research/historical/freeze.json"
    write_json(historical, {"immutable": True})
    before = file_hashes(historical)
    with pytest.raises(ValueError, match="outside the historical"):
        Experiment(historical.parent, "new")
    first, second = select("first"), select("second")
    first.create(plan, source)
    second.create(plan, source)
    assert first.root != second.root and file_hashes(historical) == before
    with pytest.raises(ValueError, match="outside the historical"):
        experiment_results.export_experiment(first, historical.parent / "unrelated.zip")
    with pytest.raises(ValueError, match="already exists"):
        first.create(plan, source)
    with first.lock(), pytest.raises(ValueError, match="lock already exists"):
        first.train()
    with pytest.raises(ValueError, match="Invalid research identity"):
        select("../robustness_v2")
    first.settings.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration changed"):
        first.train(resume=True)


def test_preparation_rejects_missing_cache_and_plan_rejects_unsupported_inputs(tmp_path):
    configuration = Path(__file__).resolve().parents[1] / "configs/pneumonia.yaml"
    with pytest.raises(ValueError, match="Missing .*npz"):
        prepare(configuration, tmp_path, cache=None, offline=True)
    assert not (tmp_path / "data/prepared.json").exists()
    with pytest.raises(ValueError, match="supported training strategies"):
        ExperimentPlan("full", ("unsupported",), (42,), "matched").validate()
