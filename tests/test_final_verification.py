import numpy as np
import pytest
import torch
from torch import nn

from bioai_rf import epoch_zero
from bioai_rf.artifacts import write_csv, write_json
from bioai_rf.config import (
    SEEDS,
    STRATEGIES,
    CalibrationConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    Profiles,
    TrainingConfig,
)
from bioai_rf.datasets.base import Samples
from bioai_rf.evaluation import Evaluator, prediction_rows
from bioai_rf.final_verification import (
    CONDITIONS,
    check_metrics,
    independent_metrics,
    validate_condition,
    verify_evaluation,
)
from bioai_rf.metrics import summarize
from bioai_rf.models import state_digest
from bioai_rf.phase_i_analysis import CATEGORIES, make_tables, summary_markdown


def test_independent_metrics_high_confidence_denominators_and_ties():
    labels = np.array([0, 1, 1, 0, 1])
    probabilities = np.array(
        [[0.98, 0.02], [0.97, 0.03], [0.2, 0.8], [0.5, 0.5], [0.55, 0.45]], dtype=np.float32
    )
    original, detail = summarize(labels, probabilities, 1, 15, 0.9)
    checked, bins = independent_metrics(labels, probabilities)
    check_metrics(original, checked, {}, "metric fixture")
    for recorded, independent in zip(detail["calibration_bins"], bins, strict=True):
        check_metrics(recorded, independent, {}, "bin fixture")
    assert checked["high_confidence_n"] == 2
    assert checked["high_confidence_error_frequency"] == 0.2
    assert checked["high_confidence_error_rate"] == 0.5
    assert checked["high_confidence_coverage"] == 0.4


def test_undefined_metric_and_independent_mismatch_rejection():
    labels = np.array([0, 1])
    p = np.array([[0.6, 0.4], [0.8, 0.2]])
    checked, _ = independent_metrics(labels, p)
    assert checked["precision"] is None and checked["high_confidence_error_rate"] is None
    with pytest.raises(ValueError, match="Undefined-value mismatch"):
        check_metrics({**checked, "precision": 0}, checked, {}, "undefined fixture")
    with pytest.raises(ValueError, match="Metric mismatch"):
        check_metrics({**checked, "auroc": 1}, checked, {}, "AUROC fixture")


def test_prediction_row_order_identity_and_probability_validation():
    labels = np.array([0, 1])
    p = np.array([[0.6, 0.4], [0.2, 0.8]])
    records = prediction_rows(
        labels,
        p,
        ["test-0000", "test-0001"],
        {"condition": "clean", "corruption": "clean", "severity": 0},
        1,
    )
    validate_condition(records, {}, "clean", 0, size=2, class_counts=(1, 1))
    with pytest.raises(ValueError, match="prediction identity"):
        validate_condition(records[:1], {}, "clean", 0, size=2, class_counts=(1, 1))
    with pytest.raises(ValueError, match="prediction identity"):
        validate_condition(records[::-1], {}, "clean", 0, size=2, class_counts=(1, 1))
    records[1]["probability_class_0"] = 0.3
    with pytest.raises(ValueError, match="probabilities"):
        validate_condition(records, {}, "clean", 0, size=2, class_counts=(1, 1))


def config_for(tmp_path):
    return ExperimentConfig(
        DatasetConfig(),
        ModelConfig(),
        TrainingConfig(device="cpu", batch_size=2),
        Profiles(),
        CalibrationConfig(),
        str(tmp_path),
    )


def test_epoch_zero_uses_only_validation_and_preserves_state(tmp_path, monkeypatch):
    def build(config, *, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))

    class Validation:
        def validate(self, *, include_corruptions):
            assert not include_corruptions
            return {"normalization": {"mean": 0.5, "std": 0.2}, "splits": {"val": {"n": 4}}}

        def split(self, name):
            assert name == "val"
            return Samples(
                np.arange(16, dtype=np.uint8).reshape(4, 2, 2, 1), np.array([0, 0, 1, 1])
            )

    monkeypatch.setattr(epoch_zero, "build_model", build)
    config = config_for(tmp_path)
    trained = []
    for seed in SEEDS:
        for strategy in STRATEGIES:
            run = f"{strategy}-{seed}"
            write_csv(
                tmp_path / run / "training_history.csv",
                [
                    {
                        "epoch": 1,
                        **{
                            f"val_{key}": 0.5
                            for key in (
                                "balanced_accuracy",
                                "accuracy",
                                "auroc",
                                "loss",
                                "sensitivity",
                                "specificity",
                            )
                        },
                    }
                ],
            )
            trained.append(
                dict(
                    seed=seed,
                    strategy=strategy,
                    initial_model_sha256=state_digest(build(config.model, seed=seed)),
                    run_dir=run,
                )
            )
    result = epoch_zero.diagnose(config, Validation(), trained, tmp_path)
    assert len(result["models"]) == 3 and all(
        row["initial_model_sha256"] == row["after_sha256"] for row in result["models"]
    )


def test_rejects_unapproved_frozen_binary_and_paired_metadata(tmp_path):
    model = {
        "run_id": "run",
        "strategy": "clean",
        "seed": 42,
        "best_sha256": "digest",
        "best_model_sha256": "model",
        "initial_model_sha256": "init",
        "correction_manifest_sha256": "manifest",
        "run_dir": "run",
    }
    proof = {"verified": True, "experiment_id": "fixture", "models": [model], "dataset": {}}
    write_json(tmp_path / "final_evaluation/preflight.json", proof)
    evaluator = Evaluator(config_for(tmp_path), None)
    evaluator._approved_run(tmp_path / "run", "fixture", "digest")
    with pytest.raises(ValueError, match="outside the verified"):
        evaluator._approved_run(tmp_path / "run", "fixture", "changed")
    stage = tmp_path / "run/evaluation"
    write_json(
        stage / "summary.json",
        {
            "experiment_id": "fixture",
            "protocol": "robustness_v2",
            "dataset": "pneumoniamnist",
            "checkpoint_sha256": "digest",
            **model,
            "conditions": 16,
            "prediction_count": 9984,
            "underlying_images": 624,
            "pairing": {"verified": True},
        },
    )
    write_json(stage / "dataset_validation.json", {})
    write_json(stage / "timing.json", {})
    with pytest.raises(ValueError, match="Invalid evaluation provenance"):
        verify_evaluation(tmp_path, proof, model)


def test_matched_category_means_degradation_and_summary(tmp_path):
    checks = []
    for strategy in STRATEGIES:
        for seed in SEEDS:
            for corruption, severity in CONDITIONS:
                value = 0.5 + severity / 100 + (0.02 if strategy == "clean" else 0)
                scores = {
                    "balanced_accuracy": value,
                    "auroc": value,
                    "n": 624,
                    "predicted_normal": 312,
                    "predicted_pneumonia": 312,
                }
                checks.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "corruption": corruption,
                        "severity": severity,
                        "recorded": scores,
                        "recalculated": scores,
                    }
                )
    verification = dict.fromkeys(
        (
            "verified",
            "predictions",
            "model_conditions",
            "checkpoint_hashes_unchanged",
            "maximum_absolute_discrepancies",
            "undefined_values_match",
            "tolerances",
        ),
        True,
    )
    _, _, differences = make_tables(tmp_path, {**verification, "condition_checks": checks})
    category = [
        r
        for r in differences
        if r["category"] == "encountered" and r["metric"] == "balanced_accuracy"
    ]
    assert len(CATEGORIES["encountered"]) == 10 and all(
        row["augmented_minus_clean"] == pytest.approx(-0.02) for row in category
    )
    assert "0.05" in (tmp_path / "clean_to_corrupted_changes.csv").read_text()
    from bioai_rf.final_verification import rows

    formatted = [
        {**r, "mean": float(r["mean"]), "sd": float(r["sd"])}
        for r in rows(tmp_path / "category_summary.csv")
    ]
    assert "| Encountered families | 55.00%" in summary_markdown(formatted)
