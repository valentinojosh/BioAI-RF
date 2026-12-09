import numpy as np
import pytest

from bioai_rf.evaluation import prediction_rows
from bioai_rf.metrics import bootstrap, deltas, paired_summary, summarize


def test_perfect_and_overconfident_predictions():
    labels = np.array([0, 1])
    perfect, detail = summarize(labels, np.eye(2), 1, 5, 0.9)
    assert perfect["brier"] == perfect["ece"] == perfect["confidence_accuracy_gap"] == 0
    assert perfect["accuracy"] == perfect["auroc"] == 1
    assert detail["confusion_matrix"] == [[1, 0], [0, 1]]
    assert detail["calibration_bins"][0]["confidence"] is None
    wrong, detail = summarize(labels, np.flip(np.eye(2), axis=1), 1, 5, 0.9)
    assert wrong["brier"] == wrong["ece"] == wrong["confidence_accuracy_gap"] == 1
    assert wrong["accuracy"] == wrong["auroc"] == 0
    assert wrong["high_confidence_error_frequency"] == wrong["high_confidence_error_rate"] == 1
    assert wrong["incorrect_confidence"] == 1 and wrong["correct_confidence"] is None
    assert deltas(perfect, wrong)["delta_accuracy_pp"] == -100


def test_imbalance_ece_and_undefined_metrics():
    labels = np.array([0, 1, 1, 1])
    probs = np.array([[0.9, 0.1], [0.91, 0.09], [0.4, 0.6], [0.5, 0.5]])
    scores, bins = summarize(labels, probs, 1, 5, 0.9)
    assert scores["accuracy"] == 0.5
    assert scores["balanced_accuracy"] == pytest.approx(2 / 3)
    assert scores["sensitivity"] == pytest.approx(1 / 3)
    assert scores["specificity"] == 1
    assert scores["precision"] == 1
    assert scores["f1"] == 0.5
    assert scores["ece"] == pytest.approx(0.4275)
    assert scores["confidence_accuracy_gap"] == pytest.approx(0.2275)
    assert scores["high_confidence_error_frequency"] == 0.25
    assert scores["high_confidence_error_rate"] == 0.5
    assert scores["high_confidence_coverage"] == 0.5
    assert bins["class_counts"] == [1, 3]
    missing, _ = summarize(np.array([0, 0]), np.array([[0.6, 0.4], [0.7, 0.3]]), 1, 5, 0.9)
    for key in (
        "balanced_accuracy",
        "auroc",
        "sensitivity",
        "precision",
        "f1",
        "high_confidence_error_rate",
    ):
        assert missing[key] is None


def test_paired_bootstrap_and_prediction_validation():
    labels = np.array([0, 1, 0, 1])
    probs = np.array([[0.8, 0.2], [0.2, 0.8], [0.2, 0.8], [0.3, 0.7]])
    intervals = bootstrap(labels, probs, 50, 42, clean=probs)
    assert intervals == bootstrap(labels, probs, 50, 42, clean=probs)
    assert intervals["delta_accuracy_pp"]["ci95"] == [0, 0]
    assert paired_summary(probs, probs, labels)["prediction_agreement_with_clean"] == 1
    row = prediction_rows(labels, probs, list("ABCD"), {}, 1)[0]
    assert row["positive_probability"] == 0.2 and row["confidence"] == 0.8
    with pytest.raises(ValueError, match="unique"):
        prediction_rows(labels, probs, list("AABC"), {}, 1)
    with pytest.raises(ValueError, match="probabilities"):
        prediction_rows(labels, probs * 0.9, list("ABCD"), {}, 1)
