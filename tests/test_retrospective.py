"""Regression tests for the retrospective diagnostic boundary and arithmetic."""

import numpy as np
import pytest

from bioai_rf.config import AugmentationConfig
from bioai_rf.retrospective import (
    FAMILIES,
    SEEDS,
    STRATEGIES,
    class_metrics,
    degradation,
    exposure_codes,
    relative_reduction,
)
from bioai_rf.retrospective_images import image_statistics, sampled_indices


def test_signed_and_seed_matched_degradation():
    metrics = [
        {
            "strategy": strategy,
            "seed": seed,
            "corruption": "clean",
            "severity": 0,
            "balanced_accuracy": baseline,
        }
        for strategy, baseline in zip(STRATEGIES, (0.8, 0.7), strict=True)
        for seed in SEEDS
    ]
    for row in metrics.copy():
        for family in FAMILIES:
            for severity in range(1, 6):
                baseline = row["balanced_accuracy"]
                offset = (-0.04, 0.01, -0.03)[SEEDS.index(row["seed"])]
                if row["strategy"] == STRATEGIES[1]:
                    offset = -0.01
                metrics.append(
                    {
                        **row,
                        "corruption": family,
                        "severity": severity,
                        "balanced_accuracy": baseline + offset,
                    }
                )
    _, pairs, summary = degradation(metrics)
    group = next(
        r for r in summary if r["corruption"] == "gaussian_noise" and r["severity"] == "mean"
    )
    assert group["advantage_pp"] == pytest.approx(1)
    assert group["advantage_pp_sd"] == pytest.approx(np.std([3, -2, 2], ddof=1))
    assert group["relative_reduction_pct"] == pytest.approx(50)
    assert group["seeds_favoring_augmented"] == 2
    assert min(r["clean_degradation_pp"] for r in pairs) == pytest.approx(-1)


@pytest.mark.parametrize("reference", [-1.0, 0.0, 0.1])
def test_insufficient_reference_has_no_relative_reduction(reference):
    assert relative_reduction(reference, -0.03) is None


def test_confidence_counts_use_distinct_denominators():
    truth = np.array([0, 0, 0, 1, 1])
    scores = np.array([[0.01, 0.99], [0.3, 0.7], [0.8, 0.2], [0.05, 0.95], [0.4, 0.6]])
    result = class_metrics(truth, scores)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 2, 0, 2)
    assert result["balanced_accuracy"] == pytest.approx((1 + 1 / 3) / 2)
    assert result["high_error_per_all"] == pytest.approx(1 / 5)
    assert result["high_error_per_high"] == pytest.approx(1 / 2)
    assert result["high_error_per_error"] == pytest.approx(1 / 2)
    assert result["normal_high_error_per_class"] == pytest.approx(1 / 3)
    assert result["pneumonia_mean_incorrect_confidence"] is None


def test_exposure_matches_scalar_training_choices():
    from bioai_rf.augmentation import TrainingAugmentation

    class NoPixels:
        def bind(self, _):
            return {}

    augmentation = TrainingAugmentation(AugmentationConfig(), NoPixels(), 456, 13)
    choices = [augmentation.choose() for _ in range(36)]
    expected = [c.severity + (5 if c.category == "gaussian_blur" else 0) for c in choices]
    np.testing.assert_array_equal(exposure_codes("corruption_augmented", 456, 13, 36), expected)
    assert np.count_nonzero(exposure_codes("clean", 456, 13, 36)) == 0


def test_pixel_clipping_saturation_and_unchanged_conventions():
    original = np.full((8, 8), 127, dtype=np.uint8)
    original[0, 0] = 0
    transformed = original.copy()
    transformed[1, 1] = 0
    transformed[2, 2] = 255
    proposal = transformed / 255.0
    proposal[2, 2] = 1.03
    row = image_statistics(original, transformed, proposal)
    assert row["zero"] == 2 / 64
    assert row["new_zero"] == 1 / 64
    assert row["preclip_below_zero"] == 0
    assert row["preclip_above_one"] == 1 / 64
    assert row["mae"] == pytest.approx(1 / 64)
    unchanged = image_statistics(original, original)
    assert unchanged["psnr_db"] is None
    assert unchanged["ssim"] == 1


def test_sampling_balances_only_eligible_sources():
    labels = np.arange(20) % 2
    eligible = np.arange(3, 18)
    samples = sampled_indices(np.random.default_rng(1), labels, eligible, 5)
    for label, chosen in samples.items():
        assert len(set(chosen)) == 5
        assert set(chosen) <= set(eligible)
        assert (labels[chosen] == label).all()
