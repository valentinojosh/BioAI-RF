import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bioai_rf.augmentation import OfficialGaussian, TrainingAugmentation
from bioai_rf.config import AugmentationConfig, load_config
from bioai_rf.datasets.base import Samples
from bioai_rf.datasets.correction import exact_audit, normalization
from bioai_rf.runtime import epoch_order

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pneumonia.yaml"


def samples(values, labels):
    image = np.broadcast_to(
        np.asarray(values, dtype=np.uint8)[:, None, None, None], (len(values), 2, 2, 1)
    ).copy()
    return Samples(image, np.asarray(labels, dtype=np.int64))


def test_exact_groups_exclude_all_matching_validation_rows():
    partitions = {
        "train": samples([20, 20, 40, 60], [0, 0, 1, 1]),
        "val": samples([80, 20, 100, 20], [0, 0, 1, 0]),
        "test": samples([110, 110], [1, 1]),
    }
    original = partitions["val"].images.copy()
    manifest, report = exact_audit(partitions, "source")
    assert manifest["approved_by_policy"]
    assert report["duplicate_group_count"] == 2
    assert report["within_partition_group_counts"] == {"train": 1, "val": 1, "test": 1}
    assert report["cross_partition"]["train_val"] == {
        "groups": 1,
        "records": {"train": 2, "val": 2},
    }
    assert [row["index"] for row in manifest["excluded_validation"]] == [1, 3]
    assert manifest["indices"]["val"] == [0, 2]
    assert manifest["corrected"]["val"]["class_counts"] == [1, 1]
    assert manifest["remaining_train_val_exact_groups"] == 0
    assert np.array_equal(partitions["val"].images, original)
    assert json.dumps(manifest) == json.dumps(exact_audit(partitions, "source")[0])
    stats = normalization(partitions["train"])
    assert stats["mean"] == pytest.approx(np.mean([20, 20, 40, 60]) / 255)
    assert stats["std"] == pytest.approx(np.std([20, 20, 40, 60]) / 255)


def test_conflicts_and_test_contamination_block():
    partitions = {
        "train": samples([20, 40], [0, 1]),
        "val": samples([20, 70], [1, 0]),
        "test": samples([40], [1]),
    }
    manifest, report = exact_audit(partitions, "source")
    assert not manifest["approved_by_policy"]
    assert report["cross_partition"]["train_test"]["groups"] == 1
    assert any(x["conflicting_labels"] for x in report["exact_duplicate_groups"])
    assert len(report["unresolved_integrity_issues"]) >= 2


def test_selection_distribution_and_rng_separation():
    config = AugmentationConfig()
    clean = TrainingAugmentation(config, None, 42, 1)
    tensor = torch.zeros((2, 224, 224, 1), dtype=torch.uint8)
    assert clean.batch(tensor) is tensor
    assert clean.report()["counts"] == {"original": 2, "gaussian_noise": 0, "gaussian_blur": 0}
    fake = SimpleNamespace(bind=lambda _rng: {})
    augmented = TrainingAugmentation(config, fake, 42, 1)
    order = epoch_order(500, 42, 1)
    trials = [augmented.choose() for _ in range(20_000)]
    for name, target in (("original", 0.5), ("gaussian_noise", 0.25), ("gaussian_blur", 0.25)):
        assert sum(x.category == name for x in trials) / len(trials) == pytest.approx(
            target, abs=0.015
        )
    assert {x.severity for x in trials if x.category == "gaussian_blur"} == {1, 2, 3, 4, 5}
    assert order == epoch_order(500, 42, 1)
    assert order != epoch_order(500, 42, 2)


@pytest.mark.integration
def test_official_wheel_all_severities():
    config = load_config(CONFIG)
    if not Path(config.augmentation.wheel).is_file():
        pytest.skip(
            "Official hash-pinned wheel absent. See README to retrieve the verification fixture."
        )
    torch.set_num_threads(1)
    provider = OfficialGaussian(config.augmentation)
    rng = np.random.default_rng(15)
    source = rng.integers(0, 256, (224, 224, 1), dtype=np.uint8)
    duplicate = source.copy()
    for name, expected in (
        ("gaussian_noise", [0.04, 0.05, 0.06, 0.07, 0.08]),
        ("gaussian_blur", [3, 5, 7, 9, 11]),
    ):
        assert provider.provenance()["benchmark_parameters"][name] == expected
        for severity in range(1, 6):
            a = provider.apply(provider.bind(np.random.RandomState(42)), source, name, severity)
            b = provider.apply(provider.bind(np.random.RandomState(42)), source, name, severity)
            assert a.shape == source.shape and a.dtype == np.uint8
            assert np.array_equal(a, b) and not np.array_equal(a, duplicate)
    assert np.array_equal(source, duplicate)
    with pytest.raises(ValueError, match="Only official Gaussian"):
        provider.apply({}, source, "contrast_down", 1)
