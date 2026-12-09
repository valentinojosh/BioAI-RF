from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from bioai_rf.artifacts import new_run
from bioai_rf.config import DatasetConfig, load_config
from bioai_rf.datasets.acquisition import CLEAN, CORRUPTED
from bioai_rf.datasets.base import Samples
from bioai_rf.datasets.pneumonia import METADATA, PneumoniaAdapter
from bioai_rf.datasets.validation import (
    correspondence,
    fingerprints,
    safe_members,
    validate_samples,
)
from bioai_rf.models import Preprocess

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pneumonia.yaml"


def test_config_and_metadata(tmp_path):
    config = load_config(CONFIG, device="cpu")
    assert config.training.device == "cpu"
    assert config.profiles.epochs("full") == 100
    assert config.dataset.path == str(CONFIG.parent.parent / "data")
    assert config.training_signature("full") == config.training_signature("preliminary")
    assert config.training_signature("smoke") != config.training_signature("full")
    assert METADATA.classes == ("normal", "pneumonia")
    assert METADATA.positive_class == 1
    path = tmp_path / "invalid.yaml"
    for content, match in [
        ("training: {batch_size: true}", "batch_size"),
        ("dataset: {severities: [0, 1]}", "severities"),
        ("model: {initialization: imagenet}", "randomly initialized"),
        ("augmentation: {categories: [original, contrast_down, gaussian_blur]}", "Only original"),
        ("augmentation: {noise_probability: 0.5}", "probabilities"),
        ("training: {scheduler_patience: 18}", "Scheduler"),
        ("misspelled: 1", "Unknown"),
    ]:
        path.write_text(content)
        with pytest.raises(ValueError, match=match):
            load_config(path)


def test_preprocess_keeps_resolution():
    fields = Preprocess(0.5, 0.25)
    image = torch.full((2, 16, 16, 1), 255, dtype=torch.uint8)
    result = fields(image)
    assert result.shape == (2, 3, 16, 16)
    np.testing.assert_allclose(
        result[0, :, 0, 0].numpy(),
        [2.0, 2.0, 2.0],
        rtol=1e-6,
    )


def test_zip_member_and_array_validation(tmp_path):
    adapter = PneumoniaAdapter(DatasetConfig(path=str(tmp_path)))
    adapter.metadata = replace(METADATA, resolution=16, splits={"train": 2, "val": 2, "test": 2})
    images = np.stack([np.zeros((16, 16)), np.full((16, 16), 50)]).astype(np.uint8)
    labels = np.array([[0], [1]], dtype=np.uint8)
    np.savez(
        tmp_path / CLEAN.filename,
        **{
            f"{s}_{kind}": value
            for s in adapter.metadata.splits
            for kind, value in (("images", images), ("labels", labels))
        },
    )
    assert adapter.split("train").images.shape == (2, 16, 16, 1)
    with pytest.raises(ValueError, match="dtype"):
        validate_samples(images.astype(float), labels, 2, adapter.metadata, "test")
    with pytest.raises(ValueError, match="labels outside"):
        validate_samples(images, labels + 1, 2, adapter.metadata, "test")
    payload = BytesIO()
    np.savez(
        payload,
        test_images=np.concatenate([images + i for i in range(1, 6)]),
        test_labels=np.tile(labels, (5, 1)),
    )
    with ZipFile(tmp_path / CORRUPTED.filename, "w") as archive:
        archive.writestr("pneumoniamnist/gaussian_noise.npz", payload.getvalue())
    assert adapter.corrupted("gaussian_noise", 5).images[0].item((0, 0, 0)) == 5
    assert adapter.corrupted("gaussian_noise", 1).images[1].item((0, 0, 0)) == 51
    with pytest.raises(ValueError, match="severity"):
        adapter.corrupted("gaussian_noise", 0)
    with ZipFile(tmp_path / "invalid.zip", "w") as archive:
        archive.writestr("../escape.npy", b"")
    with ZipFile(tmp_path / "invalid.zip") as archive, pytest.raises(ValueError, match="Unsafe"):
        safe_members(archive)


def test_pairing_requires_image_evidence():
    rng = np.random.default_rng(10)
    images = rng.integers(0, 190, size=(4, 16, 16, 1), dtype=np.uint8)
    labels = np.array([0, 0, 1, 1])
    features = fingerprints(images)
    assert correspondence(features, labels, Samples(images + 10, labels))["verified"]
    moved = correspondence(features, labels, Samples(images[[1, 0, 2, 3]], labels))
    assert moved["labels_match_in_order"]
    assert moved["matching_images"] == 2
    assert not moved["verified"]
    duplicates = images[[0, 0, 2, 3]]
    assert (
        correspondence(fingerprints(duplicates), labels, Samples(duplicates, labels))[
            "matching_images"
        ]
        == 2
    )


def test_runs_use_unique_directories(tmp_path):
    first, second = new_run(tmp_path, "smoke"), new_run(tmp_path, "smoke")
    assert first.is_dir() and second.is_dir()
    assert first != second
