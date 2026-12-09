"""MedMNIST+ v3.0 and MedMNIST-C v0.1.0 PneumoniaMNIST adapter."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bioai_rf.artifacts import timestamp
from bioai_rf.config import CORRUPTIONS, DatasetConfig
from bioai_rf.datasets.acquisition import CLEAN, CORRUPTED, acquire, provenance
from bioai_rf.datasets.base import DatasetAdapter, DatasetMetadata, Samples
from bioai_rf.datasets.validation import (
    correspondence,
    fingerprints,
    safe_members,
    validate_samples,
)

# Verified against the publisher's MedMNIST 3.0.2 wheel (medmnist/info.py).
METADATA = DatasetMetadata(
    "pneumoniamnist",
    "binary-class",
    ("normal", "pneumonia"),
    1,
    1,
    224,
    {"train": 4708, "val": 524, "test": 624},
    CORRUPTIONS,
    (1, 2, 3, 4, 5),
)


class PneumoniaAdapter(DatasetAdapter):
    metadata = METADATA

    def __init__(self, config: DatasetConfig) -> None:
        self.root = Path(config.path)
        self._cached_category: tuple[str, Samples] | None = None

    def acquire(self) -> list[dict]:
        return [acquire(release, self.root) for release in (CLEAN, CORRUPTED)]

    def split(self, name: str) -> Samples:
        count = self.metadata.splits.get(name)
        if count is None:
            raise ValueError(f"Unknown clean split: {name}")
        with np.load(self.root / CLEAN.filename, allow_pickle=False) as data:
            expected = {
                f"{s}_{kind}" for s in self.metadata.splits for kind in ("images", "labels")
            }
            if set(data.files) != expected:
                raise ValueError(f"Unexpected clean NPZ keys: {data.files}")
            return validate_samples(
                data[f"{name}_images"], data[f"{name}_labels"], count, self.metadata, name
            )

    def _category(self, name: str) -> Samples:
        if self._cached_category is not None and self._cached_category[0] == name:
            return self._cached_category[1]
        if name not in self.metadata.corruptions:
            raise ValueError(f"Unknown corruption: {name}")
        member = f"pneumoniamnist/{name}.npz"
        with ZipFile(self.root / CORRUPTED.filename) as archive:
            entries = safe_members(archive)
            if member not in entries or entries[member].file_size > 170 * 1024**2:
                raise ValueError(f"Missing or unexpectedly large ZIP member: {member}")
            # Read only verified names into memory; never extract archive paths to disk.
            buffer = BytesIO(archive.read(entries[member]))
        with np.load(buffer, allow_pickle=False) as data:
            if set(data.files) != {"test_images", "test_labels"}:
                raise ValueError(f"Unexpected keys in {member}: {data.files}")
            samples = validate_samples(
                data["test_images"],
                data["test_labels"],
                self.metadata.splits["test"] * len(self.metadata.severities),
                self.metadata,
                name,
            )
        self._cached_category = name, samples
        return samples

    def corrupted(self, name: str, severity: int) -> Samples:
        if severity not in self.metadata.severities:
            raise ValueError(f"Unknown severity: {severity}")
        data = self._category(name)
        n = self.metadata.splits["test"]
        block = slice((severity - 1) * n, severity * n)
        return Samples(data.images[block], data.labels[block])

    def validate(self, *, include_corruptions: bool) -> dict:
        result = {
            "validated_at": timestamp(),
            "dataset": asdict(self.metadata),
            "files": [provenance(CLEAN, self.root)],
            "splits": {},
        }
        split_hashes = {}
        for name in self.metadata.splits:
            if name == "test" and not include_corruptions:
                continue
            samples = self.split(name)
            split_hashes[name] = Counter(
                sha256(image.tobytes()).digest() for image in samples.images
            )
            result["splits"][name] = {
                "n": len(samples),
                "class_counts": np.bincount(
                    samples.labels, minlength=len(self.metadata.classes)
                ).tolist(),
                "shape": list(samples.images.shape),
                "image_dtype": str(samples.images.dtype),
            }
            if name == "test":
                clean = samples
        result["exact_pixel_overlap"] = {
            f"{a}_{b}": len(split_hashes[a].keys() & split_hashes[b].keys())
            for a, b in combinations(split_hashes, 2)
        }
        if not include_corruptions:
            return result

        result["files"].append(provenance(CORRUPTED, self.root))
        rows = []
        image_hash_counts = split_hashes["test"]
        features = fingerprints(clean.images)
        for name in self.metadata.corruptions:
            distances = []
            for severity in self.metadata.severities:
                samples = self.corrupted(name, severity)
                pairing = correspondence(features, clean.labels, samples)
                if not pairing["labels_match_in_order"]:
                    raise ValueError(
                        f"{name} severity {severity}: test labels differ from clean partition order"
                    )
                mae = float(np.abs(samples.images.astype(np.int16) - clean.images).mean())
                rows.append(
                    {
                        "corruption": name,
                        "severity": severity,
                        "n": len(samples),
                        "mean_absolute_pixel_change": mae,
                        **pairing,
                    }
                )
                distances.append(mae)
            if any(a >= b for a, b in zip(distances, distances[1:], strict=False)):
                raise ValueError(
                    f"{name}: positional mean pixel deviation did not increase with severity"
                )
        result["conditions"] = rows
        result["pairing"] = {
            "verified": all(row["verified"] for row in rows),
            "byte_identical_clean_groups": sum(count > 1 for count in image_hash_counts.values()),
            "positions_in_byte_identical_groups": sum(
                count for count in image_hash_counts.values() if count > 1
            ),
            "evidence": "MedMNIST-C applies corruptions to the MedMNIST+ test split. "
            "Five contiguous blocks of 624 labels match clean order. Each row's "
            "16×16 block-mean image signature is compared with all clean images; "
            "the positional match must have Pearson r ≥ 0.85 and beat all others "
            "by > 0.0001. Increasing mean absolute pixel deviation checks severity order.",
            "limitation": "Release arrays contain no original image or patient identifiers. "
            "Pixel comparisons cannot distinguish byte-identical clean rows or establish patient identity.",
        }
        return result
