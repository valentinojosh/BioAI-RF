"""Audit published partitions and apply the approved validation-only correction."""

import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from bioai_rf.artifacts import atomic_path, file_hashes, write_json
from bioai_rf.config import DatasetConfig
from bioai_rf.datasets.acquisition import CLEAN, provenance
from bioai_rf.datasets.base import Samples
from bioai_rf.datasets.pneumonia import PneumoniaAdapter
from bioai_rf.datasets.validation import fingerprints

PARTITIONS = ("train", "val", "test")
CORRECTION_POLICY = "pneumonia-validation-exact-overlap-v1"


def pixel_hash(image: np.ndarray) -> str:
    return sha256(image.tobytes(order="C")).hexdigest()


def counts(labels: np.ndarray) -> list[int]:
    return np.bincount(labels, minlength=2).tolist()


def normalization(samples: Samples) -> dict:
    # Integer histogram counts keep reductions independent of floating-point summation order.
    histogram = np.zeros(256, dtype=np.int64)
    for image in samples.images:
        histogram += np.bincount(image.ravel(), minlength=256)
    support = np.arange(256, dtype=np.float64) / 255
    pixels = int(histogram.sum())
    mean = float((histogram * support).sum() / pixels)
    std = float(np.sqrt((histogram * (support - mean) ** 2).sum() / pixels))
    if not 0 < std <= 0.5:
        raise ValueError("Training normalization requires a finite nonzero standard deviation")
    return {
        "method": "global grayscale uint8/255 population moments",
        "samples": len(samples),
        "pixels": pixels,
        "mean": mean,
        "std": std,
    }


def exact_audit(splits: dict[str, Samples], source_sha: str) -> tuple[dict, dict]:
    occurrences = defaultdict(list)
    for name in PARTITIONS:
        for index, (image, label) in enumerate(
            zip(splits[name].images, splits[name].labels, strict=True)
        ):
            occurrences[pixel_hash(image)].append(
                {"split": name, "index": index, "label": int(label)}
            )

    pairs = {
        f"{a}_{b}": {"groups": 0, "records": {a: 0, b: 0}} for a, b in combinations(PARTITIONS, 2)
    }
    within = dict.fromkeys(PARTITIONS, 0)
    duplicates, excluded, problems = [], [], []
    for digest, records in sorted(occurrences.items()):
        if len(records) < 2:
            continue
        names = {row["split"] for row in records}
        conflicting = len({row["label"] for row in records}) > 1
        group = {
            "group_id": digest,
            "pixel_sha256": digest,
            "occurrences": records,
            "count": len(records),
            "crosses_partitions": len(names) > 1,
            "conflicting_labels": conflicting,
        }
        duplicates.append(group)
        for name in names:
            within[name] += sum(row["split"] == name for row in records) > 1
        for a, b in combinations(PARTITIONS, 2):
            if {a, b} <= names:
                entry = pairs[f"{a}_{b}"]
                entry["groups"] += 1
                for row in records:
                    if row["split"] in (a, b):
                        entry["records"][row["split"]] += 1
        if conflicting:
            problems.append(
                {"group_id": digest, "reason": "identical pixels have conflicting labels"}
            )
        if "test" in names and len(names) > 1:
            problems.append(
                {"group_id": digest, "reason": "confirmed development–test exact overlap"}
            )
        if names == {"train", "val"} and not conflicting:
            training_indices = [row["index"] for row in records if row["split"] == "train"]
            excluded.extend(
                {
                    **row,
                    "group_id": digest,
                    "training_indices": training_indices,
                    "reason": "exact pixel match in official training split with consistent label",
                }
                for row in records
                if row["split"] == "val"
            )
    excluded.sort(key=lambda row: row["index"])
    removed = {row["index"] for row in excluded}
    indices = {
        "train": list(range(len(splits["train"]))),
        "val": [i for i in range(len(splits["val"])) if i not in removed],
    }
    train_hashes = {pixel_hash(image) for image in splits["train"].images}
    val_hashes = {pixel_hash(splits["val"].images[i]) for i in indices["val"]}
    remaining = len(train_hashes & val_hashes)
    if remaining:
        problems.append({"reason": "exact overlap remains after correction", "groups": remaining})
    original = {
        key: {"n": len(value), "class_counts": counts(value.labels)}
        for key, value in splits.items()
    }
    corrected = {
        key: {"n": len(ids), "class_counts": counts(splits[key].labels[ids])}
        for key, ids in indices.items()
    }
    manifest = {
        "protocol": CORRECTION_POLICY,
        "source_sha256": source_sha,
        "indices": indices,
        "excluded_validation": excluded,
        "original": original,
        "corrected": corrected,
        "remaining_train_val_exact_groups": remaining,
        "approved_by_policy": not problems,
    }
    audit = {
        "hash_method": "SHA-256 of original uint8 grayscale pixel bytes in C order",
        "duplicate_group_count": len(duplicates),
        "exact_duplicate_groups": duplicates,
        "within_partition_group_counts": within,
        "cross_partition": pairs,
        "unresolved_integrity_issues": problems,
    }
    return manifest, audit


def screen_near_duplicates(splits: dict[str, Samples]) -> dict:
    features = {name: fingerprints(splits[name].images, grid=32) for name in PARTITIONS}
    results = {}
    for a, b in combinations(PARTITIONS, 2):
        similarities = features[a] @ features[b].T
        candidates, strong = [], 0
        for i, j in zip(*np.where(similarities >= 0.97), strict=True):
            left, right = splits[a].images[i], splits[b].images[j]
            if np.array_equal(left, right):
                continue
            distance = float(np.abs(left.astype(np.int16) - right).mean())
            correlation = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
            if not np.isfinite(correlation):
                continue
            likely = correlation >= 0.995 and distance <= 4
            strong += likely
            candidates.append(
                {
                    "positions": {a: int(i), b: int(j)},
                    "coarse_correlation": float(similarities[i, j]),
                    "pixel_correlation": correlation,
                    "mean_absolute_pixel_difference": distance,
                    "same_label": bool(splits[a].labels[i] == splits[b].labels[j]),
                    "classification": "strong candidate" if likely else "ambiguous candidate",
                }
            )
        candidates.sort(
            key=lambda item: (
                item["classification"] != "strong candidate",
                -item["pixel_correlation"],
            )
        )
        results[f"{a}_{b}"] = {
            "candidates": len(candidates),
            "strong_candidates": strong,
            "representative_candidates": candidates[:12],
        }
    return {
        "method": "Pearson correlation of 32×32 block means (≥0.97), then full-resolution Pearson and pixel MAE. "
        "Strong candidates require full-resolution Pearson ≥0.995 and mean absolute pixel difference ≤4/255.",
        "limitation": "Similarity screening cannot establish source-image or patient identity. "
        "Exact matches are excluded from this screen. Near candidates do not change partitions.",
        "pairs": results,
    }


def make_correction(adapter: PneumoniaAdapter, manifest_path: Path, report_path: Path) -> dict:
    release = adapter.validate(include_corruptions=True)
    splits = {name: adapter.split(name) for name in PARTITIONS}
    manifest, audit = exact_audit(splits, release["files"][0]["sha256"])
    manifest["normalization"] = normalization(splits["train"])
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"Existing correction manifest differs at {manifest_path}")
    else:
        with atomic_path(manifest_path) as temporary:
            temporary.write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\r\n",
            )
    audit.update(
        {
            "corrected_manifest_sha256": file_hashes(manifest_path)["sha256"],
            "correction": manifest,
            "release_validation": release,
            "near_duplicate_screen": screen_near_duplicates(splits),
            "patient_identity": "Patient and original source-image identifiers are unavailable.",
        }
    )
    write_json(report_path, audit)
    return audit


class CorrectedPneumoniaAdapter(PneumoniaAdapter):
    def __init__(self, config: DatasetConfig) -> None:
        super().__init__(config)
        path = Path(config.manifest)
        self.manifest_sha = file_hashes(path)["sha256"]
        if self.manifest_sha != config.manifest_sha256:
            raise ValueError("Correction manifest differs from the approved SHA-256")
        self.correction = json.loads(path.read_text(encoding="utf-8"))
        if self.correction.get("protocol") != CORRECTION_POLICY or not self.correction.get(
            "approved_by_policy"
        ):
            raise ValueError("The corrected dataset has unresolved integrity findings")
        source = provenance(CLEAN, self.root)
        if source["sha256"] != self.correction["source_sha256"]:
            raise ValueError("The corrected manifest refers to a different clean archive")

    def split(self, name: str) -> Samples:
        original = super().split(name)
        if name == "test":
            return original
        indices = self.correction["indices"][name]
        if (
            sorted(set(indices)) != indices
            or not indices
            or not 0 <= indices[0] <= indices[-1] < len(original)
        ):
            raise ValueError(f"Invalid original indices for corrected {name}")
        if len(indices) == len(original):
            return original
        return Samples(original.images[indices], original.labels[indices])

    def original_indices(self, split: str) -> list[int]:
        if split == "test":
            return super().original_indices(split)
        return list(self.correction["indices"][split])

    def validate(self, *, include_corruptions: bool) -> dict:
        inspected = super().validate(include_corruptions=include_corruptions)
        if inspected["exact_pixel_overlap"]["train_val"]:
            raise ValueError("Corrected training and validation share exact image hashes")
        inspected["correction_manifest_sha256"] = self.manifest_sha
        inspected["normalization"] = self.correction["normalization"]
        return inspected
