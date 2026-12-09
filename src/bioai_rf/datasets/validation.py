"""Integrity and positional image matching checks for the published arrays."""

import stat
from pathlib import PurePosixPath
from zipfile import ZipFile, ZipInfo

import numpy as np

from bioai_rf.datasets.base import DatasetMetadata, Samples


def safe_members(archive: ZipFile) -> dict[str, ZipInfo]:
    files = {}
    seen = set()
    for entry in archive.infolist():
        name = entry.filename
        parts = name.rstrip("/").split("/")
        if (
            PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") or ":" in part or "\\" in part for part in parts)
            or stat.S_ISLNK(entry.external_attr >> 16)
            or name.casefold() in seen
        ):
            raise ValueError(f"Unsafe or duplicate ZIP member: {name!r}")
        seen.add(name.casefold())
        if not entry.is_dir():
            files[name] = entry
    return files


def validate_samples(
    images: np.ndarray, labels: np.ndarray, count: int, metadata: DatasetMetadata, context: str
) -> Samples:
    side, channels = metadata.resolution, metadata.channels
    if channels == 1 and images.shape == (count, side, side):
        images = images[..., None]
    if images.shape != (count, side, side, channels) or images.dtype != np.uint8:
        raise ValueError(
            f"{context}: unexpected image shape or dtype {images.shape}, {images.dtype}"
        )
    if labels.shape not in ((count,), (count, 1)) or labels.dtype.kind not in "iu":
        raise ValueError(
            f"{context}: unexpected label shape or dtype {labels.shape}, {labels.dtype}"
        )
    labels = labels.reshape(-1)
    if not np.isin(labels, np.arange(len(metadata.classes))).all():
        raise ValueError(f"{context}: labels outside official class mapping")
    return Samples(np.ascontiguousarray(images), labels.astype(np.int64))


def fingerprints(images: np.ndarray, grid: int = 16) -> np.ndarray:
    """Compare coarse spatial structure across pixel-level noise and contrast changes."""
    n, height, width, channels = images.shape
    if height % grid or width % grid:
        raise ValueError("Image dimensions must be divisible by the matching grid")
    blocks = images.reshape(n, grid, height // grid, grid, width // grid, channels)
    features = blocks.mean(axis=(2, 4, 5), dtype=np.float32).reshape(n, -1)
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, np.finfo(np.float32).eps)


def correspondence(
    clean_features: np.ndarray, clean_labels: np.ndarray, corrupted: Samples
) -> dict:
    observed = fingerprints(corrupted.images)
    similarities = observed @ clean_features.T
    n = len(corrupted)
    rank = np.arange(n)
    diagonal = similarities[rank, rank].copy()
    similarities[rank, rank] = -np.inf
    alternative = similarities.max(axis=1)
    # Require a highly similar, unique positional match against every clean image.
    matched = (diagonal >= 0.85) & (diagonal - alternative > 0.0001)
    labels_match = bool(np.array_equal(clean_labels, corrupted.labels))
    return {
        "labels_match_in_order": labels_match,
        "matching_images": int(matched.sum()),
        "minimum_position_correlation": float(diagonal.min()),
        "minimum_correlation_margin": float((diagonal - alternative).min()) if n > 1 else None,
        "verified": labels_match and bool(matched.all()),
    }
