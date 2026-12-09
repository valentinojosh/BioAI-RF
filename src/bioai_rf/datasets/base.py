"""Adapters supply labeled, channels-last uint8 images and stable split order."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DatasetMetadata:
    name: str
    task: str
    classes: tuple[str, ...]
    positive_class: int | None
    channels: int
    resolution: int
    splits: dict[str, int]
    corruptions: dict[str, str]
    severities: tuple[int, ...]


@dataclass(frozen=True)
class Samples:
    images: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


class DatasetAdapter(ABC):
    metadata: DatasetMetadata

    @abstractmethod
    def acquire(self) -> list[dict]:
        """Download and verify benchmark files."""

    @abstractmethod
    def validate(self, *, include_corruptions: bool) -> dict:
        """Return integrity, provenance and any verified sample pairing."""

    @abstractmethod
    def split(self, name: str) -> Samples:
        """Load an official clean split."""

    @abstractmethod
    def corrupted(self, name: str, severity: int) -> Samples:
        """Load one official corruption condition."""

    def sample_id(self, split: str, index: int) -> str:
        """Return a stable positional ID scoped to a split or condition."""
        return f"{split}-{index:04d}"

    def original_indices(self, split: str) -> list[int]:
        return list(range(self.metadata.splits[split]))
