"""Validated experiment configuration and immutable training settings."""

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import get_type_hints

import yaml

CORRUPTIONS = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "contrast_down": "Reduced contrast",
}
PROTOCOL = "robustness_v2"
STRATEGIES = ("clean", "corruption_augmented")
SEEDS = (42, 123, 456)


@dataclass(frozen=True)
class DatasetConfig:
    name: str = "pneumoniamnist"
    path: str = "../data"
    resolution: int = 224
    corruptions: tuple[str, ...] = tuple(CORRUPTIONS)
    severities: tuple[int, ...] = (1, 2, 3, 4, 5)
    manifest: str = "../data/manifests/pneumonia-corrected.json"
    manifest_sha256: str = "9a546d43944e15e80c8bd776b6ec181b64d4cbcf002d2fa1ea67fdf85b71cc67"


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "resnet18"
    initialization: str = "random"
    classes: int = 2


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 32
    workers: int = 0
    pin_memory: bool = True
    device: str = "cuda"
    mixed_precision: bool = True
    deterministic: bool = False
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    minimum_lr: float = 0.000001
    minimum_epochs: int = 30
    early_stopping_patience: int = 15
    improvement_tolerance: float = 0.0001
    progress_batches: int = 20


@dataclass(frozen=True)
class Profiles:
    smoke_epochs: int = 2
    smoke_train: int = 64
    smoke_validation: int = 64
    preliminary_epochs: int = 10
    full_epochs: int = 100

    def epochs(self, profile: str) -> int:
        if profile not in ("smoke", "preliminary", "full"):
            raise ValueError(f"Unknown training profile: {profile}")
        return getattr(self, f"{profile}_epochs")


@dataclass(frozen=True)
class CalibrationConfig:
    bins: int = 15
    high_confidence: float = 0.9
    bootstrap_replicates: int = 1000
    bootstrap_seed: int = 903


@dataclass(frozen=True)
class AugmentationConfig:
    provider: str = "medmnistc"
    version: str = "0.1.0"
    wheel: str = "../data/providers/medmnistc-0.1.0-py3-none-any.whl"
    categories: tuple[str, ...] = ("original", "gaussian_noise", "gaussian_blur")
    original_probability: float = 0.5
    noise_probability: float = 0.25
    blur_probability: float = 0.25
    severity_sampling: str = "uniform_discrete_1_to_5"

    def signature(self) -> dict:
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
            if key != "wheel"
        }


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    profiles: Profiles
    calibration: CalibrationConfig
    output: str
    protocol: str = PROTOCOL
    strategy: str = "clean"
    augmentation: AugmentationConfig = AugmentationConfig()

    def resolved(self) -> dict:
        return asdict(self)

    def training_signature(self, profile: str) -> dict:
        options = asdict(self.training)
        options.pop("progress_batches")
        signature = {
            "dataset": self.dataset.name,
            "resolution": self.dataset.resolution,
            "model": asdict(self.model),
            "training": options,
            "smoke": profile == "smoke",
            "protocol": self.protocol,
            "strategy": self.strategy,
            "correction_manifest_sha256": self.dataset.manifest_sha256,
            "augmentation": self.augmentation.signature(),
        }
        if profile == "smoke":
            signature["subset"] = [self.profiles.smoke_train, self.profiles.smoke_validation]
        return signature


def section(cls, options, name: str):
    if not isinstance(options, dict):
        raise ValueError(f"{name}: expected a mapping")
    hints = get_type_hints(cls)
    unknown = options.keys() - {field.name for field in fields(cls)}
    if unknown:
        raise ValueError(f"{name}: unknown settings {sorted(unknown, key=str)}")
    parsed = {}
    for key, value in options.items():
        expected = hints[key]
        if expected == tuple[str, ...] or expected == tuple[int, ...]:
            item_type = expected.__args__[0]
            if not isinstance(value, (tuple, list)) or any(
                type(item) is not item_type for item in value
            ):
                raise ValueError(
                    f"{name}.{key}: expected a sequence of {item_type.__name__} values"
                )
            value = tuple(value)
        elif expected is float and type(value) in (int, float) and math.isfinite(value):
            value = float(value)
        elif type(value) is not expected or expected is float:
            raise ValueError(f"{name}.{key}: expected a finite {expected.__name__} value")
        parsed[key] = value
    return cls(**parsed)


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def load_config(
    path: Path, *, device: str | None = None, strategy: str | None = None, seed: int | None = None
) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(raw, dict), "Configuration must contain a YAML mapping")
    classes = {
        "dataset": DatasetConfig,
        "model": ModelConfig,
        "training": TrainingConfig,
        "profiles": Profiles,
        "calibration": CalibrationConfig,
        "augmentation": AugmentationConfig,
    }
    require(
        raw.keys() <= classes.keys() | {"output", "protocol", "strategy"},
        "Unknown top-level setting",
    )
    sections = {name: section(cls, raw.get(name, {}), name) for name, cls in classes.items()}
    d, m, t, p, c, a = (sections[name] for name in classes)
    t = replace(
        t, device=t.device if device is None else device, seed=t.seed if seed is None else seed
    )
    sections["training"] = t
    protocol = raw.get("protocol", PROTOCOL)
    require(protocol == PROTOCOL, "Only the from-scratch robustness protocol is active")
    configured_strategy = raw.get("strategy", "clean")
    require(configured_strategy in STRATEGIES, "Unknown training strategy in configuration")
    strategy = configured_strategy if strategy is None else strategy
    require(strategy in STRATEGIES, "Unknown training strategy")
    require(
        d.name == "pneumoniamnist" and d.resolution == 224, "Phase I uses PneumoniaMNIST at 224"
    )
    require(
        set(d.corruptions) == CORRUPTIONS.keys() and len(d.corruptions) == 3,
        "Phase I requires each of the three configured corruptions once",
    )
    require(d.severities == (1, 2, 3, 4, 5), "Phase I requires severities 1–5 in order")
    require(
        (m.architecture, m.initialization, m.classes) == ("resnet18", "random", 2),
        "The revised protocol requires randomly initialized ResNet-18 with two classes",
    )
    require(t.device in ("cpu", "cuda") and 0 <= t.workers <= 16, "Invalid device or worker count")
    require(
        t.seed in SEEDS and t.batch_size >= 2 and t.progress_batches > 0,
        "Invalid seed, batch size, or progress interval",
    )
    require(
        0 < t.minimum_lr <= t.learning_rate and t.weight_decay >= 0, "Invalid optimizer settings"
    )
    require(
        0 < t.scheduler_factor < 1 and 0 <= t.scheduler_patience < t.early_stopping_patience,
        "Scheduler must be able to reduce learning rate before early stopping",
    )
    require(
        t.improvement_tolerance >= 0 and 1 <= t.minimum_epochs <= p.full_epochs,
        "Invalid early stopping tolerance or minimum epochs",
    )
    require(
        1 <= p.smoke_epochs <= 2 and 2 <= p.smoke_train <= 64 and 2 <= p.smoke_validation <= 64,
        "Invalid smoke profile",
    )
    require(1 <= p.preliminary_epochs <= p.full_epochs <= 100, "Invalid epoch targets")
    require(2 <= c.bins <= 100 and 0 < c.high_confidence <= 1, "Invalid calibration settings")
    require(
        0 <= c.bootstrap_seed < 2**32 and 0 <= c.bootstrap_replicates <= 100_000,
        "Invalid bootstrap settings",
    )
    require(
        p.preliminary_epochs == 10 and t.minimum_epochs >= 30,
        "Preliminary training requires 10 epochs and full early stopping starts at epoch 30 or later",
    )
    require(
        a.categories == AugmentationConfig().categories,
        "Only original, Gaussian noise and Gaussian blur can be used",
    )
    choices = (a.original_probability, a.noise_probability, a.blur_probability)
    require(
        math.isclose(sum(choices), 1) and choices == (0.5, 0.25, 0.25),
        "Augmentation probabilities must be 0.50/0.25/0.25",
    )
    require(
        (a.provider, a.version, a.severity_sampling)
        == ("medmnistc", "0.1.0", "uniform_discrete_1_to_5"),
        "Use MedMNIST-C 0.1.0 and uniform discrete severities 1–5",
    )
    require(
        len(d.manifest_sha256) == 64 and all(c in "0123456789abcdef" for c in d.manifest_sha256),
        "The corrected partition manifest needs an approved SHA-256",
    )
    output = raw.get("output", "../outputs/robustness_v2")
    require(
        isinstance(output, str)
        and bool(output.strip())
        and all(x.strip() for x in (d.path, d.manifest, a.wheel)),
        "Data and output paths must be nonempty strings",
    )
    output_path = (path.parent / output).resolve()
    require(
        output_path.name == PROTOCOL and "legacy" not in output_path.parts,
        "Active output must use the robustness_v2 namespace",
    )
    sections["dataset"] = replace(
        d,
        path=str((path.parent / d.path).resolve()),
        manifest=str((path.parent / d.manifest).resolve()),
    )
    sections["augmentation"] = replace(a, wheel=str((path.parent / a.wheel).resolve()))
    return ExperimentConfig(
        **sections, output=str(output_path), protocol=protocol, strategy=strategy
    )
