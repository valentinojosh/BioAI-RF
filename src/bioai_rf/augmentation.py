"""Controlled training calls to the two official MedMNIST-C Gaussian methods."""

import ast
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional

from bioai_rf.artifacts import file_hashes
from bioai_rf.config import AugmentationConfig

WHEEL_SHA256 = "4529626f0ce7e498fe876acd12e50c3776103f9bfeb99afd3e7dba34a1779e34"
GAUSSIAN_METHODS = {
    "gaussian_noise": ("noise", "GaussianNoise"),
    "gaussian_blur": ("filter", "GaussianBlur"),
}


class OfficialGaussian:
    """Bind intact apply methods from the hash-pinned PyPI wheel.

    The two method bodies use NumPy and torchvision/Pillow. Importing the entire
    upstream registry additionally imports Wand/ImageMagick and pins scikit-image.
    """

    def __init__(self, config: AugmentationConfig) -> None:
        path = Path(config.wheel)
        if not path.is_file():
            raise ValueError(f"Official MedMNIST-C wheel is missing: {path}. See README setup.")
        if file_hashes(path)["sha256"] != WHEEL_SHA256:
            raise ValueError(
                "MedMNIST-C official wheel SHA-256 does not match the approved release"
            )
        self.config = config
        self.methods = {}
        self.parameters = {}
        with ZipFile(path) as wheel:
            registry = self._registry(wheel)
            for key, (module, class_name) in GAUSSIAN_METHODS.items():
                filename = f"medmnistc/corruptions/{module}.py"
                source = ast.parse(wheel.read(filename))
                node = next(
                    item
                    for item in source.body
                    if isinstance(item, ast.ClassDef) and item.name == class_name
                )
                method = next(
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and item.name == "apply"
                )
                self.methods[key] = compile(
                    ast.Module(body=[method], type_ignores=[]), filename, "exec"
                )
                call = registry[key]
                if not isinstance(call, ast.Call) or call.func.id != class_name:
                    raise ValueError(f"Unexpected official registry binding for {key}")
                parameters = next(
                    keyword.value for keyword in call.keywords if keyword.arg == "severity_params"
                )
                self.parameters[key] = ast.literal_eval(parameters)
            manager = ast.parse(wheel.read("medmnistc/dataset_manager.py"))
            severity = next(
                item
                for item in ast.walk(manager)
                if isinstance(item, ast.For)
                and isinstance(item.target, ast.Name)
                and item.target.id == "severity"
            )
            if ast.unparse(severity.iter) != "range(0, 5)":
                raise ValueError("Unexpected official benchmark severity indexing")

    @staticmethod
    def _registry(wheel: ZipFile) -> dict:
        tree = ast.parse(wheel.read("medmnistc/corruptions/registry.py"))
        registry = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(x, ast.Name) and x.id == "CORRUPTIONS_DS" for x in node.targets)
        )
        group = next(
            value
            for key, value in zip(registry.keys, registry.values, strict=True)
            if ast.literal_eval(key) == "pneumoniamnist"
        )
        return {
            ast.literal_eval(key): value
            for key, value in zip(group.keys, group.values, strict=True)
        }

    def provenance(self) -> dict:
        return {
            "provider": self.config.provider,
            "version": self.config.version,
            "release": "https://pypi.org/project/medmnistc/0.1.0/",
            "wheel_sha256": WHEEL_SHA256,
            "license": "Apache-2.0",
            "api": "unchanged official GaussianNoise.apply and GaussianBlur.apply",
            "registry_parameters": self.parameters,
            "benchmark_parameters": {key: values[:5] for key, values in self.parameters.items()},
            "severity": "user levels 1–5 map to upstream indices 0–4 in dataset_manager.py",
            "image_format": "224×224 grayscale uint8, Pillow L input, grayscale uint8 output",
            "compatibility": "Hash-pinned selective binding. Full registry imports Wand/ImageMagick "
            "and pins scikit-image 0.23.2 without a Windows CPython 3.13 wheel. "
            "The two selected method bodies require only NumPy and torchvision/Pillow.",
        }

    def bind(self, random: np.random.RandomState) -> dict:
        local_numpy = SimpleNamespace(array=np.array, clip=np.clip, uint8=np.uint8, random=random)
        bound = {}
        for name, code in self.methods.items():
            namespace = {"np": local_numpy, "TF": functional}
            exec(code, namespace)  # Verified official wheel and exact method names above.
            bound[name] = namespace["apply"]
        return bound

    def apply(self, methods: dict, image: np.ndarray, category: str, severity: int) -> np.ndarray:
        if category not in GAUSSIAN_METHODS or not 1 <= severity <= 5:
            raise ValueError("Only official Gaussian noise and blur at severities 1–5 are allowed")
        if image.dtype != np.uint8 or image.shape != (224, 224, 1):
            raise ValueError("Augmentation requires a 224×224 grayscale uint8 source")
        original = Image.fromarray(image[..., 0])
        result = methods[category](
            SimpleNamespace(severity_params=self.parameters[category]),
            original,
            severity=severity - 1,
            augmentation=False,
        )
        if result.dtype != np.uint8 or result.shape != (224, 224):
            raise ValueError(
                f"Unexpected official augmentation output: {result.shape}, {result.dtype}"
            )
        return result[..., None]


@dataclass(frozen=True)
class Choice:
    category: str
    severity: int


class TrainingAugmentation:
    """Track epoch presentations with RNG streams independent of model and loader."""

    def __init__(
        self, options: AugmentationConfig, provider: OfficialGaussian | None, seed: int, epoch: int
    ) -> None:
        self.options, self.provider = options, provider
        self.selection = np.random.default_rng(np.random.SeedSequence([seed, epoch, 101]))
        self.severity = np.random.default_rng(np.random.SeedSequence([seed, epoch, 102]))
        noise_seed = np.random.SeedSequence([seed, epoch, 103]).generate_state(1)[0]
        self.methods = provider.bind(np.random.RandomState(noise_seed)) if provider else {}
        self.counts = dict.fromkeys(options.categories, 0)
        self.levels = {name: [0] * 5 for name in GAUSSIAN_METHODS}
        self.seconds = 0.0
        self.errors = 0

    def choose(self) -> Choice:
        if self.provider is None:
            return Choice("original", 0)
        value = self.selection.random()
        if value < self.options.original_probability:
            return Choice("original", 0)
        category = (
            "gaussian_noise"
            if value < self.options.original_probability + self.options.noise_probability
            else "gaussian_blur"
        )
        return Choice(category, int(self.severity.integers(1, 6)))

    def batch(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.provider is None:
            self.counts["original"] += len(tensor)
            return tensor
        start = time.perf_counter()
        output = tensor.clone()
        for index, image in enumerate(tensor.numpy()):
            choice = self.choose()
            if choice.severity:
                try:
                    augmented = self.provider.apply(
                        self.methods, image, choice.category, choice.severity
                    )
                except (RuntimeError, ValueError, OSError):
                    self.errors += 1
                    raise
                output[index].copy_(torch.from_numpy(augmented))
                self.levels[choice.category][choice.severity - 1] += 1
            self.counts[choice.category] += 1
        self.seconds += time.perf_counter() - start
        return output

    def report(self) -> dict:
        total = sum(self.counts.values())
        return {
            "presentations": total,
            "counts": self.counts,
            "proportions": {
                key: value / total if total else 0 for key, value in self.counts.items()
            },
            "severity_counts_1_to_5": self.levels,
            "seconds": self.seconds,
            "errors": self.errors,
        }
