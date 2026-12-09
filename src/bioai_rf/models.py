"""Randomly initialized ResNet-18 and training-derived preprocessing."""

import hashlib
import math

import torch
from torch import nn
from torchvision.models import resnet18

from bioai_rf.config import ModelConfig

PREPROCESSING = "grayscale-unit-global-training-moments-v2"


def build_model(config: ModelConfig, *, seed: int = 42) -> nn.Module:
    if config.architecture != "resnet18" or config.initialization != "random":
        raise ValueError("Only randomly initialized ResNet-18 is supported")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, config.classes)
    return model


def state_digest(model: nn.Module) -> str:
    """Hash tensor names, dtypes, shapes and bytes in a deterministic order."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}|{tensor.dtype}|{list(tensor.shape)}\n".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class Preprocess(nn.Module):
    def __init__(self, mean: float, std: float) -> None:
        super().__init__()
        if not 0 <= mean <= 1 or not math.isfinite(std) or not 0 < std <= 0.5:
            raise ValueError("Invalid training-derived normalization")
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.permute(0, 3, 1, 2).float().div_(255)
        return ((images - self.mean) / self.std).expand(-1, 3, -1, -1)
