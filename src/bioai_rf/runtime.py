"""Device selection, reproducible data loading, and local runtime diagnostics."""

import os
import platform
import random
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from bioai_rf.config import TrainingConfig
from bioai_rf.datasets.base import Samples


def command(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def telemetry() -> dict:
    query = command(
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    )
    if query:
        keys = ("gpu", "driver", "vram_total_mib", "vram_used_mib", "gpu_util_pct", "gpu_temp_c")
        return dict(
            zip(keys, (item.strip() for item in query.splitlines()[0].split(",")), strict=False)
        )
    return {}


def environment(*, probe: bool = False) -> dict:
    packages = ["torch", "torchvision", "numpy", "scikit-learn", "matplotlib", "PyYAML"]
    cuda = torch.cuda.is_available()
    info = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "os": platform.platform(),
        "dependencies": {name: metadata.version(name) for name in packages},
        "cuda_available": cuda,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "device": torch.cuda.get_device_name() if cuda else None,
        "gpu_properties_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
        "nvidia": telemetry(),
        "git_commit": command("git", "rev-parse", "HEAD"),
        "git_dirty": (
            None if (status := command("git", "status", "--porcelain")) is None else bool(status)
        ),
        "working_directory": str(Path.cwd()),
    }
    if probe and cuda:
        matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
        result = (matrix @ matrix).cpu().tolist()
        info["cuda_matmul"] = result
        if result != [[7.0, 10.0], [15.0, 22.0]]:
            raise ValueError("CUDA matrix multiplication returned an unexpected result")
    return info


def device_for(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested. Install the documented CUDA wheels and run 'doctor', "
            "or explicitly select '--device cpu'."
        )
    return torch.device(name)


def seed_all(config: TrainingConfig) -> None:
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(
    samples: Samples,
    config: TrainingConfig,
    *,
    order: list[int] | None = None,
    seed_offset: int = 0,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(samples.images), torch.from_numpy(samples.labels))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=order,
        num_workers=config.workers,
        pin_memory=config.pin_memory and config.device == "cuda",
        drop_last=False,
        generator=torch.Generator().manual_seed(config.seed + seed_offset),
        worker_init_fn=seed_worker,
    )


def subset_indices(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    if not 2 <= len(classes) <= count <= len(labels):
        raise ValueError("Smoke subset needs both classes and must fit the corrected partition")
    shuffled = rng.permutation(len(labels))
    first = [int(shuffled[np.flatnonzero(labels[shuffled] == label)[0]]) for label in classes]
    selected = [*first, *[int(i) for i in shuffled if i not in first][: count - len(first)]]
    return np.sort(np.asarray(selected))


def epoch_order(size: int, seed: int, epoch: int) -> list[int]:
    return (
        np.random.default_rng(np.random.SeedSequence([seed, epoch, 31])).permutation(size).tolist()
    )
