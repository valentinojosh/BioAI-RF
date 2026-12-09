"""Completed-epoch persistence and validation-loss checkpoint selection."""

import random
import shutil
from pathlib import Path

import numpy as np
import torch

from bioai_rf.artifacts import atomic_path, file_hashes, write_csv, write_json

FORMAT_VERSION = 2


def rng_state(device: torch.device) -> dict:
    algorithm, keys, position, has_gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            algorithm,
            torch.from_numpy(keys.astype(np.int64)),
            position,
            has_gaussian,
            cached,
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, keys.numpy().astype(np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(path: Path) -> dict:
    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return data


def check_compatibility(state: dict, expected: dict) -> None:
    mismatches = [name for name, value in expected.items() if state.get(name) != value]
    if mismatches:
        raise ValueError(f"Checkpoint does not match: {', '.join(mismatches)}")


class CheckpointManager:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.directory = run_dir / "checkpoints"
        self.latest = self.directory / "latest.pt"
        self.best = self.directory / "best.pt"

    def selected(self, epoch: int) -> Path:
        return self.directory / f"best-epoch-{epoch:03d}.pt"

    def commit(self, state: dict, common: dict, *, improved: bool) -> None:
        if improved:
            with atomic_path(self.selected(state["epoch"])) as temporary:
                torch.save(
                    {
                        "format_version": FORMAT_VERSION,
                        "kind": "selected",
                        **common,
                        "epoch": state["epoch"],
                        "model_state": state["model_state"],
                        "val_loss": state["best_loss"],
                    },
                    temporary,
                )
        with atomic_path(self.latest) as temporary:
            torch.save(
                {"format_version": FORMAT_VERSION, "kind": "resume", **common, **state}, temporary
            )
        self.publish(state, copy_best=improved)

    def publish(self, state: dict, *, copy_best: bool = True) -> None:
        # The latest state is authoritative. Regenerate its derived outputs after interruption.
        if copy_best:
            with atomic_path(self.best) as temporary:
                shutil.copyfile(self.selected(state["best_epoch"]), temporary)
        write_csv(self.run_dir / "training_history.csv", state["history"])
        profiles = state["augmentation_history"]
        categories = ("original", "gaussian_noise", "gaussian_blur")
        totals = {key: sum(row["counts"][key] for row in profiles) for key in categories}
        count = sum(totals.values())
        write_json(
            self.run_dir / "augmentation.json",
            {
                "epochs": profiles,
                "total": {
                    "presentations": count,
                    "counts": totals,
                    "proportions": {key: value / count for key, value in totals.items()},
                    "severity_counts_1_to_5": {
                        name: [
                            sum(row["severity_counts_1_to_5"][name][i] for row in profiles)
                            for i in range(5)
                        ]
                        for name in categories[1:]
                    },
                    "seconds": sum(row["seconds"] for row in profiles),
                    "errors": sum(row["errors"] for row in profiles),
                },
            },
        )
        for candidate in self.directory.glob("best-epoch-*.pt"):
            if candidate != self.selected(state["best_epoch"]):
                candidate.unlink()

    def freeze(self, state: dict) -> dict:
        return {
            "epoch": state["best_epoch"],
            "validation_loss": state["best_loss"],
            "checkpoint_sha256": file_hashes(self.best)["sha256"],
        }
