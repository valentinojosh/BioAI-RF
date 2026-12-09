"""Recalculate Phase I retrospective diagnostics without models or benchmark inference."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from bioai_rf.artifacts import file_hashes
from bioai_rf.augmentation import OfficialGaussian
from bioai_rf.config import load_config
from bioai_rf.datasets.pneumonia import PneumoniaAdapter
from bioai_rf.research_preflight import APPROVED_ARCHIVES
from bioai_rf.retrospective import (
    MANIFEST,
    historical_diagnostics,
    read_json,
    verified_sources,
    write_json,
)
from bioai_rf.retrospective_images import measure_images, verify_provider
from bioai_rf.retrospective_plots import draw, draw_private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--data", type=Path, help="directory containing the verified original archives"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new diagnostic working directory"
    )
    args = parser.parse_args()
    repo, destination = args.repo.resolve(), args.output.resolve()
    # Resolve symlinks before checking the allowed ignored working namespace.
    allowed = (repo / "outputs/retrospective_review").resolve()
    if (
        allowed != repo / "outputs/retrospective_review"
        or not destination.is_relative_to(allowed)
        or destination == allowed
    ):
        parser.error("Choose a new child directory under outputs/retrospective_review")
    cfg = load_config(repo / "configs/pneumonia.yaml", device="cpu")
    if args.data is not None:
        cfg = replace(cfg, dataset=replace(cfg.dataset, path=str(args.data.resolve())))
    data = Path(cfg.dataset.path)
    models, identities = verified_sources(repo)
    archive_hashes = {name: file_hashes(data / name)["sha256"] for name in APPROVED_ARCHIVES}
    if archive_hashes != APPROVED_ARCHIVES:
        raise ValueError("Approved archive bytes differ")
    torch.set_num_threads(1)
    adapter = PneumoniaAdapter(cfg.dataset)
    train, validation, test = (adapter.split(split) for split in ("train", "val", "test"))
    indices = read_json(repo / MANIFEST)["indices"]
    counts = {
        name: np.bincount(labels, minlength=2).tolist()
        for name, labels in (
            ("train", train.labels[indices["train"]]),
            ("validation", validation.labels[indices["val"]]),
            ("test", test.labels),
        )
    }
    if counts != {"train": [1214, 3494], "validation": [135, 381], "test": [234, 390]}:
        raise ValueError("Approved split label counts differ")
    destination.mkdir(parents=True, exist_ok=False)
    write_json(
        destination / "provenance.json",
        {
            "experiment_id": "rf-c4968a007d",
            "analysis": "retrospective exploratory",
            "historical_sources_sha256": identities,
            "archives_sha256": archive_hashes,
            "label_counts": counts,
            "training": False,
            "model_inference": False,
            "normalization": models[0]["normalization"],
        },
    )
    historical_diagnostics(repo, destination, models, train.labels, test.labels, cfg)
    print(
        "Reconciled historical assignments, probabilities, and checkpoint selections.", flush=True
    )
    provider = OfficialGaussian(cfg.augmentation)
    write_json(destination / "transformation_audit.json", verify_provider(cfg, provider))
    selections, panels = measure_images(
        provider, adapter, train, test, np.array(indices["train"]), destination
    )
    draw_private(destination, selections, panels)
    draw(destination, destination / "figures")
    print(f"Diagnostic output written to {destination.name}.")


if __name__ == "__main__":
    main()
