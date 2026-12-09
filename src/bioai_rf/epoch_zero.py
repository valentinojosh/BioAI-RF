"""Compare unchanged random initializations with each seed's first validation epochs."""

from pathlib import Path
from time import perf_counter

import numpy as np

from bioai_rf.artifacts import timestamp, write_json
from bioai_rf.config import SEEDS, load_config
from bioai_rf.datasets.correction import CorrectedPneumoniaAdapter
from bioai_rf.evaluation import predict
from bioai_rf.final_verification import independent_metrics, rows
from bioai_rf.models import Preprocess, build_model, state_digest
from bioai_rf.research_control import read_json
from bioai_rf.runtime import device_for, loader


def diagnose(config, adapter, trained: list[dict], repo: Path) -> dict:
    began = perf_counter()
    dataset = adapter.validate(include_corruptions=False)
    samples = adapter.split("val")
    expected_count = dataset["splits"]["val"]["n"]
    if len(samples) != expected_count:
        raise ValueError("Epoch-zero diagnostic requires the entire corrected validation partition")
    normalization = dataset["normalization"]
    device = device_for(config.training.device)
    preprocessing = Preprocess(normalization["mean"], normalization["std"]).to(device)
    batches = loader(samples, config.training)
    output = []
    for seed in SEEDS:
        model = build_model(config.model, seed=seed).to(device).requires_grad_(False)
        before = state_digest(model)
        models = [row for row in trained if row["seed"] == seed]
        if len(models) != 2 or any(row["initial_model_sha256"] != before for row in models):
            raise ValueError(
                f"Epoch-zero initial state does not match its trained seed pair: {seed}"
            )
        labels, probabilities = predict(model, batches, preprocessing, device)
        after = state_digest(model)
        if not np.array_equal(labels, samples.labels) or after != before:
            raise ValueError("Epoch-zero state changed or validation order differed")
        metrics, _ = independent_metrics(labels, probabilities)
        first = {}
        for row in models:
            epoch = rows(repo / row["run_dir"] / "training_history.csv")[0]
            if int(epoch["epoch"]) != 1:
                raise ValueError(f"First recorded epoch missing for seed {seed}")
            first[row["strategy"]] = {
                name: float(epoch[f"val_{name}"])
                for name in (
                    "accuracy",
                    "balanced_accuracy",
                    "auroc",
                    "loss",
                    "sensitivity",
                    "specificity",
                )
            }
        output.append(
            {
                "seed": seed,
                "initial_model_sha256": before,
                "after_sha256": after,
                "state_unchanged": True,
                "validation": metrics,
                "first_epoch": first,
            }
        )
    count = np.bincount(samples.labels, minlength=2).tolist()
    return {
        "observed_at": timestamp(),
        "partition": "corrected_clean_validation",
        "samples_per_seed": len(samples),
        "seconds": perf_counter() - began,
        "models": output,
        "class_counts": count,
        "majority_pneumonia_baseline": {
            "accuracy": count[1] / sum(count),
            "balanced_accuracy": 0.5,
            "auroc": 0.5,
            "predicted_normal": 0,
            "predicted_pneumonia": sum(count),
        },
        "limitations": "A finite-cohort initialization diagnostic cannot resolve patient independence, shortcuts, acquisition confounding, or source-domain bias.",
    }


def main() -> None:
    repo = Path.cwd()
    config = load_config(repo / "configs/pneumonia.yaml")
    stage = Path(config.output) / "final_evaluation"
    proof = read_json(stage / "preflight.json")
    if not proof["verified"]:
        raise ValueError("Verify the completed training artifacts before epoch zero")
    result = diagnose(config, CorrectedPneumoniaAdapter(config.dataset), proof["models"], repo)
    write_json(stage / "epoch_zero.json", result)
    for row in result["models"]:
        print(
            f"Seed {row['seed']} balanced accuracy {row['validation']['balanced_accuracy']:.4f}; unchanged {row['state_unchanged']}"
        )


if __name__ == "__main__":
    main()
