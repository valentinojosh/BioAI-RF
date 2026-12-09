"""Run or verify the frozen Phase I benchmark using its explicit local preflight."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bioai_rf.artifacts import exclusive, file_hashes, timestamp, write_json
from bioai_rf.config import load_config
from bioai_rf.final_verification import verify_evaluation, verify_study
from bioai_rf.research_control import read_json


def infer(repo: Path, config_path: Path, stage: Path, proof: dict) -> None:
    study_start = perf_counter()
    budget_seconds = 1800
    measurements = []
    workload = stage / "inference_workload.json"
    with exclusive(stage / ".inference.lock"):
        for model in proof["models"]:
            run = repo / model["run_dir"]
            destination = run / "evaluation"
            reused = destination.exists()
            run_start = perf_counter()
            if not reused:
                print(f"Evaluating frozen run {model['run_id']}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "bioai_rf",
                        "evaluate",
                        "--config",
                        str(config_path),
                        "--strategy",
                        model["strategy"],
                        "--seed",
                        str(model["seed"]),
                        "--checkpoint",
                        str(run / "checkpoints" / "best.pt"),
                        "--authorize",
                        "final-evaluation",
                        "--experiment-id",
                        proof["experiment_id"],
                    ],
                    cwd=repo,
                    check=True,
                )
            verify_evaluation(repo, proof, model)
            measurements.append(
                {
                    "run_id": model["run_id"],
                    "reused_verified_evaluation": reused,
                    "session_wall_seconds": perf_counter() - run_start,
                    **read_json(destination / "timing.json"),
                }
            )
            missing = len(proof["models"]) - len(measurements)
            elapsed = perf_counter() - study_start
            write_json(
                workload,
                {
                    "experiment_id": proof["experiment_id"],
                    "updated_at": timestamp(),
                    "complete": not missing,
                    "runs": measurements,
                    "session_wall_seconds": elapsed,
                    "missing_models": missing,
                },
            )
            new_runs = [
                r["session_wall_seconds"]
                for r in measurements
                if not r["reused_verified_evaluation"]
            ]
            if (
                missing
                and new_runs
                and elapsed + (sum(new_runs) / len(new_runs)) * missing > budget_seconds
            ):
                raise ValueError(
                    "Projected inference exceeds the 30-minute budget. Completed runs are preserved."
                )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("infer", "verify", "verify-review"))
    parser.add_argument("--authorize", choices=("final-evaluation",))
    args = parser.parse_args(argv)
    if args.operation == "infer" and args.authorize is None:
        parser.error("infer requires --authorize final-evaluation")
    repo = Path.cwd()
    config_path = repo / "configs/pneumonia.yaml"
    config = load_config(config_path)
    stage = Path(config.output) / "final_evaluation"
    proof = read_json(stage / "preflight.json")
    if (
        not proof["verified"]
        or proof["configuration"]["sha256"] != file_hashes(config_path)["sha256"]
    ):
        raise ValueError("Final evaluation requires a current approved preflight")
    if args.operation == "infer":
        infer(repo, config_path, stage, proof)
    if args.operation == "verify-review":
        from bioai_rf.phase_i_analysis import make_tables

        with TemporaryDirectory(prefix="bioai-final-review-") as temp:
            directory = Path(temp)
            result = verify_study(
                repo, proof, directory / "verification.json", check_checkpoints=False
            )
            make_tables(directory, result)
            for generated in directory.glob("*.csv"):
                if generated.read_text(encoding="utf-8") != (
                    repo / "results/phase_i" / generated.name
                ).read_text(encoding="utf-8"):
                    raise ValueError(f"Independent review comparison differs for {generated.name}")
        print(
            f"Reproduced {result['predictions']:,} predictions, {result['model_conditions']} model-conditions and eight comparison tables without images or checkpoint binaries"
        )
        return
    result = verify_study(repo, proof, stage / "metric_verification.json")
    print(
        f"Verified {result['predictions']:,} predictions in {result['model_conditions']} model-conditions"
    )


if __name__ == "__main__":
    main()
