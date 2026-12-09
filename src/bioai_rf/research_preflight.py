"""Read-only checks of the approved inputs to definitive training."""

import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from bioai_rf.artifacts import file_hashes, timestamp
from bioai_rf.augmentation import WHEEL_SHA256, OfficialGaussian
from bioai_rf.config import ExperimentConfig, load_config
from bioai_rf.datasets.correction import CorrectedPneumoniaAdapter
from bioai_rf.datasets.pneumonia import PneumoniaAdapter
from bioai_rf.preliminary import read_json, verify_checkpoints
from bioai_rf.runtime import environment

APPROVED_MANIFEST_SHA256 = "9a546d43944e15e80c8bd776b6ec181b64d4cbcf002d2fa1ea67fdf85b71cc67"
APPROVED_INITIAL_MODEL_SHA256 = "3d24d82422ab9dff02828f83f18f7dbeb2feb74073c4359957d35a4681cdb2b4"
APPROVED_NORMALIZATION = {
    "method": "global grayscale uint8/255 population moments",
    "samples": 4708,
    "pixels": 236228608,
    "mean": 0.5716588786607198,
    "std": 0.17703843274500217,
}
APPROVED_ARCHIVES = {
    "pneumoniamnist_224.npz": "2a6faaca43872b4bcf4154a79625631ab29683b41e265ab7936d0513351fe591",
    "pneumoniamnist.zip": "d52bb3ff747c81ed8973afb6fcd40ff4e6411c4ab0cc46b563448d95ec94931f",
}
APPROVED_PRELIMINARY = {
    "clean": {
        "run_id": "20261207T075900Z-clean-42-68779958",
        "latest_sha256": "f4bf3868cf762ccfa61e2a36798fbdadba7d65f6ea81dba958b94dfeff889515",
        "best_sha256": "15656f4c75fdd8ab2d5803c84971bb9dd91de61e4e1239fefba207d4673e28c2",
        "updates": 1479,
    },
    "corruption_augmented": {
        "run_id": "20261207T075954Z-corruption_augmented-42-4939cf69",
        "latest_sha256": "539520acd0a56340a80734cead1ce8ebc3d6303fe7532961c016e6be91bfc5e1",
        "best_sha256": "8f9055adc56cee529dee7200ba7e30764f32e7213566c5a56704e49d7a803cb6",
        "updates": 1478,
    },
}

APPROVED_TEST_PROTOCOL = {
    "calibration": {
        "bins": 15,
        "high_confidence": 0.9,
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 903,
    },
    "corruptions": ["gaussian_noise", "gaussian_blur", "contrast_down"],
    "severities": [1, 2, 3, 4, 5],
}
WHEEL_NAME = "medmnistc-0.1.0-py3-none-any.whl"
OUTPUT_DIR = Path("outputs/robustness_v2")
CONFIG_PATH = Path("configs/pneumonia.yaml")
MANIFEST_PATH = Path("data/manifests/pneumonia-corrected.json")
WHEEL_PATH = Path("data/providers") / WHEEL_NAME
APPROVED_TRAINING = {
    "seed": 42,
    "batch_size": 32,
    "workers": 0,
    "pin_memory": True,
    "device": "cuda",
    "mixed_precision": True,
    "deterministic": False,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "scheduler_patience": 4,
    "scheduler_factor": 0.5,
    "minimum_lr": 0.000001,
    "minimum_epochs": 30,
    "early_stopping_patience": 15,
    "improvement_tolerance": 0.0001,
}


def _test_protocol(config: ExperimentConfig) -> dict:
    return {
        "calibration": asdict(config.calibration),
        "corruptions": list(config.dataset.corruptions),
        "severities": list(config.dataset.severities),
    }


def configuration_identity(repo: Path, config: ExperimentConfig, config_path: Path) -> dict:
    """Check the approved training method and obtain portable restart fingerprints."""
    if (repo / CONFIG_PATH).resolve() != config_path.resolve():
        raise ValueError(f"Definitive training requires the approved {CONFIG_PATH.as_posix()}")
    paths = (
        (Path(config.output), OUTPUT_DIR),
        (Path(config.dataset.path), Path("data")),
        (Path(config.dataset.manifest), MANIFEST_PATH),
        (Path(config.augmentation.wheel), WHEEL_PATH),
    )
    if any(path.resolve() != (repo / expected).resolve() for path, expected in paths):
        raise ValueError(
            "The definitive configuration points outside its approved local data paths"
        )
    expected = {
        "dataset": "pneumoniamnist",
        "resolution": 224,
        "model": {"architecture": "resnet18", "initialization": "random", "classes": 2},
        "training": APPROVED_TRAINING,
        "smoke": False,
        "protocol": "robustness_v2",
        "strategy": "clean",
        "correction_manifest_sha256": APPROVED_MANIFEST_SHA256,
        "augmentation": {
            "provider": "medmnistc",
            "version": "0.1.0",
            "categories": ["original", "gaussian_noise", "gaussian_blur"],
            "original_probability": 0.5,
            "noise_probability": 0.25,
            "blur_probability": 0.25,
            "severity_sampling": "uniform_discrete_1_to_5",
        },
    }
    signature = config.training_signature("full")
    for name in expected:
        if signature.get(name) != expected[name]:
            raise ValueError(f"Approved research configuration differs in {name}")
    if config.profiles.full_epochs != 100 or config.profiles.preliminary_epochs != 10:
        raise ValueError("Definitive training requires the approved 10/100 epoch targets")
    if _test_protocol(config) != APPROVED_TEST_PROTOCOL:
        raise ValueError("The approved future evaluation configuration changed")
    if load_config(config_path) != config:
        raise ValueError("Resolved configuration does not match the YAML on disk")

    resolved = config.resolved()
    resolved["output"] = OUTPUT_DIR.as_posix()
    resolved["dataset"].update(path="data", manifest=MANIFEST_PATH.as_posix())
    resolved["augmentation"]["wheel"] = WHEEL_PATH.as_posix()
    digest = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "path": CONFIG_PATH.as_posix(),
        "sha256": file_hashes(config_path)["sha256"],
        "resolved_sha256": digest,
        "training_signature": signature,
    }


def checkpoint_fingerprints(repo: Path) -> dict[str, dict]:
    """Hash the fixed preliminary binaries before any deserialization."""
    fingerprints = {}
    for strategy, approved in APPROVED_PRELIMINARY.items():
        run_id = approved["run_id"]
        run = OUTPUT_DIR / "preliminary" / run_id
        record = {"run_id": run_id, "run_dir": run.as_posix()}
        for role in ("latest", "best"):
            path = run / "checkpoints" / f"{role}.pt"
            actual = repo / path
            if not actual.is_file():
                raise ValueError(f"Missing approved preliminary checkpoint: {path.as_posix()}")
            digest = file_hashes(actual)["sha256"]
            if digest != approved[f"{role}_sha256"]:
                raise ValueError(
                    f"Approved preliminary {strategy} {role} SHA-256 mismatch: "
                    f"expected {approved[f'{role}_sha256']}, observed {digest}"
                )
            record.update(
                {
                    f"{role}_path": path.as_posix(),
                    f"{role}_sha256": digest,
                    f"{role}_bytes": actual.stat().st_size,
                }
            )
        fingerprints[strategy] = record
    return fingerprints


def verify_preliminary(repo: Path, config: ExperimentConfig) -> dict[str, dict]:
    """Verify the exact seed-42 source histories without modifying their evidence."""
    records = checkpoint_fingerprints(repo)
    orders = {}
    for strategy, record in records.items():
        run = repo / record["run_dir"]
        metadata = read_json(run / "metadata.json")
        status = read_json(run / "training_status.json")
        wheel = WHEEL_SHA256 if strategy == "corruption_augmented" else None
        expected = {
            "protocol": "robustness_v2",
            "profile": "preliminary",
            "strategy": strategy,
            "seed": 42,
            "model_initialization": "random",
            "initial_model_sha256": APPROVED_INITIAL_MODEL_SHA256,
            "correction_manifest_sha256": APPROVED_MANIFEST_SHA256,
            "normalization": APPROVED_NORMALIZATION,
            "dataset_sha256": APPROVED_ARCHIVES["pneumoniamnist_224.npz"],
            "test_protocol": APPROVED_TEST_PROTOCOL,
            "augmentation_wheel_sha256": wheel,
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected preliminary metadata for {run.name}")
        if (
            status.get("status") != "epoch_target"
            or status.get("completed_epochs") != 10
            or (run / "freeze.json").exists()
            or (run / "evaluation").exists()
        ):
            raise ValueError(f"Expected ten completed preliminary epochs for {run.name}")
        with (run / "training_history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        if [int(row["epoch"]) for row in history] != list(range(1, 11)):
            raise ValueError(f"Invalid preliminary epoch history for {run.name}")
        if any(
            tuple(
                int(row[key])
                for key in (
                    "train_samples",
                    "validation_samples",
                    "train_batches",
                    "validation_batches",
                )
            )
            != (4708, 516, 148, 17)
            for row in history
        ):
            raise ValueError(f"Unexpected development workload for {run.name}")
        verified = verify_checkpoints(
            config, run, metadata, history, read_json(run / "augmentation.json")
        )
        if (
            verified["optimizer_steps_per_parameter"] != APPROVED_PRELIMINARY[strategy]["updates"]
            or verified["latest_sha256"] != record["latest_sha256"]
            or verified["best"]["checkpoint_sha256"] != record["best_sha256"]
            or verified["best"]["epoch"] != status["best_epoch"]
            or verified["best"]["validation_loss"] != status["best_val_loss"]
        ):
            raise ValueError(f"Unexpected preliminary continuity state for {run.name}")
        orders[strategy] = [row["sample_order_sha256"] for row in history]
        record.update({**verified, "starts_at_epoch": 11})
    if orders["clean"] != orders["corruption_augmented"]:
        raise ValueError("The two approved preliminary sample order histories differ")
    return records


def verify_dataset(config: ExperimentConfig) -> dict:
    """Check contents and index alignment while keeping the approved manifest untouched."""
    adapter = CorrectedPneumoniaAdapter(config.dataset)
    audit = adapter.validate(include_corruptions=True)
    if {row["filename"]: row["sha256"] for row in audit["files"]} != APPROVED_ARCHIVES:
        raise ValueError("Approved official archive identity changed")
    if audit["normalization"] != APPROVED_NORMALIZATION:
        raise ValueError("Approved development normalization changed")
    if any(audit["exact_pixel_overlap"].values()):
        raise ValueError("Exact overlap exists among the corrected partitions")
    expected = {"train": (4708, [1214, 3494]), "val": (516, [135, 381]), "test": (624, [234, 390])}
    observed = {name: (row["n"], row["class_counts"]) for name, row in audit["splits"].items()}
    if observed != expected:
        raise ValueError("The approved corrected counts or class distributions changed")
    original = PneumoniaAdapter(config.dataset)
    for name in expected:
        indices = adapter.original_indices(name)
        source, corrected = original.split(name), adapter.split(name)
        selection = slice(None) if indices == list(range(len(source))) else indices
        if not (
            np.array_equal(source.images[selection], corrected.images)
            and np.array_equal(source.labels[selection], corrected.labels)
        ):
            raise ValueError(f"Corrected original index or label alignment changed for {name}")
    audit["original_index_and_label_alignment"] = True
    audit["loader_plans"] = {
        name: {
            "samples": count,
            "batches": (count + config.training.batch_size - 1) // config.training.batch_size,
            "last_batch": count % config.training.batch_size or config.training.batch_size,
        }
        for name, (count, _) in expected.items()
        if name != "test"
    }
    return audit


def verify_provider(repo: Path, config: ExperimentConfig) -> dict:
    provider = OfficialGaussian(config.augmentation)
    provenance = provider.provenance()
    parameters = {
        "gaussian_noise": [0.04, 0.05, 0.06, 0.07, 0.08],
        "gaussian_blur": [3, 5, 7, 9, 11],
    }
    if provenance["benchmark_parameters"] != parameters:
        raise ValueError("The official Gaussian severity parameters changed")
    image = np.random.default_rng(42).integers(0, 256, (224, 224, 1), dtype=np.uint8)
    source = image.copy()
    methods = provider.bind(np.random.RandomState(42))
    for name in parameters:
        for severity in range(1, 6):
            augmented = provider.apply(methods, image, name, severity)
            if augmented.shape != source.shape or np.array_equal(augmented, source):
                raise ValueError(f"Official {name} severity {severity} did not transform the probe")
    if not np.array_equal(image, source):
        raise ValueError("The official augmentation probe unexpectedly mutated its source")
    return {
        **provenance,
        "path": Path(config.augmentation.wheel).resolve().relative_to(repo).as_posix(),
        "synthetic_probes": 10,
        "withheld_corruption": "contrast_down",
    }


def process_guard(output_root: Path, research_root: Path | None = None) -> dict:
    """Fail on active or unverified training locks, without touching any process or lock."""
    namespaces = {output_root / name for name in ("smoke", "preliminary", "research")}
    if research_root is not None:
        namespaces.add(research_root)
    locks = [output_root / ".gpu-training.lock"]
    for namespace in sorted(namespaces):
        locks.extend(sorted(namespace.glob("*/.training.lock")))
    for path in locks:
        if path.exists():
            identity = path.read_text(encoding="utf-8").strip()
            raise ValueError(
                f"Existing GPU training lock {path} ({identity or 'unverified process'}). "
                "Allow the owning training process to exit before continuing. "
                "If it is confirmed stale, follow the documented lock recovery procedure."
            )
    # Supplemental legacy-process check. Existing and newly launched Trainer processes
    # acquire file locks before GPU training even when Windows restricts CIM access.
    powershell = shutil.which("powershell.exe")
    if not powershell:
        return {"training_locks": "clear", "command_line_scan": "Windows PowerShell unavailable"}
    query = (
        '$ErrorActionPreference = "Stop"; '
        "Get-CimInstance Win32_Process -Filter "
        """\"Name LIKE 'python%' OR Name = 'bioai-rf.exe'\" """
        "| Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"
    )
    try:
        scan = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
        entries = json.loads(scan.stdout) if scan.stdout.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"training_locks": "clear", "command_line_scan": "local Windows CIM unavailable"}
    if isinstance(entries, dict):
        entries = [entries]
    pattern = r'(?:\s-m\s+"?bioai_rf"?\s+"?train"?(?=\s|$)|bioai-rf\.exe"?\s+"?train"?(?=\s|$))'
    ids = [
        row["ProcessId"]
        for row in entries
        if re.search(pattern, row.get("CommandLine") or "", re.IGNORECASE)
    ]
    if ids:
        raise ValueError(f"Another BioAI-RF training process is active. Windows PID(s): {ids}")
    return {"training_locks": "clear", "command_line_scan": "no matching process"}


def runtime_preflight(repo: Path, output_root: Path, checkpoints: dict[str, dict]) -> dict:
    if platform.system() != "Windows":
        raise ValueError("The definitive local launcher requires native Windows")
    expected_python = (repo / ".venv/Scripts/python.exe").resolve()
    if not expected_python.is_file() or Path(sys.executable).resolve() != expected_python:
        raise ValueError("Use the approved repository .venv Python for definitive training")
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=60
    )
    if packages.returncode:
        raise ValueError(
            f"Dependency consistency check failed: {packages.stdout or packages.stderr}"
        )
    info = environment(probe=True)
    if not info["cuda_available"] or "RTX 3070" not in (info["device"] or ""):
        raise ValueError("The approved RTX 3070 CUDA device is unavailable")
    latest = max(row["latest_bytes"] for row in checkpoints.values())
    best = max(row["best_bytes"] for row in checkpoints.values())
    # The selected epoch copy and best.pt coexist, plus temporary atomic writes.
    persisted = 6 * (latest + 2 * best)
    temporary = latest + 2 * best
    logs_and_reports = 128 * 1024**2
    required = persisted + temporary + logs_and_reports
    existing_parent = next(path for path in (output_root, *output_root.parents) if path.exists())
    free = shutil.disk_usage(existing_parent).free
    if free < required:
        raise ValueError(
            f"Research storage has {free:,} bytes free. "
            f"Allow at least {required:,} bytes for checkpoints, atomic writes, logs and reports."
        )
    return {
        "environment": info,
        "pip_check": packages.stdout.strip(),
        "disk": {
            "free_bytes": free,
            "required_free_bytes": required,
            "six_checkpoint_sets_bytes": persisted,
            "temporary_writes_bytes": temporary,
            "logs_and_reports_bytes": logs_and_reports,
            "sufficient": True,
        },
    }


def run_preflight(
    repo: Path, config: ExperimentConfig, config_path: Path, *, research_root: Path | None = None
) -> dict:
    """Verify definitive inputs in place without starting a training or inference workload."""
    repo = repo.resolve()
    configuration = configuration_identity(repo, config, config_path)
    guard = process_guard(Path(config.output), research_root)
    preliminary = verify_preliminary(repo, config)
    return {
        "verified_at": timestamp(),
        "protocol": config.protocol,
        "configuration": configuration,
        "correction_manifest_sha256": APPROVED_MANIFEST_SHA256,
        "preliminary": preliminary,
        "normalization": APPROVED_NORMALIZATION,
        "process_guard": guard,
        **runtime_preflight(repo, Path(config.output), preliminary),
        "dataset": verify_dataset(config),
        "augmentation_provider": verify_provider(repo, config),
        "training_started": False,
        "final_test_inference_performed": False,
    }
