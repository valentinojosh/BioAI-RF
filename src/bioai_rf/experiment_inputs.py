"""Portable experiment plans and verified workspace-local research inputs."""

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from bioai_rf.artifacts import atomic_path, exclusive, file_hashes, timestamp, write_json
from bioai_rf.augmentation import WHEEL_SHA256, OfficialGaussian
from bioai_rf.config import SEEDS, STRATEGIES, ExperimentConfig, load_config
from bioai_rf.datasets.acquisition import CLEAN, CORRUPTED, acquire, provenance
from bioai_rf.datasets.correction import CorrectedPneumoniaAdapter, make_correction
from bioai_rf.datasets.pneumonia import PneumoniaAdapter
from bioai_rf.research_control import read_json

DATASETS = {"pneumoniamnist": CorrectedPneumoniaAdapter}
WHEEL_NAME = "medmnistc-0.1.0-py3-none-any.whl"
ARCHIVES = {
    CLEAN.filename: "2a6faaca43872b4bcf4154a79625631ab29683b41e265ab7936d0513351fe591",
    CORRUPTED.filename: "d52bb3ff747c81ed8973afb6fcd40ff4e6411c4ab0cc46b563448d95ec94931f",
}


def confined(root: Path, *parts: str) -> Path:
    base = root.resolve()
    path = base.joinpath(*parts)
    if path.resolve() != path or not path.is_relative_to(base):
        raise ValueError(f"Path escapes or redirects the workspace: {path}")
    return path


def outside_historical_outputs(path: Path) -> Path:
    resolved = path.resolve()
    if any(
        node.parent.name.lower() == "outputs" and node.name.lower() in ("robustness_v2", "legacy")
        for node in (resolved, *resolved.parents)
    ):
        raise ValueError(
            "Choose a workspace or destination outside the historical output namespace"
        )
    return resolved


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def workspace_config(config: ExperimentConfig, workspace: Path, output: Path) -> ExperimentConfig:
    return replace(
        config,
        output=str(output),
        dataset=replace(
            config.dataset,
            path=str(confined(workspace, "data")),
            manifest=str(confined(workspace, "data", "manifests", "pneumonia-corrected.json")),
        ),
        augmentation=replace(
            config.augmentation, wheel=str(confined(workspace, "data", "providers", WHEEL_NAME))
        ),
    )


@dataclass(frozen=True)
class ExperimentPlan:
    profile: str
    strategies: tuple[str, ...]
    seeds: tuple[int, ...]
    comparison: str
    artifact_policy: str = "portable-review"

    def validate(self) -> None:
        if self.profile not in ("full", "smoke") or self.artifact_policy != "portable-review":
            raise ValueError("Unsupported experiment profile or artifact policy")
        if (
            not self.strategies
            or len(set(self.strategies)) != len(self.strategies)
            or any(name not in STRATEGIES for name in self.strategies)
        ):
            raise ValueError("Select distinct supported training strategies")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int or seed not in SEEDS for seed in self.seeds)
        ):
            raise ValueError("Select distinct supported seeds")
        if self.profile == "smoke" and self.seeds != (42,):
            raise ValueError("The bounded smoke profile supports seed 42")
        if self.comparison not in ("matched", "none") or (
            self.comparison == "matched" and set(self.strategies) != set(STRATEGIES)
        ):
            raise ValueError("Matched comparison requires both supported strategies")

    @classmethod
    def load(cls, path: Path, *, smoke: bool) -> tuple["ExperimentPlan", Path]:
        record = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or set(record)
            != {
                "schema_version",
                "base_configuration",
                "strategies",
                "seeds",
                "comparison",
                "artifact_policy",
            }
            or record["schema_version"] != 1
        ):
            raise ValueError("Experiment plan must use the supported schema and fields")
        if (
            not isinstance(record["strategies"], list)
            or not isinstance(record["seeds"], list)
            or not all(isinstance(name, str) for name in record["strategies"])
            or not isinstance(record["base_configuration"], str)
        ):
            raise ValueError("Invalid experiment matrix or base configuration path")
        base = confined(path.parent, record["base_configuration"])
        plan = cls(
            "full",
            tuple(record["strategies"]),
            tuple(record["seeds"]),
            record["comparison"],
            record["artifact_policy"],
        )
        plan.validate()
        if smoke:
            plan = replace(plan, profile="smoke", seeds=(42,))
        return plan, base

    def identities(self, experiment_id: str) -> list[dict]:
        return [
            {
                "strategy": strategy,
                "seed": seed,
                "run_id": f"{experiment_id}-{strategy}-{seed}",
                "starting_epoch": 1,
            }
            for seed in self.seeds
            for strategy in self.strategies
        ]


def source_fingerprint() -> str:
    package = Path(__file__).parent
    return digest(
        {
            file.relative_to(package).as_posix(): hashlib.sha256(
                file.read_text(encoding="utf-8").encode()
            ).hexdigest()
            for file in sorted(package.rglob("*.py"))
        }
    )


def _copy_verified(source: Path, target: Path, expected_sha: str) -> None:
    with atomic_path(target) as temporary:
        shutil.copyfile(source, temporary)
        if file_hashes(temporary)["sha256"] != expected_sha:
            raise ValueError(f"Cached input has the wrong SHA-256: {source.name}")


def prepare(config_path: Path, workspace: Path, *, cache: Path | None, offline: bool) -> Path:
    workspace = outside_historical_outputs(workspace)
    config = workspace_config(load_config(config_path), workspace, confined(workspace, "outputs"))
    data = Path(config.dataset.path)
    wheel = Path(config.augmentation.wheel)
    marker = confined(data, "prepared.json")
    with exclusive(confined(data, ".prepare.lock")):
        for release in (CLEAN, CORRUPTED):
            path = confined(data, release.filename)
            if not path.exists():
                source = cache / release.filename if cache else None
                if source and source.is_file():
                    _copy_verified(source, path, ARCHIVES[release.filename])
                elif offline:
                    raise ValueError(
                        f"Missing {release.filename}; supply a verified cache or enable acquisition"
                    )
                else:
                    acquire(release, data)
            if provenance(release, data)["sha256"] != ARCHIVES[release.filename]:
                raise ValueError(f"Archive SHA-256 mismatch: {release.filename}")
        if not wheel.exists():
            cached = cache / "providers" / WHEEL_NAME if cache else None
            if cached and cached.is_file():
                _copy_verified(cached, wheel, WHEEL_SHA256)
            elif offline:
                raise ValueError(
                    f"Missing {WHEEL_NAME}; supply the official wheel in the cache's providers directory"
                )
            else:
                with TemporaryDirectory(prefix="provider-", dir=data) as temporary:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "--isolated",
                            "download",
                            "--only-binary=:all:",
                            "--no-deps",
                            "--index-url",
                            "https://pypi.org/simple",
                            "--dest",
                            temporary,
                            "medmnistc==0.1.0",
                        ],
                        check=True,
                    )
                    _copy_verified(Path(temporary) / WHEEL_NAME, wheel, WHEEL_SHA256)
        provider = OfficialGaussian(config.augmentation)
        manifest_path = Path(config.dataset.manifest)
        with TemporaryDirectory(prefix="correction-", dir=data) as temporary:
            draft = Path(temporary) / manifest_path.name
            audit = make_correction(
                PneumoniaAdapter(config.dataset), draft, Path(temporary) / "audit.json"
            )
            approved = config.dataset.manifest_sha256
            if (
                audit["corrected_manifest_sha256"] != approved
                or not audit["correction"]["approved_by_policy"]
                or manifest_path.exists()
                and file_hashes(manifest_path)["sha256"] != approved
            ):
                raise ValueError("Dataset correction differs from the approved protocol")
            if not manifest_path.exists():
                _copy_verified(draft, manifest_path, approved)
        corrected = CorrectedPneumoniaAdapter(config.dataset).validate(include_corruptions=False)
        write_json(confined(data, "dataset_audit.json"), audit)
        write_json(
            marker,
            {
                "schema_version": 1,
                "prepared_at": timestamp(),
                "dataset": config.dataset.name,
                "archives": audit["release_validation"]["files"],
                "manifest_sha256": approved,
                "provider": provider.provenance(),
                "provider_sha256": WHEEL_SHA256,
                "development_splits": corrected["splits"],
                "normalization": corrected["normalization"],
                "network_acquisition_enabled": not offline,
            },
        )
    return marker


def prepared_data(config: ExperimentConfig) -> dict:
    root = Path(config.dataset.path)
    path = confined(root, "prepared.json")
    if not path.is_file():
        raise ValueError("Prepared dataset record is missing; run 'data prepare'")
    record = read_json(path)
    if (
        record.get("schema_version") != 1
        or record.get("dataset") != config.dataset.name
        or file_hashes(Path(config.dataset.manifest))["sha256"] != config.dataset.manifest_sha256
        or record.get("manifest_sha256") != config.dataset.manifest_sha256
        or record.get("provider_sha256") != WHEEL_SHA256
        or OfficialGaussian(config.augmentation).provenance() != record.get("provider")
        or {item["filename"]: item["sha256"] for item in record["archives"]} != ARCHIVES
        or any(
            provenance(release, root)["sha256"] != ARCHIVES[release.filename]
            for release in (CLEAN, CORRUPTED)
        )
    ):
        raise ValueError("Prepared inputs are missing or have changed")
    correction = read_json(Path(config.dataset.manifest))
    if record.get("normalization") != correction["normalization"] or any(
        record["development_splits"][name]["n"] != correction["corrected"][name]["n"]
        or record["development_splits"][name]["class_counts"]
        != correction["corrected"][name]["class_counts"]
        for name in ("train", "val")
    ):
        raise ValueError("Prepared development evidence differs from the corrected manifest")
    return {
        key: record[key]
        for key in (
            "dataset",
            "archives",
            "manifest_sha256",
            "provider",
            "provider_sha256",
            "development_splits",
            "normalization",
        )
    }
