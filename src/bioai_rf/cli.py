"""Command-line workflow for acquisition, training, evaluation and reporting."""

import argparse
import json
import logging
import pickle
from pathlib import Path
from zipfile import BadZipFile

import yaml

from bioai_rf.artifacts import write_json
from bioai_rf.config import SEEDS, STRATEGIES, load_config
from bioai_rf.datasets.correction import CorrectedPneumoniaAdapter, make_correction
from bioai_rf.datasets.pneumonia import PneumoniaAdapter

DEFAULT_CONFIG = Path("configs/pneumonia.yaml")
PROFILES = ("smoke", "preliminary", "full")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="bioai-rf", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    settings = argparse.ArgumentParser(add_help=False)
    settings.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="experiment YAML")
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=("cuda", "cpu"), help="override the configured device")
    strategy = argparse.ArgumentParser(add_help=False)
    strategy.add_argument("--strategy", choices=STRATEGIES, help="controlled training strategy")
    strategy.add_argument("--seed", type=int, choices=SEEDS, help="predetermined experiment seed")

    doctor = commands.add_parser("doctor", help="inspect dependencies and run a CUDA computation")
    doctor.add_argument("--require-cuda", action="store_true", help="fail when CUDA is unavailable")
    doctor.add_argument("--output", type=Path, help="save diagnostics as JSON")

    data = commands.add_parser("data", help="download or validate official datasets")
    operations = data.add_subparsers(dest="operation", required=True)
    operations.add_parser("download", parents=[settings], help="acquire both official archives")
    prepare = operations.add_parser(
        "prepare", parents=[settings], help="prepare a verified workspace from official inputs"
    )
    prepare.add_argument("--workspace", type=Path, default=Path.cwd())
    prepare.add_argument(
        "--cache", type=Path, help="directory containing verified archives and providers"
    )
    prepare.add_argument("--offline", action="store_true", help="require local inputs")
    validate = operations.add_parser(
        "validate", parents=[settings], help="validate published arrays"
    )
    validate.add_argument("--clean-only", action="store_true", help="validate train and validation")
    operations.add_parser(
        "audit", parents=[settings], help="audit originals and write correction manifest"
    )

    train = commands.add_parser(
        "train", parents=[settings, device, strategy], help="train the selected controlled strategy"
    )
    train.add_argument("--profile", choices=PROFILES, required=True)
    train.add_argument("--resume", type=Path, help="the same run's checkpoints/latest.pt")
    train.add_argument("--run-id", help=argparse.SUPPRESS)
    train.add_argument("--experiment-id", help=argparse.SUPPRESS)
    train.add_argument("--expected-resume-sha256", help=argparse.SUPPRESS)
    train.add_argument("--expected-config-sha256", help=argparse.SUPPRESS)
    train.add_argument(
        "--budget-seconds", type=int, help="preliminary wall-time limit checked between epochs"
    )
    train.add_argument(
        "--smoke-epochs", type=int, choices=(1, 2), help="total target for smoke only"
    )
    train.add_argument(
        "--authorize",
        choices=("preliminary", "research"),
        help="acknowledge separate owner approval for this training stage",
    )

    evaluate = commands.add_parser(
        "evaluate", parents=[settings, device, strategy], help="evaluate a frozen research run"
    )
    evaluate.add_argument(
        "--checkpoint", type=Path, required=True, help="frozen checkpoints/best.pt"
    )
    evaluate.add_argument("--authorize", choices=("final-evaluation",), required=True)
    evaluate.add_argument(
        "--experiment-id", help="bind evaluation to a verified experiment preflight"
    )

    report = commands.add_parser("report", help="generate figures and a Markdown research report")
    report.add_argument("--run-dir", type=Path, required=True)

    commands.add_parser(
        "verify-augmentation",
        parents=[settings],
        help="exercise both Gaussian methods on training images",
    )
    commands.add_parser(
        "verify-loaders",
        parents=[settings],
        help="verify complete loader plans with one batch and no training",
    )
    smoke = commands.add_parser(
        "compare-smoke", parents=[settings], help="compare two seed-42 smoke runs"
    )
    smoke.add_argument("--clean", type=Path, required=True)
    smoke.add_argument("--augmented", type=Path, required=True)
    preliminary = commands.add_parser(
        "compare-preliminary",
        parents=[settings],
        help="verify checkpoints and compare clean-validation training runs",
    )
    preliminary.add_argument("--clean", type=Path, required=True)
    preliminary.add_argument("--augmented", type=Path)
    compare = commands.add_parser(
        "compare-research", parents=[settings], help="aggregate six completed research runs"
    )
    compare.add_argument("--run-dir", type=Path, action="append", required=True)
    experiment_parser(commands)
    return root


def experiment_parser(commands) -> None:
    command = commands.add_parser(
        "experiment", help="create and run a workspace-isolated experiment"
    )
    operations = command.add_subparsers(dest="operation", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workspace", type=Path, default=Path.cwd())
    managed = argparse.ArgumentParser(add_help=False, parents=[common])
    managed.add_argument("--id", required=True, help="experiment ID returned by create")
    create = operations.add_parser(
        "create", parents=[common], help="verify inputs and save a fresh run plan"
    )
    create.add_argument("--plan", type=Path, default=Path("configs/phase_i_plan.yaml"))
    create.add_argument("--id", help="optional stable experiment identity")
    create.add_argument("--device", choices=("cpu", "cuda"))
    create.add_argument("--smoke", action="store_true", help="bounded development-only profile")
    for name in ("train", "resume"):
        sub = operations.add_parser(
            name, parents=[managed], help=f"{name.capitalize()} sequential model training"
        )
        sub.add_argument("--execute", action="store_true", required=True)
        if name == "train":
            sub.add_argument(
                "--pause-after-one",
                action="store_true",
                help="pause the two-epoch smoke plan after saving epoch one",
            )
        else:
            sub.add_argument("--retry", help="explicit failed run ID to recover after inspection")
    status = operations.add_parser(
        "status", parents=[managed], help="inspect persisted work and run identities"
    )
    status.add_argument("--json", action="store_true")
    evaluate = operations.add_parser(
        "evaluate",
        parents=[managed],
        help="verify and evaluate this experiment's frozen checkpoints",
    )
    evaluate.add_argument("--authorize", choices=("final-evaluation",), required=True)
    operations.add_parser("verify", parents=[managed], help="read-only integrity verification")
    operations.add_parser(
        "report", parents=[managed], help="build training and available evaluation reports"
    )
    export = operations.add_parser(
        "export", parents=[managed], help="create a portable experiment evidence ZIP"
    )
    export.add_argument("--destination", type=Path, required=True)


def execute_experiment(args) -> None:
    from uuid import uuid4

    from bioai_rf.experiment_inputs import ExperimentPlan
    from bioai_rf.experiments import Experiment

    service = Experiment(args.workspace, args.id or f"experiment-{uuid4().hex[:12]}")
    if args.operation == "create":
        plan, base = ExperimentPlan.load(args.plan.resolve(), smoke=args.smoke)
        service.create(plan, base, device=args.device)
        print(service.id)
    elif args.operation in ("train", "resume"):
        result = service.train(
            resume=args.operation == "resume",
            retry=getattr(args, "retry", None),
            pause_after_one=getattr(args, "pause_after_one", False),
        )
        print(f"{service.id} {result['training_status']}")
    elif args.operation == "status":
        result, _, _ = service.read()
        if args.json:
            print(json.dumps(result, indent=2))
            return
        print(
            f"{service.id} training={result['training_status']} evaluation={result['evaluation_status']}"
        )
        for row in result["runs"]:
            checkpoint = row["checkpoint"]
            print(
                f"{row['run_id']} {row['status']} epoch {checkpoint['epoch'] if checkpoint else 0}/{result['target_epochs']}"
            )
            if row.get("error"):
                print(f"  {row['error']}")
    else:
        from bioai_rf.experiment_results import (
            evaluate_experiment,
            export_experiment,
            report_experiment,
            verify_experiment,
        )

        if args.operation == "evaluate":
            print(evaluate_experiment(service))
        elif args.operation == "verify":
            print(json.dumps(verify_experiment(service), indent=2))
        elif args.operation == "report":
            print(report_experiment(service))
        else:
            print(export_experiment(service, args.destination))


def validate_data(adapter: PneumoniaAdapter, destination: Path, *, clean_only: bool) -> None:
    label = "training_dataset" if clean_only else "dataset_validation"
    report = destination / f"{label}.json"
    write_json(report, adapter.validate(include_corruptions=not clean_only))
    print(f"Validation written to {report}", flush=True)


def execute(args: argparse.Namespace) -> None:
    if args.command == "experiment":
        execute_experiment(args)
        return
    if args.command == "data" and args.operation == "prepare":
        from bioai_rf.experiment_inputs import prepare

        print(
            prepare(args.config.resolve(), args.workspace, cache=args.cache, offline=args.offline)
        )
        return
    if args.command == "doctor":
        from bioai_rf.runtime import environment

        result = environment(probe=True)
        print(json.dumps(result, indent=2))
        if args.output:
            write_json(args.output, result)
        if args.require_cuda and not result["cuda_available"]:
            raise ValueError("CUDA is unavailable in the current PyTorch environment")
        return
    if args.command == "report":
        from bioai_rf.reporting import generate_report

        print(generate_report(args.run_dir.resolve()))
        return

    if args.command == "train":
        required = {"preliminary": "preliminary", "full": "research"}.get(args.profile)
        if args.authorize != required:
            raise ValueError(
                f"The {args.profile} stage requires the matching explicit authorization"
            )
    if args.command == "train" and args.expected_config_sha256:
        from bioai_rf.artifacts import file_hashes

        if file_hashes(args.config)["sha256"] != args.expected_config_sha256:
            raise ValueError("Configuration differs from the approved launcher hash")
    config = load_config(
        args.config,
        device=getattr(args, "device", None),
        strategy=getattr(args, "strategy", None),
        seed=getattr(args, "seed", None),
    )
    output = Path(config.output) / "verification"
    if args.command == "data":
        adapter = PneumoniaAdapter(config.dataset)
        if args.operation == "download":
            print(json.dumps(adapter.acquire(), indent=2))
        elif args.operation == "audit":
            from bioai_rf.verification import audit_markdown

            audit = make_correction(
                adapter, Path(config.dataset.manifest), output / "dataset_audit.json"
            )
            audit_markdown(audit, output / "dataset_audit.md")
            if audit["corrected_manifest_sha256"] != config.dataset.manifest_sha256:
                raise ValueError("Rebuilt correction requires approval in the active configuration")
            if not audit["correction"]["approved_by_policy"]:
                raise ValueError("Dataset audit has unresolved integrity failures")
            print(output / "dataset_audit.json")
        else:
            validate_data(adapter, output, clean_only=args.clean_only)
        return
    if args.command == "compare-smoke":
        from bioai_rf.verification import compare_smoke

        compare_smoke(args.clean, args.augmented, output / "smoke_comparison.json")
        print(output / "smoke_comparison.json")
        return
    if args.command == "compare-preliminary":
        from bioai_rf.preliminary import preliminary_review

        print(preliminary_review(config, args.clean, args.augmented))
        return
    if args.command == "compare-research":
        from bioai_rf.comparison import compare_research

        print(compare_research(config, args.run_dir))
        return
    adapter = CorrectedPneumoniaAdapter(config.dataset)
    if args.command in ("verify-augmentation", "verify-loaders"):
        from bioai_rf.verification import verify_augmentation, verify_loaders

        if args.command == "verify-augmentation":
            verify_augmentation(config, adapter, output)
            print(output / "augmentation_verification.json")
        else:
            verify_loaders(config, adapter, output / "loader_verification.json")
            print(output / "loader_verification.json")
        return
    if args.command == "evaluate":
        from bioai_rf.evaluation import Evaluator

        print(
            Evaluator(config, adapter).evaluate(args.checkpoint, experiment_id=args.experiment_id)
        )
        return

    from bioai_rf.training import Trainer

    print(
        Trainer(config, adapter).train(
            args.profile,
            args.resume,
            smoke_epochs=args.smoke_epochs,
            budget_seconds=args.budget_seconds,
            run_id=args.run_id,
            experiment_id=args.experiment_id,
            expected_resume_sha256=args.expected_resume_sha256,
        )
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parser().parse_args(argv)
    try:
        execute(args)
    except KeyboardInterrupt:
        return 130
    except (
        ValueError,
        RuntimeError,
        OSError,
        BadZipFile,
        EOFError,
        KeyError,
        TypeError,
        pickle.UnpicklingError,
        yaml.YAMLError,
    ) as exc:
        logging.getLogger("bioai_rf").error("%s", exc)
        if "out of memory" in str(exc).lower():
            logging.getLogger("bioai_rf").error(
                "Close other GPU applications and resume the last valid epoch, or begin a new "
                "run with a documented smaller batch size."
            )
        return 1
    return 0
