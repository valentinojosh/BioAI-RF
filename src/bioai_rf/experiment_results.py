"""Frozen evaluation, independent reconciliation, and portable experiment reports."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from bioai_rf.artifacts import atomic_path, exclusive, file_hashes, timestamp, write_csv, write_json
from bioai_rf.comparison import summarize_matched
from bioai_rf.evaluation import EvaluationBinding, Evaluator
from bioai_rf.experiment_inputs import confined, digest, outside_historical_outputs
from bioai_rf.experiments import FAILURES, Experiment
from bioai_rf.final_verification import check_metrics, independent_metrics, rows, validate_condition
from bioai_rf.research_control import read_json
from bioai_rf.verification import write_text

EVALUATION_FILES = (
    "predictions.csv",
    "metrics.csv",
    "summary.json",
    "dataset_validation.json",
    "timing.json",
)
TRAINING_FILES = (
    "orchestration.json",
    "metadata.json",
    "training_history.csv",
    "training_dataset.json",
    "augmentation.json",
    "timing.json",
    "checkpoint_metadata.json",
    "training_status.json",
    "freeze.json",
    "logs/train.log",
)


def verify_evaluation(run: Path, identity: dict, plan: dict, adapter):
    folder = confined(run, "evaluation")
    summary = read_json(confined(folder, "summary.json"))
    validated = read_json(confined(folder, "dataset_validation.json"))
    predictions = rows(confined(folder, "predictions.csv"))
    metrics = rows(confined(folder, "metrics.csv"))
    details = summary["details"]
    size = plan["positions"]
    cases = [tuple(item) for item in plan["conditions"]]
    expected = {**identity, "dataset": adapter.metadata.name}
    if (
        any(summary.get(key) != value for key, value in expected.items())
        or summary["test_protocol"] != plan["test_protocol"]
        or summary["normalization"] != plan["normalization"]
        or summary["test_archives_sha256"] != plan["archives_sha256"]
        or summary["inference_precision"] != "float32, no autocast"
        or summary["decision_rule"] != "argmax"
        or summary["conditions"] != len(cases)
        or summary["underlying_images"] != size
        or summary["prediction_count"] != size * len(cases)
        or len(predictions) != size * len(cases)
        or len(metrics) != len(cases)
        or len(details) != len(cases)
    ):
        raise ValueError(f"Evaluation identity, configuration or row count differs for {run.name}")
    if (
        validated["normalization"] != plan["normalization"]
        or validated["pairing"] != summary["pairing"]
        or [record["sha256"] for record in validated["files"]] != plan["archives_sha256"]
    ):
        raise ValueError(f"Evaluation dataset provenance differs for {run.name}")
    calibration = plan["test_protocol"]["calibration"]
    maximum, values, order = {}, {}, []
    clean_record = None
    for index, ((category, severity), original, detail) in enumerate(
        zip(cases, metrics, details, strict=True)
    ):
        if (
            (original["corruption"], int(original["severity"])) != (category, severity)
            or (detail["corruption"], detail["severity"]) != (category, severity)
            or ("paired" in detail) != bool(severity and summary["pairing"]["verified"])
        ):
            raise ValueError("Evaluation condition order or pairing policy differs")
        scope = (
            "test"
            if not severity or summary["pairing"]["verified"]
            else f"test-{category}-{severity}"
        )
        batch = predictions[index * size : (index + 1) * size]
        labels, probabilities = validate_condition(
            batch,
            expected,
            category,
            severity,
            size=size,
            class_counts=tuple(plan["class_counts"]),
            sample_ids=[adapter.sample_id(scope, i) for i in range(size)],
        )
        scores, bins = independent_metrics(
            labels,
            probabilities,
            bins=calibration["bins"],
            threshold=calibration["high_confidence"],
        )
        check_metrics(original, scores, maximum, f"{run.name}/{category}/{severity}")
        for found, calculated in zip(detail["calibration_bins"], bins, strict=True):
            check_metrics(found, calculated, maximum, f"{category}/{severity} calibration")
        if detail["confusion_matrix"] != [
            [scores["tn"], scores["fp"]],
            [scores["fn"], scores["tp"]],
        ]:
            raise ValueError("Evaluation confusion matrix differs")
        if not severity:
            clean_record = scores
        elif clean_record is None:
            raise ValueError("Evaluation is missing the original clean condition")
        boot = detail["bootstrap"]
        if calibration["bootstrap_replicates"] and (
            not boot
            or any(
                not 0 <= item["valid_replicates"] <= calibration["bootstrap_replicates"]
                for item in boot.values()
            )
        ):
            raise ValueError("Invalid image bootstrap evidence")
        order.append([(r["sample_id"], r["true_class"]) for r in batch])
        values[category, severity] = scores
    return (
        {
            "predictions": len(predictions),
            "conditions": len(cases),
            "maximum_discrepancies": maximum,
            "sample_order_sha256": digest(order),
            "files": {name: file_hashes(folder / name)["sha256"] for name in EVALUATION_FILES},
        },
        values,
    )


def evaluation_identity(record, row, config):
    return {
        "experiment_id": record["experiment_id"],
        "run_id": row["run_id"],
        "protocol": config.protocol,
        "strategy": row["strategy"],
        "seed": row["seed"],
        "checkpoint_sha256": row["completion"]["best"]["checkpoint_sha256"],
        "initial_model_sha256": row["completion"]["initial_model_sha256"],
        "correction_manifest_sha256": config.dataset.manifest_sha256,
    }


def evaluate_experiment(service: Experiment) -> Path:
    if not service.state.is_file():
        raise ValueError(f"Unknown experiment: {service.id}")
    with service.lock():
        record, plan, config = service.read(require_source=True)
        if plan.profile != "full" or record["training_status"] != "complete":
            raise ValueError("Final evaluation requires a successfully completed full experiment")
        service.inputs(record, config)
        service.verify_training(record, plan, config)
        adapter = service.adapter(config)
        dataset = adapter.validate(include_corruptions=True)
        if len(adapter.metadata.classes) != 2 or adapter.metadata.positive_class != 1:
            raise ValueError(
                "Independent evaluation currently requires binary classification with positive class 1"
            )
        evaluation_plan = {
            "conditions": record["conditions"],
            "positions": adapter.metadata.splits["test"],
            "class_counts": dataset["splits"]["test"]["class_counts"],
            "normalization": dataset["normalization"],
            "archives_sha256": [item["sha256"] for item in dataset["files"]],
            "test_protocol": {
                "calibration": asdict(config.calibration),
                "corruptions": list(config.dataset.corruptions),
                "severities": list(config.dataset.severities),
            },
            "models": [evaluation_identity(record, row, config) for row in record["runs"]],
        }
        if record.get("evaluation_plan", evaluation_plan) != evaluation_plan:
            raise ValueError("The approved evaluation plan changed")
        record.update(evaluation_plan=evaluation_plan, evaluation_status="running")
        service.save(record)
        try:
            for row, identity in zip(record["runs"], evaluation_plan["models"], strict=True):
                run = service.run_path(plan.profile, row)
                cfg = replace(
                    config,
                    strategy=row["strategy"],
                    training=replace(config.training, seed=row["seed"]),
                )
                previously_verified = row.get("evaluation")
                if previously_verified and not confined(run, "evaluation").is_dir():
                    raise ValueError(f"Previously verified evaluation is missing for {run.name}")
                if not confined(run, "evaluation").exists():
                    binding = EvaluationBinding(service.id, run.name, identity["checkpoint_sha256"])
                    Evaluator(cfg, adapter).evaluate(
                        confined(run, "checkpoints", "best.pt"), binding=binding
                    )
                proof, _ = verify_evaluation(run, identity, evaluation_plan, adapter)
                if previously_verified and proof != previously_verified:
                    raise ValueError(f"Previously verified evaluation files changed for {run.name}")
                if file_hashes(confined(run, "checkpoints", "latest.pt"))["sha256"] != row[
                    "checkpoint"
                ]["latest_sha256"] or (
                    file_hashes(confined(run, "checkpoints", "best.pt"))["sha256"]
                    != identity["checkpoint_sha256"]
                ):
                    raise ValueError(f"Frozen checkpoint files changed for {run.name}")
                row["evaluation"] = proof
                service.save(record)
            if len({row["evaluation"]["sample_order_sha256"] for row in record["runs"]}) != 1:
                raise ValueError(
                    "Evaluated models do not share condition-specific sample identities"
                )
        except (KeyboardInterrupt, *FAILURES) as exc:
            record.update(
                evaluation_status="blocked", evaluation_error=str(exc) or type(exc).__name__
            )
            service.save(record)
            raise
        record.update(evaluation_status="complete", evaluation_error=None)
        service.save(record)
    return service.state


def verified_results(service, record, plan, config):
    service.verify_training(record, plan, config)
    results = {}
    if record["evaluation_status"] == "complete":
        adapter = service.adapter(config)
        evaluation_plan = record["evaluation_plan"]
        identities = [evaluation_identity(record, row, config) for row in record["runs"]]
        if identities != evaluation_plan["models"]:
            raise ValueError("Evaluated model identities disagree with registered training")
        for row, identity in zip(record["runs"], identities, strict=True):
            run = service.run_path(plan.profile, row)
            proof, scores = verify_evaluation(run, identity, evaluation_plan, adapter)
            if proof != row["evaluation"]:
                raise ValueError(f"Evaluation artifacts changed for {run.name}")
            results[row["strategy"], row["seed"]] = scores
        if len({row["evaluation"]["sample_order_sha256"] for row in record["runs"]}) != 1:
            raise ValueError("Evaluated sample identities differ across models")
    return results


def verify_experiment(service: Experiment) -> dict:
    record, plan, config = service.read()
    service.inputs(record, config)
    results = verified_results(service, record, plan, config)
    return {
        "experiment_id": service.id,
        "training_models_verified": len(record["runs"]),
        "evaluated_models_verified": len(results),
        "evaluation_status": record["evaluation_status"],
        "verified_prediction_rows": sum(row["evaluation"]["predictions"] for row in record["runs"])
        if results
        else 0,
    }


def build_report(service, record, plan, results, directory):
    from bioai_rf.reporting import plt, save_figure, training_figures

    heading = [
        f"# Experiment {service.id}",
        "",
        f"Training profile `{plan.profile}`. "
        f"Evaluation status `{record['evaluation_status']}`. Strategy differences use augmented minus clean.",
        "",
        "| Strategy | Seed | Epochs | Selected epoch | Clean validation loss |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in record["runs"]:
        run = service.run_path(plan.profile, row)
        history = rows(confined(run, "training_history.csv"))
        training_figures(history, directory / "figures" / row["run_id"])
        proof = row["completion"]
        heading.append(
            f"| {row['strategy']} | {row['seed']} | {proof['completed_epochs']} | {proof['best']['epoch']} | {proof['best']['validation_loss']:.6f} |"
        )
    if results:
        write_csv(
            directory / "condition_metrics.csv",
            [
                {
                    "strategy": strategy,
                    "seed": seed,
                    "corruption": name,
                    "severity": severity,
                    **scores,
                }
                for (strategy, seed), cases in results.items()
                for (name, severity), scores in cases.items()
            ],
        )
        if plan.comparison == "matched":
            first = next(iter(results.values()))
            groups = {
                (("corruption", name), ("severity", severity)): [(name, severity)]
                for name, severity in first
            }
            measures = tuple(next(iter(first.values())))
            _, matched, summarized = summarize_matched(results, groups, measures, seeds=plan.seeds)
            write_csv(directory / "matched_differences.csv", matched)
            write_csv(directory / "between_seed_summary.csv", summarized)
            heading.extend(
                [
                    "",
                    "Matched differences and sample SD across eligible seeds are in the comparison CSVs.",
                ]
            )
        else:
            heading.extend(
                [
                    "",
                    "This plan specifies descriptive per-model scores. Matched comparison is disabled.",
                ]
            )
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for (strategy, seed), cases in results.items():
            axis.plot(
                range(len(cases)),
                [row["balanced_accuracy"] for row in cases.values()],
                marker=".",
                label=f"{strategy} · {seed}",
            )
        axis.set_xticks(
            range(len(cases)),
            [f"{name} {severity}" for name, severity in next(iter(results.values()))],
            rotation=35,
            ha="right",
        )
        axis.set(ylabel="Balanced accuracy", xlabel="Evaluation condition", ylim=(0, 1.02))
        axis.legend(fontsize="small")
        save_figure(figure, directory / "figures", "evaluation")
    else:
        heading.extend(
            [
                "",
                "This report covers verified development training. Evaluation comparisons are unavailable.",
            ]
        )
    write_text(directory / "report.md", "\n".join(heading) + "\n")


def report_identity(record):
    return digest(
        {
            "source": record["source_sha256"],
            "reporting": file_hashes(Path(__file__))["sha256"],
            "run_evidence": [(row["completion"], row.get("evaluation")) for row in record["runs"]],
            "evaluation_status": record["evaluation_status"],
        }
    )[:16]


def report_experiment(service: Experiment) -> Path:
    if not service.state.is_file():
        raise ValueError(f"Unknown experiment: {service.id}")
    with service.lock():
        record, plan, config = service.read()
        results = verified_results(service, record, plan, config)
        evidence_id = report_identity(record)
        reports = confined(service.root, "reports")
        reports.mkdir(exist_ok=True)
        destination = confined(reports, evidence_id)
        if destination.exists():
            expected = read_json(confined(destination, "report_manifest.json"))["files"]
            if any(
                file_hashes(confined(destination, name))["sha256"] != sha
                for name, sha in expected.items()
            ):
                raise ValueError("Existing report file differs from its manifest")
            return destination / "report.md"
        with TemporaryDirectory(prefix=".report-", dir=reports) as temporary:
            staged = Path(temporary) / "report"
            build_report(service, record, plan, results, staged)
            write_json(
                staged / "report_manifest.json",
                {
                    "files": {
                        item.relative_to(staged).as_posix(): file_hashes(item)["sha256"]
                        for item in staged.rglob("*")
                        if item.is_file()
                    }
                },
            )
            staged.rename(destination)
        return destination / "report.md"


def export_experiment(service: Experiment, destination: Path) -> Path:
    destination = outside_historical_outputs(destination)
    if destination.suffix.lower() != ".zip" or destination.is_relative_to(service.root):
        raise ValueError("Select a new ZIP destination outside the experiment directory")
    report = report_experiment(service).parent
    with service.lock():
        record, plan, config = service.read()
        if report.name != report_identity(record):
            raise ValueError("Experiment evidence changed during report generation; retry export")
        results = verified_results(service, record, plan, config)
        entries = {"experiment.json": service.state, "configuration.yaml": service.settings}
        expected_reports = read_json(confined(report, "report_manifest.json"))["files"]
        entries.update(
            {
                f"report/{name}": confined(report, name)
                for name in (*expected_reports, "report_manifest.json")
            }
        )
        for row in record["runs"]:
            run = service.run_path(plan.profile, row)
            names = (
                (
                    *TRAINING_FILES,
                    *(f"evaluation/{name}" for name in EVALUATION_FILES),
                    "logs/evaluate.log",
                )
                if results
                else TRAINING_FILES
            )
            for name in names:
                path = confined(run, name)
                if path.is_file():
                    entries[f"runs/{row['run_id']}/{name}"] = path
        hashes = {}
        with exclusive(destination.with_suffix(".zip.lock")):
            if destination.exists():
                raise ValueError(f"Export already exists: {destination}")
            with atomic_path(destination) as stage:
                with ZipFile(stage, "w", ZIP_DEFLATED) as archive:
                    for name, path in sorted(entries.items()):
                        raw = path.read_bytes()
                        if path.suffix in (".json", ".log", ".yaml"):
                            text = raw.decode("utf-8")
                            for private in (service.workspace, Path.home()):
                                for variant in (
                                    str(private).replace("\\", "\\\\"),
                                    str(private),
                                    private.as_posix(),
                                ):
                                    text = text.replace(variant, "<local>")
                            raw = text.encode("utf-8")
                        archive.writestr(name, raw)
                        hashes[name] = hashlib.sha256(raw).hexdigest()
                    archive.writestr(
                        "MANIFEST.json",
                        json.dumps(
                            {
                                "experiment_id": service.id,
                                "created_at": timestamp(),
                                "files": hashes,
                            },
                            indent=2,
                        ),
                    )
                with ZipFile(stage) as archive:
                    if archive.testzip() is not None or any(
                        hashlib.sha256(archive.read(name)).hexdigest() != sha
                        for name, sha in hashes.items()
                    ):
                        raise ValueError("Export ZIP verification failed")
    return destination
