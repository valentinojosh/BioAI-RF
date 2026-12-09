"""Independently reconcile retained retrospective tables, with optional raw archive checks."""

import argparse
import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

STAGE = Path("outputs/robustness_v2/final_evaluation/preflight.json")
CURATED = Path("results/phase_i")
DEFAULT_DIAGNOSTICS = Path("outputs/retrospective_review/diagnostic-run")
LABELS = ("normal", "pneumonia")


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def equal(actual, expected, field):
    require(isclose(float(actual), float(expected), abs_tol=2e-12, rel_tol=2e-12), field)


def prediction_checks(repo, data, models):
    diagnostics = {
        (r["strategy"], int(r["seed"]), r["corruption"], int(r["severity"])): r
        for r in load(data / "class_metrics.csv")
    }
    historical = {
        (r["strategy"], int(r["seed"]), r["corruption"], int(r["severity"]), r["metric"]): float(
            r["value"]
        )
        for r in load(repo / CURATED / "seed_metrics.csv")
    }
    distributions = defaultdict(list)
    for row in load(data / "probability_ecdf.csv"):
        key = (row["strategy"], int(row["seed"]), row["corruption"], int(row["severity"]))
        distributions[key, int(row["true_class"])].append(row)
    counts, baselines = Counter(), {}
    for model in models:
        groups = defaultdict(list)
        for row in load(repo / model["run_dir"] / "evaluation/predictions.csv"):
            groups[row["corruption"], int(row["severity"])].append(row)
        for (family, severity), rows in groups.items():
            key = model["strategy"], model["seed"], family, severity
            d = diagnostics[key]
            confusion = Counter((int(r["true_class"]), int(r["predicted_class"])) for r in rows)
            tn, fp, fn, tp = (confusion[k] for k in ((0, 0), (0, 1), (1, 0), (1, 1)))
            high = [r for r in rows if float(r["confidence"]) >= 0.9]
            high_errors = [r for r in high if r["true_class"] != r["predicted_class"]]
            ba = (tp / (tp + fn) + tn / (tn + fp)) / 2
            for metric, value in {
                "n": len(rows),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "sensitivity": tp / (tp + fn),
                "specificity": tn / (tn + fp),
                "balanced_accuracy": ba,
                "accuracy": (tn + tp) / len(rows),
                "predicted_pneumonia_fraction": (tp + fp) / len(rows),
                "high_confidence_n": len(high),
                "high_error_n": len(high_errors),
                "high_error_per_all": len(high_errors) / len(rows),
                "high_error_per_high": len(high_errors) / len(high),
                "high_error_per_error": len(high_errors) / (fp + fn),
            }.items():
                equal(d[metric], value, f"{key}/{metric}")
            equal(historical[*key, "balanced_accuracy"], ba, f"{key}/historical BA")
            equal(historical[*key, "auroc"], d["auroc"], f"{key}/historical AUROC")
            for label, name in enumerate(LABELS):
                selected = [r for r in rows if r["true_class"] == str(label)]
                class_high = sum(r["true_class"] == str(label) for r in high_errors)
                equal(
                    d[f"{name}_high_error_per_class"],
                    class_high / len(selected),
                    f"{key}/class errors",
                )
                scores = sorted(float(r["probability_class_1"]) for r in selected)
                for r in distributions[key, label]:
                    n = bisect_right(scores, float(r["probability"]))
                    equal(r["count_le_probability"], n, f"{key}/ECDF count")
                    equal(r["fraction_le_probability"], n / len(scores), f"{key}/ECDF fraction")
                    counts["ecdf_points"] += 1
            baselines[key] = ba
            counts["predictions"] += len(rows)
            counts["model_conditions"] += 1
    require(
        counts["predictions"] == 59904 and counts["model_conditions"] == 96, "prediction coverage"
    )
    entries = defaultdict(list)
    for row in load(data / "degradation_matched.csv"):
        family, severity, seed = row["corruption"], row["severity"], int(row["seed"])
        losses = []
        for strategy, prefix in (("clean", "clean"), ("corruption_augmented", "augmented")):
            baseline = baselines[strategy, seed, "clean", 0] * 100
            selected = range(1, 6) if severity == "mean" else [int(severity)]
            corrupted = 100 * fmean(baselines[strategy, seed, family, level] for level in selected)
            loss = baseline - corrupted
            for suffix, expected in (
                ("baseline_pct", baseline),
                ("corrupted_pct", corrupted),
                ("degradation_pp", loss),
            ):
                equal(row[f"{prefix}_{suffix}"], expected, f"{family}/{seed}/{suffix}")
            losses.append(loss)
        equal(row["advantage_pp"], losses[0] - losses[1], "matched advantage")
        entries[family, severity].append(losses)
    for row in load(data / "degradation_summary.csv"):
        values = entries[row["corruption"], row["severity"]]
        require(len(values) == 3, "matched seed count")
        conventional, augmented = zip(*values, strict=True)
        paired = [x - y for x, y in values]
        for key, series in (
            ("clean_degradation_pp", conventional),
            ("augmented_degradation_pp", augmented),
            ("advantage_pp", paired),
        ):
            equal(row[key], fmean(series), key)
            equal(row[key + "_sd"], stdev(series), key + " SD")
        equal(row["seeds_favoring_augmented"], sum(x > 0 for x in paired), "direction count")
        if fmean(conventional) > 0.1:
            equal(
                row["relative_reduction_pct"], 100 * fmean(paired) / fmean(conventional), "relative"
            )
        else:
            require(row["relative_reduction_pct"] == "", "small reference loss is suppressed")
        counts["degradation_groups"] += 1
    return dict(counts)


def archive_checks(repo, data, models, archives):
    provenance = read_json(data / "provenance.json")
    for name, expected in provenance["archives_sha256"].items():
        with (archives / name).open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == expected, name)
    with np.load(archives / "pneumoniamnist_224.npz", allow_pickle=False) as raw:
        labels = raw["train_labels"].reshape(-1)
        test_labels = raw["test_labels"].reshape(-1)
        validation = raw["val_labels"].reshape(-1)
        example_pixels = raw["train_images"]
    partitions = read_json(repo / "data/manifests/pneumonia-corrected.json")["indices"]
    train = np.array(partitions["train"])
    for key, subset in (
        ("train", labels[train]),
        ("validation", validation[partitions["val"]]),
        ("test", test_labels),
    ):
        require(
            list(Counter(map(int, subset))[i] for i in (0, 1)) == provenance["label_counts"][key],
            key,
        )
    sampling = read_json(data / "sampling.json")
    rng = np.random.default_rng(sampling["sampling_seed"])
    exclusions = sampling["correspondence"]["excluded_positions"]
    test = np.array(sorted(set(range(len(test_labels))) - set(exclusions)))
    require(len(test) == 618, "corroborated test count")
    for split, size, raw, indices in (
        ("train", 128, labels, train),
        ("test", 64, test_labels, test),
    ):
        for label in (0, 1):
            bucket = [int(i) for i in indices if raw[i] == label]
            selected = sorted(rng.choice(bucket, size, replace=False).tolist())
            require(selected == sampling[split][str(label)], f"{split} sample does not reproduce")
    recorded = {
        (r["strategy"], int(r["seed"]), int(r["epoch"]), int(r["true_class"])): r
        for r in load(data / "exposure_by_epoch.csv")
    }
    key_names = [
        "original",
        *(f"gaussian_noise_{i}" for i in range(1, 6)),
        *(f"gaussian_blur_{i}" for i in range(1, 6)),
    ]
    for model in models:
        seed, strategy = model["seed"], model["strategy"]
        logged = read_json(repo / model["run_dir"] / "augmentation.json")["epochs"]
        for log in logged:
            epoch = log["epoch"]
            ordered = np.random.default_rng([seed, epoch, 31]).permutation(len(train))
            ordered = train[ordered].tolist()
            order_hash = sha256(json.dumps(ordered).encode()).hexdigest()
            choices = np.random.default_rng([seed, epoch, 101])
            levels = np.random.default_rng([seed, epoch, 102])
            counter = [Counter(), Counter()]
            for index in ordered:
                draw = 0.0 if strategy == "clean" else choices.random()
                choice = (
                    0 if draw < 0.5 else (int(levels.integers(1, 6)) + (5 if draw >= 0.75 else 0))
                )
                counter[labels[index]][choice] += 1
            total = counter[0] + counter[1]
            require(
                [total[i] for i in range(1, 6)] == log["severity_counts_1_to_5"]["gaussian_noise"]
                and [total[i] for i in range(6, 11)]
                == log["severity_counts_1_to_5"]["gaussian_blur"]
                and total[0] == log["counts"]["original"]
                and sum(total.values()) == log["presentations"],
                "historical epoch counts",
            )
            for label, counts in enumerate(counter):
                r = recorded[strategy, seed, epoch, label]
                require(
                    r["sample_order_sha256"] == order_hash
                    and int(r["last_batch_size"]) == 4
                    and int(r["presentations"]) == sum(counts.values()),
                    "diagnostic order and total",
                )
                for code, name in enumerate(key_names):
                    require(counts[code] == int(r[name]), "diagnostic exposure code")
    rows = load(data / "image_realizations.csv")
    probes = [
        row
        for row in rows
        if row["split"] == "train" and row["corruption"] == "gaussian_noise" and row["draw"] == "0"
    ][::181]
    for r in probes:
        image = example_pixels[int(r["index"])].reshape(224, 224)
        level = int(r["severity"])
        raw = image.astype(float) / 255 + np.random.RandomState(int(r["noise_seed"])).normal(
            size=image.shape, scale=(4 + level - 1) / 100
        )
        pixels = np.trunc(np.minimum(np.maximum(raw, 0), 1) * 255)
        residual = (pixels - image) / 255
        equal(r["mae"], np.abs(residual).sum() / image.size, "noise MAE")
        equal(r["rmse"], sqrt(np.square(residual).sum() / image.size), "noise RMSE")
        equal(r["preclip_below_zero"], np.count_nonzero(raw < 0) / image.size, "pre-clipping")
    return {
        "exposure_epochs_reconstructed": len(recorded) // 2,
        "stratified_identities_checked": 384,
        "raw_noise_probes": len(probes),
    }


def image_aggregation(data):
    realizations = load(data / "image_realizations.csv")
    sources = load(data / "image_source_statistics.csv")
    groups = load(data / "image_summary.csv")
    key = ("split", "source", "true_class", "corruption", "severity")
    numeric = list(sources[0])[7:]
    for raw, aggregate, fields in (
        (realizations, sources, (*key, "index")),
        (sources, groups, key),
    ):
        work = defaultdict(list)
        for row in raw:
            work[tuple(row[k] for k in fields)].append(row)
        require(len(work) == len(aggregate), "image aggregation coverage")
        for row in aggregate:
            members = work[tuple(row[k] for k in fields)]
            equal(row["n_sources"], len(members), "group size")
            for name in numeric:
                values = [float(r[name]) for r in members if r[name] != ""]
                if values:
                    equal(row[name], fmean(values), name)
                    if name + "_sd" in row and len(values) > 1:
                        equal(row[name + "_sd"], stdev(values), name + " SD")
                else:
                    require(row[name] == "", "missing image statistic")
    require(
        len(realizations) == 9344 and len(sources) == 5504, "transformation realization coverage"
    )
    compare = load(data / "release_pipeline_followup.csv")
    image_results = {
        (r["source"], r["corruption"], r["severity"], r["true_class"]): r
        for r in groups
        if r["split"] == "test"
    }
    for row in compare:
        key = (row["corruption"], row["severity"], row["true_class"])
        summary = image_results["published", *key]
        equal(summary["rmse"], row["published_rmse"], "published follow-up RMSE")
        equal(row["n_sources"], 64, "follow-up sample")
        equal(
            row["published_over_direct"],
            float(row["published_rmse"]) / float(row["direct_gray_rmse"]),
            "published/grayscale RMSE",
        )
        if row["corruption"] == "gaussian_noise":
            require(
                abs(float(row["wheel_rgb_to_gray_rmse"]) - float(row["published_rmse"])) < 0.000034,
                "RGB replay differs from published magnitude",
            )
        else:
            equal(
                row["gray_exact_matches"],
                float(summary["exact_dynamic_match"]) * 64,
                "blur matches",
            )
            equal(row["rgb_exact_matches"], row["gray_exact_matches"], "blur round-trip matches")
    return {
        "image_realizations_checked": len(realizations),
        "image_source_rows_checked": len(sources),
        "image_summary_rows_checked": len(groups),
        "release_pipeline_groups_checked": len(compare),
    }


def retained_history_checks(repo, data, models):
    exposure = defaultdict(list)
    for row in load(data / "exposure_by_epoch.csv"):
        exposure[row["strategy"], int(row["seed"]), int(row["epoch"])].append(row)
    selection = {
        (r["strategy"], int(r["seed"])): r for r in load(data / "checkpoint_selection.csv")
    }
    presentations, epochs = 0, 0
    for model in models:
        key = (model["strategy"], model["seed"])
        run = repo / model["run_dir"]
        rows = load(run / "training_history.csv")
        result = selection[key]
        for metric, field, select in (
            ("val_loss", "selected_epoch", min),
            ("val_balanced_accuracy", "max_val_ba_epoch", max),
        ):
            epoch = select(rows, key=lambda r: float(r[metric]))["epoch"]
            require(result[field] == epoch, "checkpoint selection epoch")
        for hist in read_json(run / "augmentation.json")["epochs"]:
            number = hist["epoch"]
            pair = exposure[*key, number]
            order = rows[number - 1]["sample_order_sha256"]
            require(
                len(pair) == 2 and all(r["sample_order_sha256"] == order for r in pair),
                "epoch order",
            )
            for family, count in hist["counts"].items():
                equal(sum(int(r[family]) for r in pair), count, "aggregate exposure count")
            for family, counts in hist["severity_counts_1_to_5"].items():
                for level, count in enumerate(counts, 1):
                    equal(
                        sum(int(r[f"{family}_{level}"]) for r in pair), count, "aggregate severity"
                    )
            presentations += sum(int(r["presentations"]) for r in pair)
            epochs += 1
    require((presentations, epochs) == (870980, 185), "complete historical exposure coverage")
    return {
        "logged_exposure_epochs_checked": epochs,
        "presentations_checked": presentations,
        "checkpoint_selections_checked": len(selection),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--diagnostics", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument(
        "--archives", type=Path, help="optional directory containing official archives"
    )
    args = parser.parse_args()
    data = args.repo / args.diagnostics
    models = read_json(args.repo / STAGE)["models"]
    results = (
        prediction_checks(args.repo, data, models)
        | image_aggregation(data)
        | retained_history_checks(args.repo, data, models)
    )
    if args.archives:
        results |= archive_checks(args.repo, data, models, args.archives)
    print(
        json.dumps(
            {"verified": True, "raw_archive_checks": bool(args.archives), **results}, indent=2
        )
    )


if __name__ == "__main__":
    main()
