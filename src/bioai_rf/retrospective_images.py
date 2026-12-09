"""Image-only retrospective diagnostics for the approved Gaussian pipeline."""

import ast
import inspect
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torchvision
from PIL import Image
from PIL import __version__ as pillow_version
from scipy.ndimage import uniform_filter
from torchvision.transforms import functional

from bioai_rf.augmentation import (
    GAUSSIAN_METHODS,
    WHEEL_SHA256,
    TrainingAugmentation,
)
from bioai_rf.datasets.base import Samples
from bioai_rf.datasets.validation import fingerprints
from bioai_rf.models import Preprocess
from bioai_rf.research_preflight import APPROVED_NORMALIZATION
from bioai_rf.retrospective import GAUSSIANS, SAMPLE_SEED, emit, write_json
from bioai_rf.runtime import loader

NOISE_SD = (0.04, 0.05, 0.06, 0.07, 0.08)
KERNELS = (3, 5, 7, 9, 11)
NOISE_DRAWS = 3


def verify_provider(options, provider):
    # Formula independently transcribed from the pinned wheel and torchvision defaults.
    # This reference does not invoke the production wrapper or its bound callable.
    expected = dict(zip(GAUSSIANS, (NOISE_SD, KERNELS), strict=True))
    methods = {}
    with ZipFile(Path(options.augmentation.wheel)) as wheel:
        for family, (module, name) in GAUSSIAN_METHODS.items():
            filename = f"medmnistc/corruptions/{module}.py"
            source = wheel.read(filename)
            upstream = next(
                node
                for node in ast.parse(source).body
                if isinstance(node, ast.ClassDef) and node.name == name
            )
            method = next(
                node
                for node in upstream.body
                if isinstance(node, ast.FunctionDef) and node.name == "apply"
            )
            methods[family] = {
                "source": filename,
                "module_sha256": sha256(source).hexdigest(),
                "method": ast.unparse(method),
                "verified_array_comparisons": 0,
            }
    rng = np.random.default_rng(SAMPLE_SEED)
    sentinels = (
        rng.integers(0, 256, (224, 224, 1), dtype=np.uint8),
        np.broadcast_to((np.arange(224) % 2 * 255).astype(np.uint8), (224, 224))[..., None].copy(),
    )
    for family, parameters in expected.items():
        if tuple(provider.parameters[family][:5]) != parameters:
            raise ValueError("Pinned Gaussian parameter list differs")
        for level, value in enumerate(parameters, 1):
            for index, image in enumerate(sentinels):
                seed = 1000 * level + index
                if family == "gaussian_noise":
                    reference = (
                        np.clip(noise_before_clip(image[..., 0], value, seed), 0, 1) * 255
                    ).astype(np.uint8)
                else:
                    sigma = 0.3 * ((value - 1) * 0.5 - 1) + 0.8
                    reference = np.asarray(
                        functional.gaussian_blur(
                            Image.fromarray(image[..., 0]), [value, value], [sigma, sigma]
                        )
                    )
                original = image.copy()
                observed = provider.apply(
                    provider.bind(np.random.RandomState(seed)), image, family, level
                )
                if not np.array_equal(observed[..., 0], reference) or not np.array_equal(
                    image, original
                ):
                    raise ValueError("Gaussian reference or input preservation differs")
                methods[family]["verified_array_comparisons"] += 1
    images = np.stack([sentinels[index % 2] for index in range(36)])
    source = Samples(images, np.arange(36) % 2)
    order = list(range(35, -1, -1))
    transform = Preprocess(APPROVED_NORMALIZATION["mean"], APPROVED_NORMALIZATION["std"])
    counts, labels_observed = [], []
    augmentation = TrainingAugmentation(options.augmentation, provider, 42, 1)
    for pixels, labels in loader(source, options.training, order=order):
        before = pixels.clone()
        altered = augmentation.batch(pixels)
        result = transform(altered)
        reference = (altered[..., 0].float() / 255 - transform.mean) / transform.std
        if not torch.equal(pixels, before) or not torch.equal(
            result, reference[:, None].expand_as(result)
        ):
            raise ValueError("Batch source or normalized channels differ")
        counts.append(len(pixels))
        labels_observed.extend(labels.tolist())
    if counts != [32, 4] or labels_observed != source.labels[order].tolist():
        raise ValueError("Partial batch or label handling differs")
    return {
        "wheel_sha256": WHEEL_SHA256,
        "methods": methods,
        "full_registry_imported": False,
        "registry_boundary": "Selected apply bodies and registry parameters verified from local wheel. "
        "Full upstream registry, including unrelated Wand/ImageMagick and pinned scikit-image, was not loaded.",
        "versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": pillow_version,
        },
        "torchvision_default_call": str(inspect.signature(functional.gaussian_blur)),
        "noise_sd_unit": list(NOISE_SD),
        "blur_kernel_pixels": list(KERNELS),
        "blur_sigma_pixels": [0.3 * ((kernel - 1) * 0.5 - 1) + 0.8 for kernel in KERNELS],
        "severity_index": "public 1–5, upstream 0–4",
        "batch_sizes_checked": counts,
        "pipeline": "Pillow L and uint8; unchanged labels; augmentation on CPU before uint8/255 "
        "and global training moments; identical normalized gray plane expanded to three channels.",
        "streams": {"sample_order": 31, "category": 101, "severity": 102, "historical_noise": 103},
    }


def noise_before_clip(image, scale, seed):
    return image / 255.0 + np.random.RandomState(seed).normal(0, scale, image.shape)


def ssim(source, output):
    """Uniform 7x7 windows, sample covariance, L=1, K1=.01/K2=.03, discard 3-pixel border."""
    mx, my = uniform_filter(source, 7), uniform_filter(output, 7)
    vx = 49 / 48 * (uniform_filter(source**2, 7) - mx**2)
    vy = 49 / 48 * (uniform_filter(output**2, 7) - my**2)
    cov = 49 / 48 * (uniform_filter(source * output, 7) - mx * my)
    score = ((2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)) / (
        (mx**2 + my**2 + 0.01**2) * (vx + vy + 0.03**2)
    )
    return float(score[3:-3, 3:-3].mean())


def image_statistics(original, transformed, clipping=None):
    source, pixels = original / 255.0, transformed / 255.0
    delta = pixels - source
    core = pixels[1:-1, 1:-1]
    dx, dy = pixels[1:-1, 2:] - core, pixels[2:, 1:-1] - core
    energy = dx**2 + dy**2
    laplacian = (
        pixels[1:-1, :-2] + pixels[1:-1, 2:] + pixels[:-2, 1:-1] + pixels[2:, 1:-1] - 4 * core
    )
    mae, rmse = float(np.abs(delta).mean()), float(np.sqrt(np.mean(delta**2)))
    q05, q50, q95 = np.quantile(pixels, [0.05, 0.50, 0.95])
    d05, d50, d95 = np.quantile(delta, [0.05, 0.50, 0.95])
    return {
        "mean": float(pixels.mean()),
        "std": float(pixels.std()),
        "q05": q05,
        "q50": q50,
        "q95": q95,
        "zero": float((transformed == 0).mean()),
        "full": float((transformed == 255).mean()),
        "new_zero": float(((transformed == 0) & (original != 0)).mean()),
        "new_full": float(((transformed == 255) & (original != 255)).mean()),
        "preclip_below_zero": None if clipping is None else float((clipping < 0).mean()),
        "preclip_above_one": None if clipping is None else float((clipping > 1).mean()),
        "mae": mae,
        "rmse": rmse,
        "psnr_db": float(-20 * np.log10(rmse)) if rmse else None,
        "ssim": ssim(source, pixels) if rmse else 1.0,
        "residual_q05": d05,
        "residual_q50": d50,
        "residual_q95": d95,
        "gradient_magnitude": float(np.sqrt(energy).mean()),
        "edge_energy": float(energy.mean()),
        "laplacian_variance": float(laplacian.var()),
    }


def sampled_indices(rng, labels, eligible, size):
    return {
        label: np.sort(rng.choice(eligible[labels[eligible] == label], size, replace=False))
        for label in (0, 1)
    }


def corroborated_positions(adapter, clean):
    eligible = np.ones(len(clean), dtype=bool)
    reference = fingerprints(clean.images)
    index = np.arange(len(clean))
    counts = {}
    for family in GAUSSIANS:
        for severity in range(1, 6):
            samples = adapter.corrupted(family, severity)
            if not np.array_equal(clean.labels, samples.labels):
                raise ValueError("Official test labels shifted")
            similarities = fingerprints(samples.images) @ reference.T
            diagonal = similarities[index, index].copy()
            similarities[index, index] = -np.inf
            matched = (diagonal >= 0.85) & (diagonal - similarities.max(axis=1) > 0.0001)
            counts[f"{family}_{severity}"] = int(matched.sum())
            eligible &= matched
    return index[eligible], {
        "per_condition": counts,
        "excluded_positions": index[~eligible].tolist(),
    }


def diagnostic_seed(split, index, severity, draw):
    return int(
        np.random.SeedSequence([SAMPLE_SEED, split, index, severity, draw]).generate_state(1)[0]
    )


def release_pipeline_followup(provider, adapter, test, testing, directory):
    """Check the wheel's documented RGB round trip after observing a noise residual gap."""
    from types import SimpleNamespace

    outcome = []
    for family in GAUSSIANS:
        for severity in range(1, 6) if family == "gaussian_noise" else (2,):
            official = adapter.corrupted(family, severity).images
            for label, indices in testing.items():
                published, documented, direct, rgb_exact, direct_exact, rgb_diff = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for index in indices:
                    image = test.images[index, ..., 0]
                    seed = diagnostic_seed(1, int(index), severity, 0)
                    methods = provider.bind(np.random.RandomState(seed))
                    upstream = methods[family](
                        SimpleNamespace(severity_params=provider.parameters[family]),
                        Image.fromarray(image).convert("RGB"),
                        severity - 1,
                        False,
                    )
                    resized = np.asarray(Image.fromarray(upstream).convert("L"))
                    altered = provider.apply(
                        provider.bind(np.random.RandomState(seed)),
                        image[..., None],
                        family,
                        severity,
                    )[..., 0]
                    expected = official[index, ..., 0]
                    source = image.astype(np.float64)
                    published.append(np.sqrt(np.mean(((expected - source) / 255) ** 2)))
                    documented.append(np.sqrt(np.mean(((resized - source) / 255) ** 2)))
                    direct.append(np.sqrt(np.mean(((altered - source) / 255) ** 2)))
                    rgb_exact.append(np.array_equal(resized, expected))
                    direct_exact.append(np.array_equal(altered, expected))
                    rgb_diff.append(np.abs(expected.astype(np.int16) - resized).mean() / 255)
                outcome.append(
                    {
                        "corruption": family,
                        "severity": severity,
                        "true_class": label,
                        "n_sources": len(indices),
                        "published_rmse": np.mean(published),
                        "wheel_rgb_to_gray_rmse": np.mean(documented),
                        "direct_gray_rmse": np.mean(direct),
                        "published_over_direct": np.mean(published) / np.mean(direct),
                        "rgb_over_direct": np.mean(documented) / np.mean(direct),
                        "rgb_exact_matches": sum(rgb_exact),
                        "gray_exact_matches": sum(direct_exact),
                        "rgb_to_published_mae": np.mean(rgb_diff),
                    }
                )
    emit(directory, "release_pipeline_followup", outcome)


def aggregate_rows(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    keys = [
        *image_statistics(np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8)),
        "exact_dynamic_match",
        "dynamic_difference_mae",
    ]
    output = []
    for group, members in groups.items():
        record = dict(zip(fields, group, strict=True)) | {"n_sources": len(members)}
        for key in keys:
            values = [row[key] for row in members if row[key] is not None]
            record[key] = float(np.mean(values)) if values else None
            if "index" not in fields:
                record[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(record)
    return output


def measure_images(provider, adapter, train, test, train_indices, directory):
    rng = np.random.default_rng(SAMPLE_SEED)
    training = sampled_indices(rng, train.labels, train_indices, 128)
    eligible, correspondence = corroborated_positions(adapter, test)
    if len(eligible) != 618:
        raise ValueError("Unexpected number of uniquely corroborated Gaussian test positions")
    testing = sampled_indices(rng, test.labels, eligible, 64)
    write_json(
        directory / "sampling.json",
        {
            "sampling_seed": SAMPLE_SEED,
            "method": "PCG64 choice without replacement, sorted within class",
            "train": {str(k): v.tolist() for k, v in training.items()},
            "test": {str(k): v.tolist() for k, v in testing.items()},
            "private_panel_train_indices": {str(k): v[:4].tolist() for k, v in training.items()},
            "correspondence": correspondence,
            "noise_realizations_per_source": NOISE_DRAWS,
            "diagnostic_noise_seed": "SeedSequence([20261207, split (train=0/test=1), index, severity, draw])",
            "resolution": 224,
            "dtype": "uint8",
            "labels": {"0": "normal", "1": "pneumonia"},
        },
    )
    panels = {
        int(index): [train.images[index, ..., 0]]
        for values in training.values()
        for index in values[:4]
    }
    rows = []
    for split_id, (split, samples, selection) in enumerate(
        (("train", train, training), ("test", test, testing))
    ):
        for label, indices in selection.items():
            for index in indices:
                source = samples.images[index, ..., 0]
                rows.append(
                    {
                        "split": split,
                        "source": "original",
                        "true_class": label,
                        "index": index,
                        "corruption": "original",
                        "severity": 0,
                        "draw": 0,
                        "noise_seed": None,
                        **image_statistics(source, source),
                        "exact_dynamic_match": None,
                        "dynamic_difference_mae": None,
                    }
                )
        for family in GAUSSIANS:
            for severity in range(1, 6):
                official = adapter.corrupted(family, severity).images if split_id else None
                for label, indices in selection.items():
                    for index in indices:
                        source = samples.images[index, ..., 0]
                        key = {
                            "split": split,
                            "true_class": label,
                            "index": index,
                            "corruption": family,
                            "severity": severity,
                        }
                        for draw in range(NOISE_DRAWS if family == "gaussian_noise" else 1):
                            seed = diagnostic_seed(split_id, int(index), severity, draw)
                            altered = provider.apply(
                                provider.bind(np.random.RandomState(seed)),
                                source[..., None],
                                family,
                                severity,
                            )[..., 0]
                            clipping = (
                                noise_before_clip(source, NOISE_SD[severity - 1], seed)
                                if family == "gaussian_noise"
                                else None
                            )
                            rows.append(
                                {
                                    **key,
                                    "source": "dynamic",
                                    "draw": draw,
                                    "noise_seed": seed if clipping is not None else None,
                                    **image_statistics(source, altered, clipping),
                                    "exact_dynamic_match": None,
                                    "dynamic_difference_mae": None,
                                }
                            )
                            if not split_id and draw == 0 and index in panels:
                                panels[int(index)].append(altered)
                        if official is not None:
                            published = official[index, ..., 0]
                            exact = (
                                None
                                if clipping is not None
                                else int(np.array_equal(altered, published))
                            )
                            mae = (
                                None
                                if exact is None
                                else float(
                                    np.abs(altered.astype(np.int16) - published).mean() / 255
                                )
                            )
                            rows.append(
                                {
                                    **key,
                                    "source": "published",
                                    "draw": 0,
                                    "noise_seed": None,
                                    **image_statistics(source, published),
                                    "exact_dynamic_match": exact,
                                    "dynamic_difference_mae": mae,
                                }
                            )
    grouping = ("split", "source", "true_class", "corruption", "severity")
    sources = aggregate_rows(rows, (*grouping, "index"))
    emit(directory, "image_realizations", rows)
    emit(directory, "image_source_statistics", sources)
    emit(directory, "image_summary", aggregate_rows(sources, grouping))
    release_pipeline_followup(provider, adapter, test, testing, directory)
    return training, panels
