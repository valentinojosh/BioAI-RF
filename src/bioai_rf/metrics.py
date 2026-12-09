"""Condition-level classification, confidence and image-level uncertainty."""

import numpy as np
from sklearn.metrics import roc_auc_score


def validate_predictions(labels: np.ndarray, probabilities: np.ndarray) -> int:
    if probabilities.ndim != 2 or probabilities.shape[1] < 2 or probabilities.dtype.kind != "f":
        raise ValueError("Expected a floating-point probability matrix with at least two classes")
    classes = probabilities.shape[1]
    if (
        labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or not len(labels)
        or not np.isin(labels, np.arange(classes)).all()
    ):
        raise ValueError("Predictions require a nonempty array of valid class labels")
    if probabilities.shape != (len(labels), classes) or (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid prediction probabilities")
    return classes


def ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(values[mask].mean()) if mask.any() else None


def confusion(labels: np.ndarray, predicted: np.ndarray, classes: int) -> np.ndarray:
    return np.bincount(classes * labels + predicted, minlength=classes**2).reshape(classes, classes)


def calibration_bins(
    confidence: np.ndarray, correct: np.ndarray, bins: int
) -> tuple[float, list[dict]]:
    edges = np.arange(bins + 1, dtype=np.float64) / bins
    indices = np.searchsorted(edges[1:-1], confidence, side="right")
    rows, ece = [], 0.0
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        average = masked_mean(confidence, mask)
        accuracy = masked_mean(correct, mask)
        if count:
            ece += count * abs(average - accuracy) / len(confidence)
        rows.append(
            dict(
                lower=float(edges[index]),
                upper=float(edges[index + 1]),
                n=count,
                confidence=average,
                accuracy=accuracy,
            )
        )
    return ece, rows


def classification(
    labels: np.ndarray, probabilities: np.ndarray, positive_class: int | None
) -> tuple[dict, np.ndarray]:
    classes = probabilities.shape[1]
    predicted = probabilities.argmax(axis=1)
    matrix = confusion(labels, predicted, classes)
    support = matrix.sum(axis=1)
    present = (support > 0).all()
    scores = {
        "accuracy": float((labels == predicted).mean()),
        "balanced_accuracy": float((matrix.diagonal() / support).mean()) if present else None,
        "auroc": None,
    }
    if classes == 2 and positive_class is not None:
        p, n = positive_class, 1 - positive_class
        tn, fp, fn, tp = (int(matrix[i, j]) for i, j in ((n, n), (n, p), (p, n), (p, p)))
        scores.update(
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            true_normal=tn + fp,
            true_pneumonia=fn + tp,
            predicted_normal=tn + fn,
            predicted_pneumonia=fp + tp,
            sensitivity=ratio(tp, tp + fn),
            specificity=ratio(tn, tn + fp),
            precision=ratio(tp, tp + fp),
            f1=ratio(2 * tp, 2 * tp + fp + fn),
        )
        if present:
            scores["auroc"] = float(roc_auc_score(labels == p, probabilities[:, p]))
    elif present and classes > 2:
        scores["auroc"] = float(
            roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
        )
    return scores, matrix


def summarize(
    labels: np.ndarray,
    probabilities: np.ndarray,
    positive_class: int | None,
    bins: int,
    threshold: float,
) -> tuple[dict, dict]:
    classes = validate_predictions(labels, probabilities)
    scores, matrix = classification(labels, probabilities, positive_class)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1).astype(np.float64)
    correct = labels == predicted
    high = confidence >= threshold
    high_errors = int((high & ~correct).sum())
    ece, calibration = calibration_bins(confidence, correct, bins)
    p = positive_class
    brier = (
        (probabilities[:, p] - (labels == p)) ** 2
        if classes == 2 and p is not None
        else ((probabilities - np.eye(classes)[labels]) ** 2).sum(axis=1)
    )
    scores.update(
        n=len(labels),
        mean_confidence=float(confidence.mean()),
        correct_confidence=masked_mean(confidence, correct),
        incorrect_confidence=masked_mean(confidence, ~correct),
        confidence_accuracy_gap=float(confidence.mean() - correct.mean()),
        ece=ece,
        brier=float(brier.mean()),
        negative_log_likelihood=float(
            -np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-15, 1)).mean()
        ),
        high_confidence_errors=high_errors,
        high_confidence_n=int(high.sum()),
        high_confidence_error_frequency=high_errors / len(labels),
        high_confidence_error_rate=ratio(high_errors, int(high.sum())),
        high_confidence_coverage=float(high.mean()),
        high_confidence_fraction_of_errors=ratio(high_errors, int((~correct).sum())),
    )
    detail = {
        "class_counts": matrix.sum(axis=1).tolist(),
        "confusion_matrix": matrix.tolist(),
        "calibration_bins": calibration,
    }
    return scores, detail


ROBUSTNESS_METRICS = {
    "accuracy": 100,
    "balanced_accuracy": 100,
    "auroc": 1,
    "mean_confidence": 100,
    "ece": 100,
    "brier": 1,
    "confidence_accuracy_gap": 100,
    "high_confidence_error_frequency": 100,
}


def deltas(clean: dict, degraded: dict) -> dict:
    result = {}
    for name, scale in ROBUSTNESS_METRICS.items():
        suffix = "_pp" if scale == 100 else ""
        a, b = clean[name], degraded[name]
        result[f"delta_{name}{suffix}"] = None if a is None or b is None else (b - a) * scale
    return result


def paired_summary(clean: np.ndarray, degraded: np.ndarray, labels: np.ndarray) -> dict:
    a, b = clean.argmax(axis=1), degraded.argmax(axis=1)
    clean_correct, degraded_correct = a == labels, b == labels
    return {
        "clean_correct_to_incorrect": int((clean_correct & ~degraded_correct).sum()),
        "clean_incorrect_to_correct": int((~clean_correct & degraded_correct).sum()),
        "prediction_agreement_with_clean": float((a == b).mean()),
        "mean_confidence_change_pp": float((degraded.max(axis=1) - clean.max(axis=1)).mean() * 100),
    }


def bootstrap(
    labels: np.ndarray,
    probabilities: np.ndarray,
    replicates: int,
    seed: int,
    *,
    clean: np.ndarray | None = None,
) -> dict:
    if not replicates:
        return {}
    rng = np.random.default_rng(seed)
    distributions: dict[str, list[np.ndarray]] = {}
    classes = probabilities.shape[1]

    def estimates(probs: np.ndarray, indices: np.ndarray) -> dict[str, np.ndarray]:
        correct = (probs.argmax(axis=1) == labels)[indices]
        confidence = probs.max(axis=1)[indices]
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = [
                (correct & (group := labels[indices] == c)).sum(axis=1) / group.sum(axis=1)
                for c in range(classes)
            ]
        return {
            "accuracy": correct.mean(axis=1),
            "balanced_accuracy": np.mean(rates, axis=0),
            "mean_confidence": confidence.mean(axis=1),
            "confidence_accuracy_gap": (confidence - correct).mean(axis=1),
        }

    for start in range(0, replicates, 128):
        indices = rng.integers(len(labels), size=(min(128, replicates - start), len(labels)))
        values = estimates(probabilities, indices)
        if clean is not None:
            baseline = estimates(clean, indices)
            values.update(
                {f"delta_{key}_pp": 100 * (value - baseline[key]) for key, value in values.items()}
            )
        for name, value in values.items():
            distributions.setdefault(name, []).append(value)
    result = {}
    for name, blocks in distributions.items():
        values = np.concatenate(blocks)
        finite = values[np.isfinite(values)]
        result[name] = {
            "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
            "valid_replicates": len(finite),
        }
    return result
