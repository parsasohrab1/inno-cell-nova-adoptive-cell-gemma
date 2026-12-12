"""Scoring utilities. Ground truth is an argument, never imported from the model."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cellnova.linalg_utils import r2_score, safe_spearman


def _finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for array in arrays:
        mask &= np.isfinite(np.asarray(array, dtype=float))
    return mask


def classification_scores(y: np.ndarray, yhat: np.ndarray, threshold: float) -> tuple[float, float]:
    mask = _finite_mask(y, yhat)
    if mask.sum() < 8:
        return float("nan"), float("nan")
    labels = (y[mask] >= threshold).astype(int)
    scores = yhat[mask]
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def calibration_error(y: np.ndarray, yhat: np.ndarray, n_bins: int = 8) -> float:
    mask = _finite_mask(y, yhat)
    y = y[mask]
    yhat = yhat[mask]
    if len(y) < n_bins * 2:
        return float("nan")
    edges = np.quantile(yhat, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return float("nan")
    total = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        chosen = (yhat >= left) & (yhat <= right if right == edges[-1] else yhat < right)
        if not np.any(chosen):
            continue
        total += (chosen.sum() / len(y)) * abs(float(y[chosen].mean() - yhat[chosen].mean()))
    return float(total)


def interval_stats(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float]:
    mask = _finite_mask(y, lower, upper)
    if not np.any(mask):
        return float("nan"), float("nan")
    covered = (y[mask] >= lower[mask]) & (y[mask] <= upper[mask])
    width = float(np.mean(upper[mask] - lower[mask]))
    return float(np.mean(covered)), width


def shift_recovery(
    y_target: np.ndarray,
    yhat_target: np.ndarray,
    y_source_mean: float,
    yhat_source_mean: float,
) -> float:
    mask = _finite_mask(y_target, yhat_target)
    if mask.sum() < 8:
        return float("nan")
    true_shift = float(y_target[mask].mean() - y_source_mean)
    pred_shift = float(yhat_target[mask].mean() - yhat_source_mean)
    if abs(true_shift) < 0.4:
        return float("nan")
    return float(1.0 - abs(pred_shift - true_shift) / abs(true_shift))


def ood_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(scores)
    if mask.sum() < 8 or len(np.unique(labels[mask])) < 2:
        return float("nan")
    return float(roc_auc_score(labels[mask].astype(int), scores[mask]))


def metric_row(
    y: np.ndarray,
    yhat: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    resistance: np.ndarray,
    features: np.ndarray,
    kinds: np.ndarray,
    accepted: np.ndarray,
    source_y_mean: float,
    source_y_median: float,
    source_prediction_mean: float,
) -> dict[str, float]:
    known = kinds == "known"
    novel = kinds == "novel"

    def pack(mask: np.ndarray) -> dict[str, float]:
        if mask.sum() == 0:
            return {"rmse": float("nan"), "bias": float("nan"), "spearman": float("nan")}
        error = yhat[mask] - y[mask]
        finite = np.isfinite(error)
        if not np.any(finite):
            return {"rmse": float("nan"), "bias": float("nan"), "spearman": float("nan")}
        rmse = float(np.sqrt(np.mean(error[finite] ** 2)))
        bias = float(np.mean(error[finite]))
        spearman = safe_spearman(y[mask][finite], yhat[mask][finite])
        return {"rmse": rmse, "bias": bias, "spearman": float(spearman)}

    forced = pack(np.ones(len(y), dtype=bool))
    known_pack = pack(known)
    released_mask = accepted & np.isfinite(yhat)
    coverage, width = interval_stats(y[accepted], lower[accepted], upper[accepted]) if np.any(accepted) else (float("nan"), float("nan"))
    auroc, auprc = classification_scores(y, yhat, source_y_median)
    bio_mask = known & np.isfinite(resistance)
    bio_r2 = r2_score(resistance[bio_mask], features[bio_mask]) if bio_mask.sum() > features.shape[1] + 2 else float("nan")
    return {
        "rmse": forced["rmse"],
        "rmse_known": known_pack["rmse"],
        "bias": forced["bias"],
        "bias_known": known_pack["bias"],
        "spearman": forced["spearman"],
        "auroc": auroc,
        "auprc": auprc,
        "calibration_error": calibration_error(y, yhat),
        "coverage": coverage,
        "interval_width": width,
        "shift_recovery": shift_recovery(y[known] if np.any(known) else y, yhat[known] if np.any(known) else yhat, source_y_mean, source_prediction_mean),
        "bio_r2": bio_r2,
        "cell_accept_rate": float(np.mean(accepted)),
        "novel_abstain": float(np.mean(~accepted[novel])) if np.any(novel) else float("nan"),
        "known_abstain": float(np.mean(~accepted[known])) if np.any(known) else float("nan"),
        "mean_true": float(np.nanmean(y)),
        "mean_predicted": float(np.nanmean(yhat)),
        "n": float(len(y)),
        "n_released": float(np.sum(released_mask)),
    }
