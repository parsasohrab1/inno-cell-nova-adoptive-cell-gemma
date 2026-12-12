"""Subsystem 7 — Uncertainty and Applicability.

Two scores are computed without destination tumor labels:

* Mahalanobis distance of the calibrated biological state from the source cloud.
* Residual energy outside the source biological subspace, which is how a novel
  program is caught when it was never spanned by the encoder.

Split-conformal intervals use destination reference controls that were not used
to estimate the technical map or the assay offset. Scores are locally scaled
by the applicability score so intervals widen as a cell leaves the source support.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

from cellnova.protocol import CONFORMAL_ALPHA, OOD_SOURCE_QUANTILE


@dataclass
class ApplicabilityModel:
    mean: np.ndarray
    precision: np.ndarray
    residual_scale: float
    distance_scale: float
    threshold: float
    conformal_q: float
    alpha: float = CONFORMAL_ALPHA

    def distance(self, latent: np.ndarray) -> np.ndarray:
        delta = latent - self.mean
        mahal = np.einsum("ij,jk,ik->i", delta, self.precision, delta)
        return np.sqrt(np.maximum(mahal, 0.0))

    def score(self, latent: np.ndarray, residual: np.ndarray) -> np.ndarray:
        distance = self.distance(latent) / max(self.distance_scale, 1e-6)
        residual_term = residual / max(self.residual_scale, 1e-6)
        return distance + residual_term

    def intervals(self, yhat: np.ndarray, applicability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sigma = 0.25 + applicability
        half = self.conformal_q * sigma
        return yhat - half, yhat + half


def split_conformal_bounds(
    yhat_cal: np.ndarray,
    y_cal: np.ndarray,
    score_cal: np.ndarray,
    yhat_test: np.ndarray,
    score_test: np.ndarray,
    alpha: float = CONFORMAL_ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Local split-conformal intervals. `score_*` must not depend on the outcome."""
    sigma_cal = 0.25 + np.asarray(score_cal, dtype=float)
    sigma_test = 0.25 + np.asarray(score_test, dtype=float)
    scores = np.abs(np.asarray(y_cal, dtype=float) - np.asarray(yhat_cal, dtype=float))
    scores = scores / np.maximum(sigma_cal, 1e-6)
    n = len(scores)
    yhat_test = np.asarray(yhat_test, dtype=float)
    if n == 0:
        empty = np.full(len(yhat_test), np.nan)
        return empty, empty
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    quantile = float(np.sort(scores)[rank - 1])
    half = quantile * sigma_test
    return yhat_test - half, yhat_test + half


def fit_applicability(
    source_latent: np.ndarray,
    source_residual: np.ndarray,
    control_latent: np.ndarray,
    control_residual: np.ndarray,
    control_abs_error: np.ndarray,
    alpha: float = CONFORMAL_ALPHA,
) -> ApplicabilityModel:
    lw = LedoitWolf().fit(source_latent)
    precision = np.linalg.pinv(lw.covariance_)
    mean = np.asarray(lw.location_, dtype=float)
    probe = ApplicabilityModel(
        mean=mean,
        precision=precision,
        residual_scale=1.0,
        distance_scale=1.0,
        threshold=0.0,
        conformal_q=0.0,
        alpha=alpha,
    )
    source_distance = probe.distance(source_latent)
    distance_scale = float(np.median(source_distance))
    residual_scale = float(np.median(source_residual))
    probe.distance_scale = max(distance_scale, 1e-6)
    probe.residual_scale = max(residual_scale, 1e-6)
    source_score = probe.score(source_latent, source_residual)
    probe.threshold = float(np.quantile(source_score, OOD_SOURCE_QUANTILE))

    control_score = probe.score(control_latent, control_residual)
    sigma = 0.25 + control_score
    scores = np.asarray(control_abs_error, dtype=float) / np.maximum(sigma, 1e-6)
    n = len(scores)
    if n == 0:
        probe.conformal_q = float("inf")
        return probe
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    probe.conformal_q = float(np.sort(scores)[rank - 1])
    return probe
