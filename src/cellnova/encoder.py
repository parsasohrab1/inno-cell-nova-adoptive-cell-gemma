"""Subsystem 4 — Tumor Biological State Encoder.

Principal components are fit on source cells after technical removal.
A component is kept when it tracks a curated biological program at least as
strongly as it tracks provenance covariates. Components that exist only as
platform remnants are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cellnova.linalg_utils import pearson, r2_score
from cellnova.protocol import MIN_COMPONENTS, N_COMPONENTS


@dataclass
class BiologicalEncoder:
    mean: np.ndarray
    components: np.ndarray  # k × genes
    kept_source_correlation: float


def fit_encoder(
    source_expression: np.ndarray,
    source_design: np.ndarray,
    source_scores: np.ndarray,
    n_components: int = N_COMPONENTS,
) -> BiologicalEncoder:
    mean = source_expression.mean(axis=0)
    centered = source_expression - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_components, vt.shape[0], max(centered.shape[0] - 1, 1))
    candidates = vt[:k]
    latent = centered @ candidates.T
    keep: list[int] = []
    bio_corrs: list[float] = []
    for index in range(k):
        column = latent[:, index]
        bio_corr = max(
            (abs(pearson(column, source_scores[:, pathway])) for pathway in range(source_scores.shape[1])),
            default=0.0,
        )
        tech_r2 = r2_score(column, source_design) if source_design.shape[1] else 0.0
        bio_corrs.append(bio_corr)
        if bio_corr + 1e-8 >= np.sqrt(max(tech_r2, 0.0)):
            keep.append(index)
    if len(keep) < MIN_COMPONENTS:
        order = np.argsort(bio_corrs)[::-1]
        keep = sorted(int(index) for index in order[: min(MIN_COMPONENTS, k)])
    components = candidates[keep]
    kept_corr = float(np.mean([bio_corrs[index] for index in keep])) if keep else 0.0
    return BiologicalEncoder(mean=mean, components=components, kept_source_correlation=kept_corr)


def transform_encoder(expression: np.ndarray, encoder: BiologicalEncoder) -> np.ndarray:
    centered = expression - encoder.mean
    return centered @ encoder.components.T


def reconstruction_error(expression: np.ndarray, latent: np.ndarray, encoder: BiologicalEncoder) -> np.ndarray:
    reconstructed = latent @ encoder.components + encoder.mean
    return np.linalg.norm(expression - reconstructed, axis=1)
