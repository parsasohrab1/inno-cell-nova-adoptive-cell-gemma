"""Subsystem 5 — Target-Site Calibration.

Reference pairs that remain after technical removal still differ by a small
scale or protocol residue. A shrinkage affine map sends the destination
biological state toward the matched source state, with a penalty that holds
the map near the identity when the controls are few.

    J_cal(A, b) = ||Z_src − (Z_tgt Aᵀ + 1 bᵀ)||²_F + τ ||A − I||²_F + τ ||b||²
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cellnova.protocol import TAU_AFFINE


@dataclass
class AffineCalibrator:
    """Row-vector map z ↦ z @ matrix + offset, with matrix shaped k × k."""

    matrix: np.ndarray
    offset: np.ndarray
    n_pairs: int
    objective: float

    def apply(self, latent: np.ndarray) -> np.ndarray:
        return latent @ self.matrix + self.offset


def _paired_means(
    latent: np.ndarray,
    pair_id: np.ndarray,
    lab: np.ndarray,
    source_lab: str,
) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[tuple[str, str], list[np.ndarray]] = {}
    for row, pair, site in zip(latent, pair_id, lab):
        if int(pair) < 0:
            continue
        key = (str(int(pair)), "src" if str(site) == source_lab else "tgt")
        buckets.setdefault(key, []).append(row)
    shared = sorted(
        {pair for pair, _side in buckets if (pair, "src") in buckets and (pair, "tgt") in buckets},
        key=int,
    )
    if not shared:
        width = latent.shape[1]
        return np.zeros((0, width)), np.zeros((0, width))
    src = np.vstack([np.mean(buckets[(pair, "src")], axis=0) for pair in shared])
    tgt = np.vstack([np.mean(buckets[(pair, "tgt")], axis=0) for pair in shared])
    return src, tgt


def fit_affine(
    latent: np.ndarray,
    pair_id: np.ndarray,
    lab: np.ndarray,
    source_lab: str,
    tau: float = TAU_AFFINE,
) -> AffineCalibrator:
    z_src, z_tgt = _paired_means(latent, pair_id, lab, source_lab)
    width = latent.shape[1]
    identity = np.eye(width)
    if z_src.shape[0] < 2:
        return AffineCalibrator(matrix=identity, offset=np.zeros(width), n_pairs=int(z_src.shape[0]), objective=0.0)
    design = np.column_stack([z_tgt, np.ones(len(z_tgt))])
    # theta is (k+1) × k. The identity prior is applied to the slope block only.
    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += tau
    target = design.T @ z_src
    target[:-1] += tau * identity
    theta = np.linalg.solve(gram, target)
    matrix = theta[:-1]
    offset = theta[-1]
    fitted = z_tgt @ matrix + offset
    residual = float(np.sum((z_src - fitted) ** 2))
    penalty = float(tau * (np.sum((matrix - identity) ** 2) + np.sum(offset**2)))
    return AffineCalibrator(
        matrix=matrix,
        offset=offset,
        n_pairs=int(z_src.shape[0]),
        objective=residual + penalty,
    )
