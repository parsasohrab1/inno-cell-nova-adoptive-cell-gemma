"""Subsystem 8 support — Adaptive Acceptance Gate.

The gate is a hard constraint on release, not a soft penalty. Cohort-level
failure suppresses every prediction. Cell-level failure suppresses only the
cells outside support, which is how a mixed organoid can return results for
the known fraction and abstain on a novel subpopulation.
"""

from __future__ import annotations

import numpy as np

from cellnova.protocol import (
    MAX_ANCHOR_DISTANCE_RATIO,
    MAX_COHORT_OOD_FRACTION,
    MAX_RESIDUAL_TECH_R2,
    MIN_ANCHOR_DISTANCE_DROP,
    MIN_ANCHOR_PAIRS,
    MIN_CONFORMAL_CONTROLS,
    MIN_OFFSET_CONTROLS,
    MIN_PAIR_CONCORDANCE,
)
from cellnova.types import GateDecision


def decide_release(
    *,
    unseen: list[str],
    n_pairs: int,
    n_offset: int,
    n_conformal: int,
    pair_concordance: float,
    residual_tech_r2: float,
    distance_before: float,
    distance_after: float,
    cell_scores: np.ndarray,
    score_threshold: float,
) -> GateDecision:
    reasons: list[str] = []
    if unseen:
        reasons.append("UNSEEN_COVARIATE:" + ",".join(unseen))
    if n_pairs < MIN_ANCHOR_PAIRS:
        reasons.append("INSUFFICIENT_ANCHORS")
    if n_offset < MIN_OFFSET_CONTROLS:
        reasons.append("INSUFFICIENT_OFFSET_CONTROLS")
    if n_conformal < MIN_CONFORMAL_CONTROLS:
        reasons.append("INSUFFICIENT_CALIBRATION")
    if not np.isfinite(score_threshold):
        reasons.append("NO_APPLICABILITY_THRESHOLD")
    if not np.isfinite(pair_concordance) or pair_concordance < MIN_PAIR_CONCORDANCE:
        reasons.append("ANCHOR_CONCORDANCE_LOW")
    if not np.isfinite(residual_tech_r2) or residual_tech_r2 > MAX_RESIDUAL_TECH_R2:
        reasons.append("TECHNICAL_RESIDUAL_HIGH")

    distance_ratio = distance_after / max(distance_before, 1e-6)
    drop = 1.0 - distance_ratio
    if distance_before >= 0.5 and drop < MIN_ANCHOR_DISTANCE_DROP:
        reasons.append("ANCHOR_DISTANCE_NOT_REDUCED")
    if distance_ratio > MAX_ANCHOR_DISTANCE_RATIO:
        reasons.append("ANCHOR_DISTANCE_INCREASED")

    cell_ood = cell_scores > score_threshold
    ood_fraction = float(np.mean(cell_ood)) if len(cell_ood) else 1.0
    if ood_fraction > MAX_COHORT_OOD_FRACTION:
        reasons.append("OOD_FRACTION_HIGH")

    cohort_accepted = not reasons
    cell_accepted = np.ones(len(cell_scores), dtype=bool)
    if not cohort_accepted:
        cell_accepted[:] = False
    else:
        cell_accepted = ~cell_ood
        if np.any(cell_ood):
            reasons.append("CELL_OOD")

    diagnostics = {
        "n_pairs": float(n_pairs),
        "n_offset": float(n_offset),
        "n_conformal": float(n_conformal),
        "pair_concordance": float(pair_concordance) if np.isfinite(pair_concordance) else -1.0,
        "residual_tech_r2": float(residual_tech_r2) if np.isfinite(residual_tech_r2) else -1.0,
        "distance_before": float(distance_before) if np.isfinite(distance_before) else -1.0,
        "distance_after": float(distance_after) if np.isfinite(distance_after) else -1.0,
        "distance_ratio": float(distance_ratio) if np.isfinite(distance_ratio) else -1.0,
        "ood_fraction": ood_fraction,
        "score_threshold": float(score_threshold),
    }
    return GateDecision(
        cohort_accepted=cohort_accepted,
        cell_accepted=cell_accepted,
        reasons=reasons,
        diagnostics=diagnostics,
    )
