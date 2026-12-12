"""Subsystem 3 — Technical-Biological Drift Decomposition.

Technical effects are identified only from paired biological reference
controls: the same reference state measured under two provenance settings.
Differencing cancels the shared biological state, so a real tumor-state
change that is absent from the controls is not absorbed into the technical map.

    Δx = ΔC B + e
    J_tech(B) = ||ΔX − ΔC B||²_F + λ ||B||²_F
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cellnova.linalg_utils import r2_score, ridge_solve
from cellnova.protocol import LAM_TECHNICAL


@dataclass
class TechnicalModel:
    coefficient: np.ndarray  # p × genes
    pair_distance_before: float
    pair_distance_after: float
    n_pairs: int
    objective: float


def pathway_scores(expression: np.ndarray, pathway_gene_sets: list[list[int]]) -> np.ndarray:
    columns = []
    for genes in pathway_gene_sets:
        if not genes:
            raise ValueError("Pathway gene set is empty")
        columns.append(expression[:, genes].mean(axis=1))
    return np.column_stack(columns)


def matched_pair_indices(
    pair_id: np.ndarray,
    lab: np.ndarray,
    source_lab: str,
) -> tuple[np.ndarray, np.ndarray]:
    source_rows: dict[str, int] = {}
    target_rows: dict[str, int] = {}
    for index, (pair, site) in enumerate(zip(pair_id, lab)):
        if int(pair) < 0:
            continue
        key = str(int(pair))
        if str(site) == source_lab:
            source_rows[key] = index
        else:
            target_rows[key] = index
    shared = sorted(set(source_rows) & set(target_rows), key=int)
    if not shared:
        empty = np.zeros(0, dtype=int)
        return empty, empty
    src_idx = np.asarray([source_rows[key] for key in shared], dtype=int)
    tgt_idx = np.asarray([target_rows[key] for key in shared], dtype=int)
    return src_idx, tgt_idx


def _pair_tables(
    expression: np.ndarray,
    design: np.ndarray,
    pair_id: np.ndarray,
    lab: np.ndarray,
    source_lab: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    src_idx, tgt_idx = matched_pair_indices(pair_id, lab, source_lab)
    if len(src_idx) == 0:
        empty = np.zeros((0, expression.shape[1]))
        return empty, np.zeros((0, design.shape[1])), empty, empty
    x_src = expression[src_idx]
    x_tgt = expression[tgt_idx]
    d_x = x_tgt - x_src
    d_c = design[tgt_idx] - design[src_idx]
    return d_x, d_c, x_src, x_tgt


def fit_technical(
    expression: np.ndarray,
    design: np.ndarray,
    pair_id: np.ndarray,
    lab: np.ndarray,
    source_lab: str,
    lam: float = LAM_TECHNICAL,
) -> TechnicalModel:
    d_x, d_c, x_src, x_tgt = _pair_tables(expression, design, pair_id, lab, source_lab)
    n_pairs = d_x.shape[0]
    n_genes = expression.shape[1]
    n_cov = design.shape[1]
    if n_pairs < 2 or n_cov == 0:
        return TechnicalModel(
            coefficient=np.zeros((n_cov, n_genes)),
            pair_distance_before=float("nan"),
            pair_distance_after=float("nan"),
            n_pairs=n_pairs,
            objective=float("inf"),
        )
    coefficient = ridge_solve(d_c, d_x, lam)
    corrected_delta = d_x - d_c @ coefficient
    before = float(np.mean(np.linalg.norm(x_tgt - x_src, axis=1)))
    after = float(np.mean(np.linalg.norm(corrected_delta, axis=1)))
    objective = float(np.sum(corrected_delta**2) + lam * np.sum(coefficient**2))
    return TechnicalModel(
        coefficient=coefficient,
        pair_distance_before=before,
        pair_distance_after=after,
        n_pairs=n_pairs,
        objective=objective,
    )


def remove_technical(expression: np.ndarray, design: np.ndarray, model: TechnicalModel) -> np.ndarray:
    if model.coefficient.size == 0:
        return np.array(expression, dtype=float, copy=True)
    return expression - design @ model.coefficient


def residual_technical_r2(
    scores_delta: np.ndarray,
    design_delta: np.ndarray,
) -> float:
    """How much paired pathway difference is still linear in the technical contrast."""
    if scores_delta.shape[0] < design_delta.shape[1] + 2:
        return 1.0
    values = [r2_score(scores_delta[:, column], design_delta) for column in range(scores_delta.shape[1])]
    return float(np.mean(values))
