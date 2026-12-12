"""Subsystem 2 — Data Quality and Provenance."""

from __future__ import annotations

import numpy as np

from cellnova.gateway import provenance_id
from cellnova.types import ExpressionBatch


def log1p_cpm(counts: np.ndarray, scale: float = 1e4) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError("Count matrices cannot contain negative values")
    library = counts.sum(axis=1, keepdims=True)
    library = np.maximum(library, 1.0)
    return np.log1p(counts / library * scale)


def apply_quality(
    batch: ExpressionBatch,
    mito_fraction: np.ndarray | None = None,
    max_mito: float = 0.20,
    min_library: float = 1.0,
) -> ExpressionBatch:
    """Drop failed cells, normalize counts, and stamp a provenance id.

    Log-normalized inputs are left on their existing scale. Count inputs are
    converted with log1p-CPM. Mitochondrial fraction is an external QC metric
    supplied by the gateway, not estimated from the expression block itself.
    """
    expression = np.asarray(batch.expression, dtype=float)
    notes = list(batch.qc_notes)
    kind = batch.matrix_kind
    keep = np.ones(expression.shape[0], dtype=bool)
    if kind == "counts":
        if np.any(expression < 0):
            raise ValueError("Count matrices cannot contain negative values")
        keep &= expression.sum(axis=1) >= min_library
        expression = log1p_cpm(expression)
        kind = "log_normalized"
        notes.append("log1p-CPM normalization applied")
    elif kind != "log_normalized":
        raise ValueError(f"Unsupported matrix_kind '{kind}'")

    if not np.isfinite(expression).all():
        raise ValueError(f"{batch.name} contains non-finite expression values")

    if mito_fraction is not None:
        mito = np.asarray(mito_fraction, dtype=float)
        if len(mito) != len(keep):
            raise ValueError("mito_fraction length does not match cells")
        dropped = int(np.sum(mito > max_mito))
        keep &= mito <= max_mito
        if dropped:
            notes.append(f"dropped {dropped} cells with mito fraction > {max_mito}")

    def take(values: np.ndarray | None) -> np.ndarray | None:
        if values is None:
            return None
        return np.asarray(values)[keep]

    factors = {key: np.asarray(values)[keep] for key, values in batch.factors.items()}
    cleaned = ExpressionBatch(
        name=batch.name,
        expression=expression[keep],
        factors=factors,
        pair_id=np.asarray(batch.pair_id)[keep],
        gene_ids=list(batch.gene_ids),
        cell_ids=np.asarray(batch.cell_ids)[keep],
        response=take(batch.response),
        matrix_kind=kind,
        qc_notes=notes,
    )
    cleaned.provenance_id = provenance_id(cleaned)
    return cleaned
