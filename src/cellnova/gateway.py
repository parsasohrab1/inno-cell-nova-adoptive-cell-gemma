"""Subsystem 1 — Multi-Lab Data Gateway.

Builds a shared covariate design from laboratory, platform, protocol and batch
labels. Levels are learned only from cohorts the model is allowed to see
before evaluation, so a destination platform that never appears in reference
controls stays unseen.
"""

from __future__ import annotations

import hashlib

import numpy as np

from cellnova.types import DesignEncoder, ExpressionBatch

FACTORS = ("lab", "platform", "protocol", "batch")


def provenance_id(batch: ExpressionBatch) -> str:
    digest = hashlib.sha256()
    digest.update(batch.name.encode())
    digest.update(np.ascontiguousarray(batch.expression).tobytes())
    for key in FACTORS:
        if key in batch.factors:
            digest.update(str(list(batch.factors[key])).encode())
    return digest.hexdigest()[:12]


def fit_design(batches: list[ExpressionBatch]) -> DesignEncoder:
    levels: dict[str, list[str]] = {}
    column_names = []
    for factor in FACTORS:
        seen: set[str] = set()
        for batch in batches:
            if factor not in batch.factors:
                raise KeyError(f"{batch.name} is missing provenance factor '{factor}'")
            seen.update(str(value) for value in batch.factors[factor])
        ordered = sorted(seen)
        if len(ordered) < 1:
            raise ValueError(f"No levels observed for {factor}")
        levels[factor] = ordered
        for level in ordered[1:]:
            column_names.append(f"{factor}={level}")
    return DesignEncoder(levels=levels, column_names=column_names)


def transform_design(
    encoder: DesignEncoder, batch: ExpressionBatch
) -> tuple[np.ndarray, list[str]]:
    """Return the no-intercept design and any covariate levels outside support."""
    n = batch.n_cells
    columns = []
    unseen: set[str] = set()
    for factor in FACTORS:
        known = encoder.levels[factor]
        values = np.asarray([str(value) for value in batch.factors[factor]])
        for value in sorted(set(values.tolist())):
            if value not in known:
                unseen.add(f"{factor}={value}")
        for level in known[1:]:
            columns.append((values == level).astype(float))
    if not columns:
        return np.zeros((n, 0)), sorted(unseen)
    return np.column_stack(columns), sorted(unseen)


def align_genes(batch: ExpressionBatch, gene_ids: list[str]) -> ExpressionBatch:
    """Reorder or reject a cohort so every matrix shares the source gene index."""
    index = {gene: i for i, gene in enumerate(batch.gene_ids)}
    missing = [gene for gene in gene_ids if gene not in index]
    if missing:
        raise ValueError(f"{batch.name} is missing {len(missing)} genes, including {missing[:3]}")
    order = [index[gene] for gene in gene_ids]
    aligned = batch.expression[:, order]
    return ExpressionBatch(
        name=batch.name,
        expression=np.asarray(aligned, dtype=float),
        factors={key: np.asarray(values) for key, values in batch.factors.items()},
        pair_id=np.asarray(batch.pair_id),
        gene_ids=list(gene_ids),
        cell_ids=np.asarray(batch.cell_ids),
        response=None if batch.response is None else np.asarray(batch.response, dtype=float),
        matrix_kind=batch.matrix_kind,
        provenance_id=batch.provenance_id,
        qc_notes=list(batch.qc_notes),
    )
