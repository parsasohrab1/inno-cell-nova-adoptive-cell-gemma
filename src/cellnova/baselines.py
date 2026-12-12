"""Mechanistic proxies for the comparison classes named in the product brief.

These are not reimplementations of CSGDA, scTAPE or CRISP and they are not
those authors' code. Each proxy isolates the operation that class of method
uses: residualize on batch labels, align target moments to the source,
refit on a few destination labels, or align paired anchors in raw PCA space.
None of them reads sealed evaluation labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

from cellnova.calibration import fit_affine
from cellnova.gateway import align_genes, fit_design, transform_design
from cellnova.linalg_utils import ridge_solve
from cellnova.protocol import CONFORMAL_ALPHA, LAM_RESPONSE, N_COMPONENTS
from cellnova.types import ExpressionBatch, MethodOutput
from cellnova.uncertainty import split_conformal_bounds


@dataclass
class _Space:
    y_hat: np.ndarray
    features: np.ndarray
    score: np.ndarray
    source_prediction_mean: float
    lower: np.ndarray
    upper: np.ndarray


def _scale(source: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = source.mean(axis=0)
    std = source.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (source - mean) / std, (other - mean) / std


def _pca_project(source: np.ndarray, other: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = source.mean(axis=0)
    centered = source - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[: min(k, vt.shape[0])]
    return centered @ components.T, (other - mean) @ components.T


def _ridge_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(x_train)), x_train])
    gram = design.T @ design
    penalty = LAM_RESPONSE * np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    coefficient = np.linalg.solve(gram + penalty, design.T @ y_train)
    train_hat = design @ coefficient
    test_hat = np.column_stack([np.ones(len(x_test)), x_test]) @ coefficient
    return train_hat, test_hat


def _mahalanobis(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    model = LedoitWolf().fit(reference)
    precision = np.linalg.pinv(model.covariance_)
    delta = query - model.location_
    distance = np.einsum("ij,jk,ik->i", delta, precision, delta)
    return np.sqrt(np.maximum(distance, 0.0))


def _finish(
    name: str,
    evaluation: ExpressionBatch,
    space: _Space,
    extra: dict[str, float] | None = None,
) -> MethodOutput:
    n = len(space.y_hat)
    return MethodOutput(
        name=name,
        cell_ids=np.asarray(evaluation.cell_ids),
        y_hat=space.y_hat,
        released=np.array(space.y_hat, copy=True),
        lower=space.lower,
        upper=space.upper,
        ood_score=space.score,
        distance_score=space.score,
        residual_score=np.zeros(n),
        features=space.features,
        cell_accepted=np.ones(n, dtype=bool),
        cohort_accepted=True,
        reasons=[],
        source_prediction_mean=space.source_prediction_mean,
        diagnostics=extra or {},
    )


def _with_intervals(
    y_train: np.ndarray,
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    score_cal: np.ndarray,
    yhat_test: np.ndarray,
    score_test: np.ndarray,
    features: np.ndarray,
    source_mean: float,
) -> _Space:
    lower, upper = split_conformal_bounds(
        yhat_cal, y_cal, score_cal, yhat_test, score_test, CONFORMAL_ALPHA
    )
    return _Space(yhat_test, features, score_test, source_mean, lower, upper)


def predict_none(
    source: ExpressionBatch,
    evaluation: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
) -> MethodOutput:
    x_s, x_e = _scale(source.expression, evaluation.expression)
    _, x_c = _scale(source.expression, anchor_conformal.expression)
    y_s = np.asarray(source.response, dtype=float)
    y_c = np.asarray(anchor_conformal.response, dtype=float)
    train_hat, test_hat = _ridge_predict(x_s, y_s, x_e)
    _, cal_hat = _ridge_predict(x_s, y_s, x_c)
    score_s = _mahalanobis(x_s, x_s)
    score_e = _mahalanobis(x_s, x_e)
    score_c = _mahalanobis(x_s, x_c)
    # Rescale novelty so conformal weights stay on a common order of magnitude.
    scale = max(float(np.median(score_s)), 1e-6)
    space = _with_intervals(
        y_s, y_c, cal_hat, score_c / scale, test_hat, score_e / scale, x_e, float(np.mean(train_hat))
    )
    return _finish("none", evaluation, space)


def predict_combat(
    source: ExpressionBatch,
    anchor_fit: ExpressionBatch,
    anchor_offset: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
    evaluation: ExpressionBatch,
) -> MethodOutput:
    cohorts = [source, anchor_fit, anchor_offset, anchor_conformal, evaluation]
    encoder = fit_design(cohorts[:-1])
    blocks = []
    designs = []
    for cohort in cohorts:
        aligned = align_genes(cohort, source.gene_ids)
        design, unseen = transform_design(encoder, aligned)
        if unseen and cohort.name != evaluation.name:
            raise RuntimeError(f"Unexpected unseen covariate in {cohort.name}")
        design = np.column_stack([np.ones(aligned.n_cells), design])
        blocks.append(aligned.expression)
        designs.append(design)
    expression = np.vstack(blocks)
    design = np.vstack(designs)
    coefficient = ridge_solve(design, expression, 1.0)
    corrected = expression - design @ coefficient
    cuts = np.cumsum([len(block) for block in blocks])
    parts = np.split(corrected, cuts[:-1])
    y_s = np.asarray(source.response, dtype=float)
    y_c = np.asarray(anchor_conformal.response, dtype=float)
    train_hat, test_hat = _ridge_predict(parts[0], y_s, parts[4])
    _, cal_hat = _ridge_predict(parts[0], y_s, parts[3])
    score_s = _mahalanobis(parts[0], parts[0])
    scale = max(float(np.median(score_s)), 1e-6)
    space = _with_intervals(
        y_s,
        y_c,
        cal_hat,
        _mahalanobis(parts[0], parts[3]) / scale,
        test_hat,
        _mahalanobis(parts[0], parts[4]) / scale,
        parts[4],
        float(np.mean(train_hat)),
    )
    return _finish("combat", evaluation, space)


def predict_domain_align(
    source: ExpressionBatch,
    evaluation: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
) -> MethodOutput:
    z_s, z_e = _pca_project(source.expression, evaluation.expression, N_COMPONENTS)
    _, z_c = _pca_project(source.expression, anchor_conformal.expression, N_COMPONENTS)
    std_s = np.maximum(z_s.std(axis=0), 1e-6)
    std_e = np.maximum(z_e.std(axis=0), 1e-6)
    z_e_aligned = (z_e - z_e.mean(axis=0)) / std_e * std_s + z_s.mean(axis=0)
    std_c = np.maximum(z_c.std(axis=0), 1e-6)
    z_c_aligned = (z_c - z_c.mean(axis=0)) / std_c * std_s + z_s.mean(axis=0)
    y_s = np.asarray(source.response, dtype=float)
    y_c = np.asarray(anchor_conformal.response, dtype=float)
    train_hat, test_hat = _ridge_predict(z_s, y_s, z_e_aligned)
    _, cal_hat = _ridge_predict(z_s, y_s, z_c_aligned)
    score_s = _mahalanobis(z_s, z_s)
    scale = max(float(np.median(score_s)), 1e-6)
    space = _with_intervals(
        y_s,
        y_c,
        cal_hat,
        _mahalanobis(z_s, z_c_aligned) / scale,
        test_hat,
        _mahalanobis(z_s, z_e_aligned) / scale,
        z_e_aligned,
        float(np.mean(train_hat)),
    )
    return _finish("domain_align", evaluation, space)


def predict_transfer(
    source: ExpressionBatch,
    anchor_fit: ExpressionBatch,
    anchor_offset: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
    evaluation: ExpressionBatch,
) -> MethodOutput:
    pieces = [source, anchor_fit, anchor_offset, anchor_conformal]
    x_train = np.vstack([align_genes(piece, source.gene_ids).expression for piece in pieces])
    y_train = np.concatenate([np.asarray(piece.response, dtype=float) for piece in pieces])
    x_s, x_e = _scale(x_train, evaluation.expression)
    # Conformal controls are inside the training pool for this proxy, so the
    # interval is fit on source residuals only and is not a destination calibration.
    train_hat, test_hat = _ridge_predict(x_s, y_train, x_e)
    n_source = source.n_cells
    score_ref = _mahalanobis(x_s[:n_source], x_s[:n_source])
    scale = max(float(np.median(score_ref)), 1e-6)
    score_e = _mahalanobis(x_s[:n_source], x_e) / scale
    # Use the source slice of in-sample residuals as the conformal reference.
    # This proxy does not reserve a destination control split.
    source_abs_proxy_y = y_train[:n_source]
    source_hat = train_hat[:n_source]
    lower, upper = split_conformal_bounds(
        source_hat, source_abs_proxy_y, score_ref / scale, test_hat, score_e, CONFORMAL_ALPHA
    )
    space = _Space(test_hat, x_e, score_e, float(np.mean(source_hat)), lower, upper)
    return _finish("transfer", evaluation, space)


def predict_anchor_align(
    source: ExpressionBatch,
    anchor_fit: ExpressionBatch,
    evaluation: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
) -> MethodOutput:
    z_s, z_fit = _pca_project(source.expression, anchor_fit.expression, N_COMPONENTS)
    _, z_e = _pca_project(source.expression, evaluation.expression, N_COMPONENTS)
    _, z_c = _pca_project(source.expression, anchor_conformal.expression, N_COMPONENTS)
    source_lab_values, source_counts = np.unique(source.factors["lab"].astype(str), return_counts=True)
    source_lab = str(source_lab_values[int(np.argmax(source_counts))])
    affine = fit_affine(z_fit, anchor_fit.pair_id, anchor_fit.factors["lab"], source_lab)
    z_e_aligned = affine.apply(z_e)
    z_c_aligned = affine.apply(z_c)
    y_s = np.asarray(source.response, dtype=float)
    y_c = np.asarray(anchor_conformal.response, dtype=float)
    train_hat, test_hat = _ridge_predict(z_s, y_s, z_e_aligned)
    _, cal_hat = _ridge_predict(z_s, y_s, z_c_aligned)
    score_s = _mahalanobis(z_s, z_s)
    scale = max(float(np.median(score_s)), 1e-6)
    space = _with_intervals(
        y_s,
        y_c,
        cal_hat,
        _mahalanobis(z_s, z_c_aligned) / scale,
        test_hat,
        _mahalanobis(z_s, z_e_aligned) / scale,
        z_e_aligned,
        float(np.mean(train_hat)),
    )
    return _finish("anchor_align", evaluation, space)
