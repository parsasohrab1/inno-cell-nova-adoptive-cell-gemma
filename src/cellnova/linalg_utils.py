"""Small linear-algebra helpers used by the CAMLC blocks."""

from __future__ import annotations

import numpy as np


def ridge_solve(design: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    """Ridge map from design (n × p) onto target (n × k) or (n,).

    Returns coefficients with shape (p × k) or (p,).
    """
    matrix = np.asarray(design, dtype=float)
    response = np.asarray(target, dtype=float)
    single = response.ndim == 1
    if single:
        response = response[:, None]
    gram = matrix.T @ matrix
    gram.flat[:: gram.shape[0] + 1] += lam
    coef = np.linalg.solve(gram, matrix.T @ response)
    return coef[:, 0] if single else coef


def r2_score(y: np.ndarray, design: np.ndarray) -> float:
    """Ordinary least-squares R² of y on design, with an intercept column."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(design, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) <= x.shape[1] + 1:
        return 0.0
    x1 = np.column_stack([np.ones(len(y)), x])
    coef, _, _, _ = np.linalg.lstsq(x1, y, rcond=None)
    pred = x1 @ coef
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst < 1e-12:
        return 0.0
    return float(1.0 - np.sum((y - pred) ** 2) / sst)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(a @ b / denom)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    result = spearmanr(a, b)
    value = getattr(result, "correlation", None)
    if value is None:
        value = result.statistic
    return float(value)
