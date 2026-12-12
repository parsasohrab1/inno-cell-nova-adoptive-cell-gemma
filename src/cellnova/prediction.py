"""Subsystem 6 — Drug Response Prediction.

The TRL5 breadboard predicts from the calibrated biological state with a ridge
model fit on source labels only. A foundation-model embedding can be appended
later through `extra_features`; this release does not load CellGemma weights
and does not treat a missing embedding as a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cellnova.protocol import LAM_RESPONSE


@dataclass
class ResponseModel:
    coefficient: np.ndarray
    train_rmse: float
    intercept_shift: float = 0.0

    def predict(self, latent: np.ndarray) -> np.ndarray:
        return latent @ self.coefficient + self.intercept_shift


def fit_response(latent: np.ndarray, response: np.ndarray, lam: float = LAM_RESPONSE) -> ResponseModel:
    design = np.column_stack([np.ones(len(latent)), latent])
    # Penalize slopes only. The intercept column is unpenalized by solving
    # the normal equations with a diagonal that skips the first entry.
    gram = design.T @ design
    penalty = lam * np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    coefficient = np.linalg.solve(gram + penalty, design.T @ response)
    fitted = design @ coefficient
    rmse = float(np.sqrt(np.mean((response - fitted) ** 2)))
    model = ResponseModel(coefficient=coefficient[1:], train_rmse=rmse, intercept_shift=float(coefficient[0]))
    return model


def fit_destination_offset(y_control: np.ndarray, yhat_control: np.ndarray) -> float:
    """Median residual on destination reference controls, applied as an assay offset."""
    if len(y_control) == 0:
        return 0.0
    return float(np.median(np.asarray(y_control) - np.asarray(yhat_control)))


def response_objective(model: ResponseModel, latent: np.ndarray, response: np.ndarray, lam: float = LAM_RESPONSE) -> float:
    residual = response - (latent @ model.coefficient + model.intercept_shift)
    return float(np.sum(residual**2) + lam * np.sum(model.coefficient**2))
