"""Data contracts for the eight CellNova subsystems.

Ground-truth biology never appears on these objects. The evaluation harness
keeps sealed labels outside the model API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ExpressionBatch:
    """One cohort after the gateway and quality checks.

    `response` is present only for source training cells and destination
    reference controls. Evaluation batches must leave it as None.
    """

    name: str
    expression: np.ndarray
    factors: dict[str, np.ndarray]
    pair_id: np.ndarray
    gene_ids: list[str]
    cell_ids: np.ndarray
    response: np.ndarray | None = None
    matrix_kind: str = "log_normalized"
    provenance_id: str = ""
    qc_notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.expression.shape[0]
        if len(self.pair_id) != n or len(self.cell_ids) != n:
            raise ValueError(f"{self.name}: cell axis is inconsistent")
        for key, values in self.factors.items():
            if len(values) != n:
                raise ValueError(f"{self.name}: factor {key} length {len(values)} != {n}")
        if self.response is not None and len(self.response) != n:
            raise ValueError(f"{self.name}: response length does not match cells")

    @property
    def n_cells(self) -> int:
        return int(self.expression.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.expression.shape[1])


@dataclass
class DesignEncoder:
    levels: dict[str, list[str]]
    column_names: list[str]


@dataclass
class GateDecision:
    cohort_accepted: bool
    cell_accepted: np.ndarray
    reasons: list[str]
    diagnostics: dict[str, float]


@dataclass
class MethodOutput:
    """Predictions for one sealed evaluation cohort.

    `y_hat` is the internal score, including cells the gate would suppress.
    `released` is NaN wherever the product must not present a prediction.
    """

    name: str
    cell_ids: np.ndarray
    y_hat: np.ndarray
    released: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    ood_score: np.ndarray
    distance_score: np.ndarray
    residual_score: np.ndarray
    features: np.ndarray
    cell_accepted: np.ndarray
    cohort_accepted: bool
    reasons: list[str]
    source_prediction_mean: float
    diagnostics: dict[str, float] = field(default_factory=dict)
