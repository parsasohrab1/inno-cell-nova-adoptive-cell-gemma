"""CAMLC execution order.

The five mechanisms are not a menu. They run as one block-coordinate
procedure, and a later block never reopens a sealed evaluation label:

1. Quality, gene alignment, provenance design.
2. Technical map from paired biological controls only.
3. Biological-state encoder on the technical residual.
4. Shrinkage affine map from destination controls into source state space.
5. Drug-response ridge on source labels, using the biological state only.
6. Destination assay offset on a control split that did not fit the map.
7. Local conformal applicability on a second control split.
8. Acceptance gate. Failed cohorts release no numeric prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cellnova.calibration import AffineCalibrator, fit_affine
from cellnova.decomposition import (
    TechnicalModel,
    fit_technical,
    matched_pair_indices,
    pathway_scores,
    remove_technical,
    residual_technical_r2,
)
from cellnova.encoder import BiologicalEncoder, fit_encoder, reconstruction_error, transform_encoder
from cellnova.gate import decide_release
from cellnova.gateway import DesignEncoder, align_genes, fit_design, transform_design
from cellnova.linalg_utils import safe_spearman
from cellnova.prediction import ResponseModel, fit_destination_offset, fit_response, response_objective
from cellnova.quality import apply_quality
from cellnova.types import ExpressionBatch, MethodOutput
from cellnova.uncertainty import ApplicabilityModel, fit_applicability


def _majority(values: np.ndarray) -> str:
    levels, counts = np.unique(np.asarray(values).astype(str), return_counts=True)
    return str(levels[int(np.argmax(counts))])


def _concordance(source_scores: np.ndarray, target_scores: np.ndarray) -> float:
    rhos = [
        safe_spearman(source_scores[:, column], target_scores[:, column])
        for column in range(source_scores.shape[1])
    ]
    finite = [value for value in rhos if np.isfinite(value)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


@dataclass
class CAMLCModel:
    gene_ids: list[str]
    pathway_gene_sets: list[list[int]]
    source_lab: str
    technical_coefficient: np.ndarray
    encoder: BiologicalEncoder
    affine: AffineCalibrator
    response: ResponseModel
    applicability: ApplicabilityModel
    destination_offset: float
    design_levels: dict[str, list[str]]
    design_columns: list[str]
    n_pairs: int
    n_offset: int
    n_conformal: int
    pair_concordance: float
    residual_tech_r2: float
    distance_before: float
    distance_after: float
    source_prediction_mean: float
    objective: dict[str, float]
    execution_log: list[str] = field(default_factory=list)
    qc_notes: list[str] = field(default_factory=list)

    def predict(self, batch: ExpressionBatch, mito_fraction: np.ndarray | None = None) -> MethodOutput:
        if batch.response is not None:
            raise RuntimeError(
                "Sealed evaluation batches cannot carry response labels into predict()."
            )
        log = list(self.execution_log)
        log.append("predict: quality")
        prepared = apply_quality(batch, mito_fraction=mito_fraction)
        prepared = align_genes(prepared, self.gene_ids)
        encoder = DesignEncoder(levels=self.design_levels, column_names=self.design_columns)
        design, unseen = transform_design(encoder, prepared)
        biological, latent, residual, distance, residual_term, combined = self._project(
            prepared.expression, design, apply_affine=True
        )
        del biological
        y_hat = self.response.predict(latent) + self.destination_offset
        lower, upper = self.applicability.intervals(y_hat, combined)
        log.append("predict: acceptance gate")
        decision = decide_release(
            unseen=unseen,
            n_pairs=self.n_pairs,
            n_offset=self.n_offset,
            n_conformal=self.n_conformal,
            pair_concordance=self.pair_concordance,
            residual_tech_r2=self.residual_tech_r2,
            distance_before=self.distance_before,
            distance_after=self.distance_after,
            cell_scores=combined,
            score_threshold=self.applicability.threshold,
        )
        released = np.array(y_hat, dtype=float, copy=True)
        released[~decision.cell_accepted] = np.nan
        lower_out = np.array(lower, dtype=float, copy=True)
        upper_out = np.array(upper, dtype=float, copy=True)
        lower_out[~decision.cell_accepted] = np.nan
        upper_out[~decision.cell_accepted] = np.nan
        return MethodOutput(
            name="camlc",
            cell_ids=np.asarray(prepared.cell_ids),
            y_hat=y_hat,
            released=released,
            lower=lower_out,
            upper=upper_out,
            ood_score=combined,
            distance_score=distance,
            residual_score=residual_term,
            features=latent,
            cell_accepted=decision.cell_accepted,
            cohort_accepted=decision.cohort_accepted,
            reasons=decision.reasons,
            source_prediction_mean=self.source_prediction_mean,
            diagnostics={**decision.diagnostics, "n_eval": float(prepared.n_cells)},
        )

    def _project(
        self,
        expression: np.ndarray,
        design: np.ndarray,
        apply_affine: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        biological = remove_technical(expression, design, _technical_view(self))
        latent_bio = transform_encoder(biological, self.encoder)
        residual = reconstruction_error(biological, latent_bio, self.encoder)
        latent = self.affine.apply(latent_bio) if apply_affine else latent_bio
        distance = self.applicability.distance(latent) / max(self.applicability.distance_scale, 1e-6)
        residual_term = residual / max(self.applicability.residual_scale, 1e-6)
        return biological, latent, residual, distance, residual_term, distance + residual_term


def _technical_view(model: CAMLCModel) -> TechnicalModel:
    return TechnicalModel(
        coefficient=model.technical_coefficient,
        pair_distance_before=model.distance_before,
        pair_distance_after=model.distance_after,
        n_pairs=model.n_pairs,
        objective=model.objective.get("technical", float("nan")),
    )


def fit_camlc(
    source: ExpressionBatch,
    anchor_fit: ExpressionBatch,
    anchor_offset: ExpressionBatch,
    anchor_conformal: ExpressionBatch,
    pathway_gene_sets: list[list[int]],
    mito: dict[str, np.ndarray] | None = None,
) -> CAMLCModel:
    if source.response is None or anchor_offset.response is None or anchor_conformal.response is None:
        raise ValueError("Source and destination control cohorts require response labels.")
    mito = mito or {}
    log = ["1. quality and provenance"]
    source_q = apply_quality(source, mito.get("source"))
    fit_q = apply_quality(anchor_fit, mito.get("anchor_fit"))
    offset_q = apply_quality(anchor_offset, mito.get("anchor_offset"))
    conformal_q = apply_quality(anchor_conformal, mito.get("anchor_conformal"))
    notes = source_q.qc_notes + fit_q.qc_notes + offset_q.qc_notes + conformal_q.qc_notes

    log.append("2. gene alignment and covariate design")
    gene_ids = list(source_q.gene_ids)
    fit_q = align_genes(fit_q, gene_ids)
    offset_q = align_genes(offset_q, gene_ids)
    conformal_q = align_genes(conformal_q, gene_ids)
    design_encoder = fit_design([source_q, fit_q, offset_q, conformal_q])
    source_design, source_unseen = transform_design(design_encoder, source_q)
    fit_design_matrix, fit_unseen = transform_design(design_encoder, fit_q)
    if source_unseen or fit_unseen:
        raise RuntimeError("Reference cohorts contain covariate levels missing from the design fit.")

    source_lab = _majority(source_q.factors["lab"])
    if _majority(offset_q.factors["lab"]) == source_lab or _majority(conformal_q.factors["lab"]) == source_lab:
        raise ValueError("Destination controls must be measured in a lab other than the source lab.")

    log.append("3. paired technical decomposition")
    technical = fit_technical(
        fit_q.expression,
        fit_design_matrix,
        fit_q.pair_id,
        fit_q.factors["lab"],
        source_lab,
    )
    source_bio = remove_technical(source_q.expression, source_design, technical)
    fit_bio = remove_technical(fit_q.expression, fit_design_matrix, technical)
    src_idx, tgt_idx = matched_pair_indices(fit_q.pair_id, fit_q.factors["lab"], source_lab)
    fit_scores = pathway_scores(fit_bio, pathway_gene_sets)
    concordance = _concordance(fit_scores[src_idx], fit_scores[tgt_idx]) if len(src_idx) else float("nan")
    design_delta = fit_design_matrix[tgt_idx] - fit_design_matrix[src_idx]
    score_delta = fit_scores[tgt_idx] - fit_scores[src_idx]
    tech_r2 = residual_technical_r2(score_delta, design_delta) if len(src_idx) else 1.0

    log.append("4. biological state encoder")
    source_scores = pathway_scores(source_bio, pathway_gene_sets)
    encoder = fit_encoder(source_bio, source_design, source_scores)
    source_latent = transform_encoder(source_bio, encoder)
    fit_latent = transform_encoder(fit_bio, encoder)

    log.append("5. shrinkage affine calibration")
    affine = fit_affine(fit_latent, fit_q.pair_id, fit_q.factors["lab"], source_lab)

    log.append("6. source response model")
    response = fit_response(source_latent, np.asarray(source_q.response, dtype=float))
    source_prediction_mean = float(np.mean(response.predict(source_latent)))

    log.append("7. destination assay offset")
    offset_design, _ = transform_design(design_encoder, offset_q)
    offset_bio = remove_technical(offset_q.expression, offset_design, technical)
    offset_latent = affine.apply(transform_encoder(offset_bio, encoder))
    offset_pred = response.predict(offset_latent)
    destination_offset = fit_destination_offset(np.asarray(offset_q.response, dtype=float), offset_pred)

    log.append("8. local conformal applicability")
    conformal_design, _ = transform_design(design_encoder, conformal_q)
    conformal_bio = remove_technical(conformal_q.expression, conformal_design, technical)
    conformal_pre = transform_encoder(conformal_bio, encoder)
    conformal_latent = affine.apply(conformal_pre)
    conformal_recon = reconstruction_error(conformal_bio, conformal_pre, encoder)
    conformal_pred = response.predict(conformal_latent) + destination_offset
    conformal_abs = np.abs(np.asarray(conformal_q.response, dtype=float) - conformal_pred)
    source_recon = reconstruction_error(source_bio, source_latent, encoder)
    applicability = fit_applicability(
        source_latent,
        source_recon,
        conformal_latent,
        conformal_recon,
        conformal_abs,
    )
    objective = {
        "technical": float(technical.objective),
        "calibration": float(affine.objective),
        "response": float(response_objective(response, source_latent, np.asarray(source_q.response, dtype=float))),
    }
    return CAMLCModel(
        gene_ids=gene_ids,
        pathway_gene_sets=[list(genes) for genes in pathway_gene_sets],
        source_lab=source_lab,
        technical_coefficient=technical.coefficient,
        encoder=encoder,
        affine=affine,
        response=response,
        applicability=applicability,
        destination_offset=float(destination_offset),
        design_levels=design_encoder.levels,
        design_columns=list(design_encoder.column_names),
        n_pairs=int(technical.n_pairs),
        n_offset=int(offset_q.n_cells),
        n_conformal=int(conformal_q.n_cells),
        pair_concordance=float(concordance),
        residual_tech_r2=float(tech_r2),
        distance_before=float(technical.pair_distance_before),
        distance_after=float(technical.pair_distance_after),
        source_prediction_mean=source_prediction_mean,
        objective=objective,
        execution_log=log,
        qc_notes=notes,
    )
