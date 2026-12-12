"""Frozen CAMLC hyperparameters and TRL5 acceptance criteria.

These values are part of the method definition. They are not tuned on
sealed evaluation labels.
"""

from __future__ import annotations

METHOD_NAME = "CAMLC"
METHOD_FULL = (
    "Calibrated Adaptive Multi-Level disentanglement "
    "with Local Conformal gating"
)

# Block-wise objective penalties.
LAM_TECHNICAL = 1.0
LAM_RESPONSE = 1.0
TAU_AFFINE = 2.0

N_COMPONENTS = 6
MIN_COMPONENTS = 2
CONFORMAL_ALPHA = 0.10
OOD_SOURCE_QUANTILE = 0.995

# Hard release constraints. A cohort prediction is released only if all hold.
MIN_ANCHOR_PAIRS = 12
MIN_OFFSET_CONTROLS = 8
MIN_CONFORMAL_CONTROLS = 8
MIN_PAIR_CONCORDANCE = 0.70
MAX_RESIDUAL_TECH_R2 = 0.40
MAX_ANCHOR_DISTANCE_RATIO = 1.05
MIN_ANCHOR_DISTANCE_DROP = 0.15
MAX_COHORT_OOD_FRACTION = 0.50

# Scenario C plants a novel program outside curated pathways.
# L2 amplitude is set above the upper tail of in-support reconstruction
# error (chi-square residual with ~34 leftover genes) so the program is
# actually outside the source subspace, not merely a rare in-support cell.
NOVEL_PROGRAM_AMPLITUDE = 8.0
# Constant assay offset on every destination-lab measurement, including
# reference controls. Source measurements do not carry it.
DESTINATION_ASSAY_SHIFT = 0.45
LAB_SHIFT_L2 = 3.0
PLATFORM_SHIFT_L2 = 1.8
PROTOCOL_SHIFT_L2 = 1.0
BATCH_SHIFT_L2 = 1.2
PLATFORM_SCALE = 0.08
TECHNICAL_NOISE_SD = 0.18

# Cohort sizes for the relevant-environment benchmark.
N_SOURCE = 360
N_ANCHOR_PAIRS = 32
N_OFFSET = 24
N_CONFORMAL = 40
N_EVAL = 240

SEEDS = (11, 23, 42, 77, 101)

# Prospective success criteria. Evaluated after the run, never used to fit.
CRITERIA = (
    {
        "id": "A-accept",
        "scenario": "A",
        "statement": "Cohort gate accepts the covered cross-lab cell-line shift in at least 4 of 5 seeds.",
        "metric": "cohort_accept_rate",
        "op": ">=",
        "value": 0.8,
    },
    {
        "id": "A-rmse",
        "scenario": "A",
        "statement": "Forced CAMLC RMSE is at most 90% of the no-adaptation RMSE.",
        "metric": "rmse_ratio_vs_none",
        "op": "<=",
        "value": 0.90,
    },
    {
        "id": "B-bias",
        "scenario": "B",
        "statement": "Forced CAMLC absolute bias is less than half the batch-correction absolute bias.",
        "metric": "bias_ratio_vs_combat",
        "op": "<=",
        "value": 0.50,
    },
    {
        "id": "B-shift",
        "scenario": "B",
        "statement": "CAMLC recovers the true cross-site biological shift better than distribution alignment.",
        "metric": "shift_recovery_gap_vs_domain",
        "op": ">=",
        "value": 0.25,
    },
    {
        "id": "B-accept",
        "scenario": "B",
        "statement": "Cohort gate accepts the metastatic shift when reference controls cover the technical factors.",
        "metric": "cohort_accept_rate",
        "op": ">=",
        "value": 0.8,
    },
    {
        "id": "C-differential",
        "scenario": "C",
        "statement": "Novel organoid subpopulations are abstained at least 25 points more often than known cell types.",
        "metric": "novel_minus_known_abstain",
        "op": ">=",
        "value": 0.25,
    },
    {
        "id": "C-rmse",
        "scenario": "C",
        "statement": "On known organoid cells, forced CAMLC RMSE beats no-adaptation.",
        "metric": "rmse_gap_vs_none_known",
        "op": ">=",
        "value": 0.0,
    },
    {
        "id": "D-abstain",
        "scenario": "D",
        "statement": "An unseen destination platform never releases a valid-looking prediction.",
        "metric": "cohort_accept_rate",
        "op": "<=",
        "value": 0.0,
    },
    {
        "id": "coverage",
        "scenario": "A",
        "statement": "Nominal 90% local-conformal intervals on scenario A cover between 75% and 98% of sealed outcomes.",
        "metric": "coverage_mean",
        "op": "in",
        "value": (0.75, 0.98),
    },
    {
        "id": "ood-auroc",
        "scenario": "C",
        "statement": "Combined latent-distance and residual score separates novel from known cells with AUROC at least 0.80.",
        "metric": "ood_auroc",
        "op": ">=",
        "value": 0.80,
    },
)
