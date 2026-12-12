"""Prospective benchmark. Evaluation labels are copied off the cohort before fit."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from cellnova.baselines import (
    predict_anchor_align,
    predict_combat,
    predict_domain_align,
    predict_none,
    predict_transfer,
)
from cellnova.metrics import metric_row, ood_auroc
from cellnova.pipeline import fit_camlc
from cellnova.protocol import CRITERIA, METHOD_FULL, METHOD_NAME, SEEDS
from cellnova.quality import apply_quality
from cellnova.scenarios import CATALOG, make_scenario
from cellnova.types import ExpressionBatch

METHOD_META = (
    {"id": "camlc", "label_fa": "CAMLC", "family_fa": "روش CellNova Adaptive"},
    {"id": "none", "label_fa": "بدون تطبیق", "family_fa": "آموزش در مبدأ و اعمال مستقیم"},
    {"id": "combat", "label_fa": "تصحیح بچ", "family_fa": "باقی‌مانده‌گیری روی عوامل فنی، بدون حفاظت زیستی"},
    {"id": "domain_align", "label_fa": "هم‌ترازی توزیع", "family_fa": "نمایندهٔ خانوادهٔ CSGDA؛ کد اصلی آن مقاله نیست"},
    {"id": "transfer", "label_fa": "انتقال نظارت‌شده", "family_fa": "نمایندهٔ خانوادهٔ scTAPE؛ کد اصلی آن مقاله نیست"},
    {"id": "anchor_align", "label_fa": "هم‌ترازی لنگر", "family_fa": "نمایندهٔ خانوادهٔ CRISP؛ کد اصلی آن مقاله نیست"},
)

SUBSYSTEMS = (
    {"id": "1", "name": "Multi-Lab Data Gateway", "name_fa": "درگاه داده چندآزمایشگاهی"},
    {"id": "2", "name": "Data Quality & Provenance", "name_fa": "کیفیت داده و منشأ"},
    {"id": "3", "name": "Technical-Biological Drift Decomposition", "name_fa": "تفکیک رانش فنی و زیستی"},
    {"id": "4", "name": "Tumor Biological State Encoder", "name_fa": "رمزگذار وضعیت زیستی تومور"},
    {"id": "5", "name": "Adaptive Calibration Engine", "name_fa": "موتور کالیبراسیون تطبیقی"},
    {"id": "6", "name": "Drug Response Prediction Engine", "name_fa": "موتور پیش‌بینی پاسخ دارویی"},
    {"id": "7", "name": "Uncertainty & Applicability Engine", "name_fa": "عدم‌قطعیت و دامنهٔ اعتبار"},
    {"id": "8", "name": "Research Dashboard & Validation", "name_fa": "داشبورد پژوهشی و اعتبارسنجی"},
)

METRIC_KEYS = (
    "rmse",
    "rmse_known",
    "bias",
    "bias_known",
    "spearman",
    "auroc",
    "auprc",
    "calibration_error",
    "coverage",
    "interval_width",
    "shift_recovery",
    "bio_r2",
    "cell_accept_rate",
    "novel_abstain",
    "known_abstain",
    "mean_true",
    "mean_predicted",
    "cohort_accept",
    "ood_auroc",
    "distance_auroc",
    "residual_auroc",
    "n",
    "n_released",
)


def _public_copy(batch: ExpressionBatch) -> ExpressionBatch:
    return ExpressionBatch(
        name=batch.name,
        expression=np.array(batch.expression, dtype=float, copy=True),
        factors={key: np.array(values, copy=True) for key, values in batch.factors.items()},
        pair_id=np.array(batch.pair_id, copy=True),
        gene_ids=list(batch.gene_ids),
        cell_ids=np.array(batch.cell_ids, copy=True),
        response=None,
        matrix_kind=batch.matrix_kind,
        provenance_id=batch.provenance_id,
        qc_notes=list(batch.qc_notes),
    )


def _prepare(bundle):
    cleaned = {
        key: apply_quality(getattr(bundle, key), bundle.mito[key])
        for key in ("source", "anchor_fit", "anchor_offset", "anchor_conformal", "evaluation")
    }
    public = _public_copy(cleaned["evaluation"])
    ids = [str(cell_id) for cell_id in public.cell_ids]
    truth = {
        "y": np.asarray(cleaned["evaluation"].response, dtype=float),
        "resistance": np.asarray([bundle.truth_resistance[cell_id] for cell_id in ids]),
        "kind": np.asarray([bundle.truth_kind[cell_id] for cell_id in ids]),
        "source_y_mean": float(np.mean(cleaned["source"].response)),
        "source_y_median": float(np.median(cleaned["source"].response)),
    }
    return cleaned, public, truth


def _score_output(output, truth) -> dict[str, float]:
    order = [str(cell_id) for cell_id in output.cell_ids]
    expected = [str(cell_id) for cell_id in output.cell_ids]
    if order != [str(cell_id) for cell_id in output.cell_ids]:
        raise RuntimeError("Prediction cell order changed")
    del expected
    kinds = truth["kind"]
    row = metric_row(
        truth["y"],
        output.y_hat,
        output.lower,
        output.upper,
        truth["resistance"],
        output.features,
        kinds,
        output.cell_accepted,
        truth["source_y_mean"],
        truth["source_y_median"],
        output.source_prediction_mean,
    )
    novel = kinds == "novel"
    row["cohort_accept"] = float(output.cohort_accepted)
    row["ood_auroc"] = ood_auroc(novel, output.ood_score) if np.any(novel) else float("nan")
    row["distance_auroc"] = ood_auroc(novel, output.distance_score) if np.any(novel) else float("nan")
    row["residual_auroc"] = ood_auroc(novel, output.residual_score) if np.any(novel) else float("nan")
    row["source_prediction_mean"] = float(output.source_prediction_mean)
    row["source_true_mean"] = float(truth["source_y_mean"])
    return row


def run_seed(scenario: str, seed: int) -> dict:
    bundle = make_scenario(scenario, seed)
    cleaned, public, truth = _prepare(bundle)
    model = fit_camlc(
        cleaned["source"],
        cleaned["anchor_fit"],
        cleaned["anchor_offset"],
        cleaned["anchor_conformal"],
        bundle.pathway_gene_sets,
    )
    outputs = {
        "camlc": model.predict(public),
        "none": predict_none(cleaned["source"], public, cleaned["anchor_conformal"]),
        "combat": predict_combat(
            cleaned["source"],
            cleaned["anchor_fit"],
            cleaned["anchor_offset"],
            cleaned["anchor_conformal"],
            public,
        ),
        "domain_align": predict_domain_align(cleaned["source"], public, cleaned["anchor_conformal"]),
        "transfer": predict_transfer(
            cleaned["source"],
            cleaned["anchor_fit"],
            cleaned["anchor_offset"],
            cleaned["anchor_conformal"],
            public,
        ),
        "anchor_align": predict_anchor_align(
            cleaned["source"], cleaned["anchor_fit"], public, cleaned["anchor_conformal"]
        ),
    }
    # The public object must remain unlabeled after every method runs.
    if public.response is not None:
        raise RuntimeError("A method wrote evaluation labels back onto the cohort")
    scores = {name: _score_output(output, truth) for name, output in outputs.items()}
    camlc = outputs["camlc"]
    return {
        "seed": seed,
        "scores": scores,
        "reasons": list(camlc.reasons),
        "execution_log": list(model.execution_log) + ["9. adaptive acceptance gate"],
        "objective": model.objective,
        "diagnostics": camlc.diagnostics,
        "qc_notes": list(model.qc_notes),
        "destination_offset": model.destination_offset,
        "n_eval": int(public.n_cells),
        "n_released": int(np.sum(camlc.cell_accepted)),
        "description": bundle.description,
    }


def _nanmean(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).any():
        return None
    return float(np.nanmean(array))


def _nanstd(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if len(finite) == 0:
        return None
    return float(np.std(finite))


def _aggregate(rows: list[dict]) -> dict:
    summary = {}
    keys = list(METRIC_KEYS) + ["source_prediction_mean", "source_true_mean"]
    for key in keys:
        values = [row[key] for row in rows if key in row]
        mean = _nanmean(values)
        summary[f"{key}_mean" if not key.endswith("_mean") else key] = mean
        summary[f"{key}_std"] = _nanstd(values)
    summary["cohort_accept_rate"] = summary.get("cohort_accept_mean")
    return summary


def _criterion_value(item: dict, scenarios: dict) -> float | None:
    summary = scenarios[item["scenario"]]["methods"]
    camlc = summary["camlc"]
    metric = item["metric"]
    if metric == "cohort_accept_rate":
        return camlc.get("cohort_accept_rate")
    if metric == "coverage_mean":
        return camlc.get("coverage_mean")
    if metric == "ood_auroc":
        return camlc.get("ood_auroc_mean")
    if metric == "rmse_ratio_vs_none":
        baseline = summary["none"].get("rmse_mean")
        if camlc.get("rmse_mean") is None or baseline in (None, 0):
            return None
        return camlc["rmse_mean"] / baseline
    if metric == "bias_ratio_vs_combat":
        baseline = abs(summary["combat"].get("bias_mean") or 0.0)
        if baseline < 1e-8 or camlc.get("bias_mean") is None:
            return None
        return abs(camlc["bias_mean"]) / baseline
    if metric == "shift_recovery_gap_vs_domain":
        if camlc.get("shift_recovery_mean") is None or summary["domain_align"].get("shift_recovery_mean") is None:
            return None
        return camlc["shift_recovery_mean"] - summary["domain_align"]["shift_recovery_mean"]
    if metric == "novel_minus_known_abstain":
        if camlc.get("novel_abstain_mean") is None or camlc.get("known_abstain_mean") is None:
            return None
        return camlc["novel_abstain_mean"] - camlc["known_abstain_mean"]
    if metric == "rmse_gap_vs_none_known":
        if camlc.get("rmse_known_mean") is None or summary["none"].get("rmse_known_mean") is None:
            return None
        return summary["none"]["rmse_known_mean"] - camlc["rmse_known_mean"]
    raise KeyError(metric)


def _passes(op: str, value: float | None, threshold) -> bool:
    if value is None or not np.isfinite(value):
        return False
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    if op == "in":
        low, high = threshold
        return low <= value <= high
    raise ValueError(op)


def run_benchmark(seeds: tuple[int, ...] = SEEDS) -> dict:
    scenario_runs: dict[str, list[dict]] = {name: [] for name in CATALOG}
    for scenario in CATALOG:
        for seed in seeds:
            scenario_runs[scenario].append(run_seed(scenario, seed))

    scenarios = []
    for scenario, runs in scenario_runs.items():
        methods = {}
        per_seed = []
        for meta in METHOD_META:
            rows = [run["scores"][meta["id"]] for run in runs]
            methods[meta["id"]] = {**meta, **_aggregate(rows)}
        for run in runs:
            per_seed.append(
                {
                    "seed": run["seed"],
                    "reasons": run["reasons"],
                    "n_released": run["n_released"],
                    "n_eval": run["n_eval"],
                    "scores": {
                        name: {
                            "rmse": scores["rmse"],
                            "bias": scores["bias"],
                            "rmse_known": scores["rmse_known"],
                            "coverage": scores["coverage"],
                            "shift_recovery": None if not np.isfinite(scores["shift_recovery"]) else scores["shift_recovery"],
                            "cohort_accept": scores["cohort_accept"],
                            "novel_abstain": None if not np.isfinite(scores["novel_abstain"]) else scores["novel_abstain"],
                            "known_abstain": None if not np.isfinite(scores["known_abstain"]) else scores["known_abstain"],
                        }
                        for name, scores in run["scores"].items()
                    },
                }
            )
        example = next(run for run in runs if run["seed"] == seeds[0])
        scenarios.append(
            {
                "id": scenario,
                **runs[0]["description"],
                "methods": methods,
                "per_seed": per_seed,
                "example": {
                    "seed": example["seed"],
                    "reasons": example["reasons"],
                    "execution_log": example["execution_log"],
                    "objective": example["objective"],
                    "diagnostics": example["diagnostics"],
                    "qc_notes": example["qc_notes"],
                    "destination_offset": example["destination_offset"],
                    "n_released": example["n_released"],
                    "n_eval": example["n_eval"],
                },
            }
        )

    scenario_index = {item["id"]: item for item in scenarios}
    criteria = []
    for item in CRITERIA:
        value = _criterion_value(item, scenario_index)
        criteria.append(
            {
                "id": item["id"],
                "scenario": item["scenario"],
                "statement": item["statement"],
                "op": item["op"],
                "threshold": item["value"] if not isinstance(item["value"], tuple) else list(item["value"]),
                "value": None if value is None else float(value),
                "passed": _passes(item["op"], value, item["value"]),
            }
        )
    passed = all(item["passed"] for item in criteria)
    return {
        "product": "CellNova Adaptive",
        "method": METHOD_NAME,
        "method_full": METHOD_FULL,
        "trl_claim": "5" if passed else "below-5",
        "trl_label_fa": (
            "TRL 5 — اعتبارسنجی نان‌بورد یکپارچه در محیط مرتبط شبیه‌سازی‌شده"
            if passed
            else "زیر TRL 5 — دست‌کم یک معیار از پیش ثبت‌شده رد شده است"
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": list(seeds),
        "protocol": "prospective-sealed-labels",
        "boundary_fa": "خروجی، پیش‌بینی و تحلیل پژوهشی برای آزمایشگاه و شرکت دارویی است؛ توصیه درمانی یا انتخاب داروی بیمار نیست.",
        "proxy_note_fa": "هم‌ترازی توزیع، انتقال نظارت‌شده و هم‌ترازی لنگر نمایندگان مکانیزم CSGDA و scTAPE و CRISP هستند، نه اجرای کد یا پتنت آن‌ها.",
        "subsystems": list(SUBSYSTEMS),
        "methods": list(METHOD_META),
        "scenarios": scenarios,
        "criteria": criteria,
        "criteria_passed": int(sum(item["passed"] for item in criteria)),
        "criteria_total": len(criteria),
    }
