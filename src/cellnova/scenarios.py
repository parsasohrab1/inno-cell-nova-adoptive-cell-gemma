"""Relevant-environment cohorts for the four prospective scenarios.

The generator is a controlled multi-laboratory measurement process, not a
patient archive. Technical provenance and tumor biology are separate knobs,
which is what makes disentanglement measurable. Sealed evaluation responses
are stored on the cohort only so the harness can hide them from the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cellnova.protocol import (
    BATCH_SHIFT_L2,
    DESTINATION_ASSAY_SHIFT,
    LAB_SHIFT_L2,
    N_ANCHOR_PAIRS,
    N_CONFORMAL,
    N_EVAL,
    N_OFFSET,
    N_SOURCE,
    NOVEL_PROGRAM_AMPLITUDE,
    PLATFORM_SCALE,
    PLATFORM_SHIFT_L2,
    PROTOCOL_SHIFT_L2,
    TECHNICAL_NOISE_SD,
)
from cellnova.types import ExpressionBatch

GENES = 40
PATHWAYS = [list(range(0, 6)), list(range(6, 12)), list(range(12, 18)), list(range(18, 24))]
GENE_IDS = [f"G{index:02d}" for index in range(GENES)]
KNOWN_PLATFORMS = ("10x-v3", "10x-v4")
PROTOCOLS = ("fresh", "frozen")
BATCHES = ("B1", "B2", "B3", "B4")

CATALOG = {
    "A": {
        "title_fa": "انتقال رده سلولی بین دو آزمایشگاه",
        "question_fa": "وقتی زیست‌شناسی یکی است، اثر پلتفرم و بچ از پاسخ دارویی جدا می‌شود؟",
        "source_fa": "آزمایشگاه اول، رده سلولی",
        "target_fa": "آزمایشگاه دوم، رده سلولی",
        "goal_fa": "جداسازی اثر فنی",
    },
    "B": {
        "title_fa": "تومور اولیه به نمونه متاستاتیک",
        "question_fa": "آیا افزایش واقعی مقاومت، هنگام حذف اثر آزمایشگاه، در پیش‌بینی می‌ماند؟",
        "source_fa": "آزمایشگاه اول، تومور اولیه",
        "target_fa": "آزمایشگاه دوم، نمونه متاستاتیک",
        "goal_fa": "حفظ تغییر زیستی",
    },
    "C": {
        "title_fa": "پیش‌بالینی به ارگانوئید مستقل",
        "question_fa": "آیا زیرجمعیت ناآشنا بدون حذف زیرجمعیت‌های شناخته‌شده، از انتشار کنار گذاشته می‌شود؟",
        "source_fa": "داده پیش‌بالینی",
        "target_fa": "ارگانوئید مستقل",
        "goal_fa": "انتقال به مدل آزمایشگاهی جدید",
    },
    "D": {
        "title_fa": "پلتفرم دیده‌نشده در مقصد",
        "question_fa": "وقتی کنترل مرجع پلتفرم مقصد را پوشش نمی‌دهد، سامانه از پیش‌بینی معتبرنما خودداری می‌کند؟",
        "source_fa": "آزمایشگاه اول، رده سلولی",
        "target_fa": "پلتفرم خارج از دامنه کنترل‌ها",
        "goal_fa": "درگاه پذیرش",
    },
}


@dataclass
class ScenarioBundle:
    name: str
    source: ExpressionBatch
    anchor_fit: ExpressionBatch
    anchor_offset: ExpressionBatch
    anchor_conformal: ExpressionBatch
    evaluation: ExpressionBatch
    mito: dict[str, np.ndarray]
    truth_resistance: dict[str, float]
    truth_kind: dict[str, str]
    pathway_gene_sets: list[list[int]] = field(default_factory=lambda: [list(item) for item in PATHWAYS])
    description: dict[str, str] = field(default_factory=dict)


def _basis(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, str], np.ndarray]]:
    biological = np.zeros((GENES, 4))
    for index, genes in enumerate(PATHWAYS):
        biological[genes, index] = 1.0 / np.sqrt(len(genes))
    novel = np.zeros(GENES)
    novel[30:] = 1.0 / np.sqrt(10.0)
    scales = {
        "lab": LAB_SHIFT_L2,
        "platform": PLATFORM_SHIFT_L2,
        "protocol": PROTOCOL_SHIFT_L2,
        "batch": BATCH_SHIFT_L2,
    }
    levels = {
        "lab": ("L1", "L2"),
        "platform": ("10x-v3", "10x-v4", "Smart-seq2"),
        "protocol": PROTOCOLS,
        "batch": BATCHES,
    }
    technical: dict[tuple[str, str], np.ndarray] = {}
    for factor, values in levels.items():
        for value in values:
            scale = scales[factor] * (1.6 if value == "Smart-seq2" else 1.0)
            draw = rng.normal(size=GENES)
            technical[(factor, value)] = draw * (scale / np.linalg.norm(draw))
    return biological, novel, technical


def _render(
    rng: np.random.Generator,
    biological: np.ndarray,
    novel_basis: np.ndarray,
    technical: dict[tuple[str, str], np.ndarray],
    *,
    resistance: float,
    type_id: int,
    extra: float,
    novel_amplitude: float,
    lab: str,
    platform: str,
    protocol: str,
    batch: str,
) -> tuple[np.ndarray, float]:
    coef = np.zeros(4)
    if type_id == 0:
        coef[0] = 1.25
    elif type_id == 1:
        coef[1] = 1.25
    else:
        coef[0] = 0.35
    coef[2] = 1.15 * resistance
    coef[3] = extra
    signal = biological @ coef + novel_amplitude * novel_basis
    for factor, value in (
        ("lab", lab),
        ("platform", platform),
        ("protocol", protocol),
        ("batch", batch),
    ):
        signal = signal + technical[(factor, value)]
    if platform == "10x-v4":
        signal = signal * (1.0 + PLATFORM_SCALE)
    elif platform == "10x-v3":
        signal = signal * (1.0 - PLATFORM_SCALE)
    else:
        signal = signal * (1.0 + 1.5 * PLATFORM_SCALE)
    expression = signal + rng.normal(0.0, TECHNICAL_NOISE_SD, size=GENES)
    response = 0.4 + 1.8 * resistance + (0.35 if type_id == 1 else 0.0)
    if type_id == 2:
        response += 1.4
    if lab != "L1":
        response += DESTINATION_ASSAY_SHIFT
    response += float(rng.normal(0.0, 0.25))
    return expression, float(response)


def _empty_rows() -> dict[str, list]:
    return {
        "expression": [],
        "lab": [],
        "platform": [],
        "protocol": [],
        "batch": [],
        "pair_id": [],
        "cell_id": [],
        "response": [],
        "resistance": [],
        "kind": [],
    }


def _add(rows: dict[str, list], cell_id: str, pair_id: int, expression, response, resistance, kind, lab, platform, protocol, batch) -> None:
    rows["expression"].append(expression)
    rows["lab"].append(lab)
    rows["platform"].append(platform)
    rows["protocol"].append(protocol)
    rows["batch"].append(batch)
    rows["pair_id"].append(pair_id)
    rows["cell_id"].append(cell_id)
    rows["response"].append(response)
    rows["resistance"].append(resistance)
    rows["kind"].append(kind)


def _batch(name: str, rows: dict[str, list]) -> ExpressionBatch:
    return ExpressionBatch(
        name=name,
        expression=np.vstack(rows["expression"]),
        factors={
            "lab": np.asarray(rows["lab"]),
            "platform": np.asarray(rows["platform"]),
            "protocol": np.asarray(rows["protocol"]),
            "batch": np.asarray(rows["batch"]),
        },
        pair_id=np.asarray(rows["pair_id"], dtype=int),
        gene_ids=list(GENE_IDS),
        cell_ids=np.asarray(rows["cell_id"]),
        response=np.asarray(rows["response"], dtype=float),
        matrix_kind="log_normalized",
    )


def _mito(rng: np.random.Generator, n: int, contaminate: bool) -> np.ndarray:
    values = np.full(n, 0.05)
    if contaminate:
        values[rng.random(n) < 0.04] = 0.55
    return values


def make_scenario(name: str, seed: int) -> ScenarioBundle:
    if name not in CATALOG:
        raise KeyError(name)
    rng = np.random.default_rng(seed + 1000 * (ord(name) - ord("A") + 1))
    biological, novel_basis, technical = _basis(rng)
    truth_resistance: dict[str, float] = {}
    truth_kind: dict[str, str] = {}

    def remember(rows: dict[str, list]) -> None:
        for cell_id, resistance, kind in zip(rows["cell_id"], rows["resistance"], rows["kind"]):
            truth_resistance[cell_id] = float(resistance)
            truth_kind[cell_id] = str(kind)

    source_rows = _empty_rows()
    for index in range(N_SOURCE):
        resistance = float(rng.normal(0.0, 1.0))
        type_id = 0 if rng.random() < 0.5 else 1
        extra = float(rng.normal(0.0, 0.25))
        batch = "B2" if resistance + float(rng.normal(0.0, 0.7)) > 0 else "B1"
        expression, response = _render(
            rng, biological, novel_basis, technical,
            resistance=resistance, type_id=type_id, extra=extra, novel_amplitude=0.0,
            lab="L1", platform="10x-v3", protocol="fresh", batch=batch,
        )
        cell_id = f"{name}-S-{index}"
        _add(source_rows, cell_id, -1, expression, response, resistance, "known", "L1", "10x-v3", "fresh", batch)

    fit_rows = _empty_rows()
    for pair in range(1, N_ANCHOR_PAIRS + 1):
        resistance = float(rng.normal(0.0, 1.0))
        type_id = int(rng.integers(0, 2))
        extra = float(rng.normal(0.0, 0.25))
        for side, lab in enumerate(("L1", "L2")):
            platform = str(rng.choice(KNOWN_PLATFORMS))
            protocol = str(rng.choice(PROTOCOLS))
            batch = str(rng.choice(BATCHES))
            expression, response = _render(
                rng, biological, novel_basis, technical,
                resistance=resistance, type_id=type_id, extra=extra, novel_amplitude=0.0,
                lab=lab, platform=platform, protocol=protocol, batch=batch,
            )
            cell_id = f"{name}-F-{pair}-{side}"
            _add(fit_rows, cell_id, pair, expression, response, resistance, "anchor", lab, platform, protocol, batch)

    def reference_block(prefix: str, count: int) -> dict[str, list]:
        rows = _empty_rows()
        for index in range(count):
            resistance = float(rng.normal(0.0, 1.0))
            type_id = int(rng.integers(0, 2))
            extra = float(rng.normal(0.0, 0.25))
            platform = str(rng.choice(KNOWN_PLATFORMS))
            protocol = str(rng.choice(PROTOCOLS))
            batch = str(rng.choice(BATCHES))
            expression, response = _render(
                rng, biological, novel_basis, technical,
                resistance=resistance, type_id=type_id, extra=extra, novel_amplitude=0.0,
                lab="L2", platform=platform, protocol=protocol, batch=batch,
            )
            cell_id = f"{name}-{prefix}-{index}"
            _add(rows, cell_id, -1, expression, response, resistance, "anchor", "L2", platform, protocol, batch)
        return rows

    offset_rows = reference_block("O", N_OFFSET)
    conformal_rows = reference_block("C", N_CONFORMAL)

    eval_rows = _empty_rows()
    for index in range(N_EVAL):
        if name == "C":
            draw = float(rng.random())
            type_id = 0 if draw < 0.30 else 1 if draw < 0.60 else 2
            resistance = float(rng.normal(0.35, 1.0))
        elif name == "B":
            type_id = 0 if rng.random() < 0.5 else 1
            resistance = float(rng.normal(0.9, 1.0))
        else:
            type_id = 0 if rng.random() < 0.5 else 1
            resistance = float(rng.normal(0.0, 1.0))
        novel_amplitude = NOVEL_PROGRAM_AMPLITUDE if type_id == 2 else 0.0
        kind = "novel" if type_id == 2 else "known"
        platform = "Smart-seq2" if name == "D" else "10x-v4"
        protocol = "frozen"
        batch = str(rng.choice(BATCHES))
        extra = float(rng.normal(0.0, 0.25))
        expression, response = _render(
            rng, biological, novel_basis, technical,
            resistance=resistance, type_id=type_id, extra=extra, novel_amplitude=novel_amplitude,
            lab="L2", platform=platform, protocol=protocol, batch=batch,
        )
        cell_id = f"{name}-E-{index}"
        _add(eval_rows, cell_id, -1, expression, response, resistance, kind, "L2", platform, protocol, batch)

    for rows in (source_rows, fit_rows, offset_rows, conformal_rows, eval_rows):
        remember(rows)

    return ScenarioBundle(
        name=name,
        source=_batch(f"{name}-source", source_rows),
        anchor_fit=_batch(f"{name}-anchor-fit", fit_rows),
        anchor_offset=_batch(f"{name}-anchor-offset", offset_rows),
        anchor_conformal=_batch(f"{name}-anchor-conformal", conformal_rows),
        evaluation=_batch(f"{name}-evaluation", eval_rows),
        mito={
            "source": _mito(rng, N_SOURCE, True),
            "anchor_fit": _mito(rng, N_ANCHOR_PAIRS * 2, False),
            "anchor_offset": _mito(rng, N_OFFSET, False),
            "anchor_conformal": _mito(rng, N_CONFORMAL, False),
            "evaluation": _mito(rng, N_EVAL, True),
        },
        truth_resistance=truth_resistance,
        truth_kind=truth_kind,
        description=dict(CATALOG[name]),
    )
