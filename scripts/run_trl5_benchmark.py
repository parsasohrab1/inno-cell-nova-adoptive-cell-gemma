"""Run the sealed multi-lab benchmark and write the TRL evidence pack."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellnova.evaluate import run_benchmark  # noqa: E402
from cellnova.protocol import SEEDS  # noqa: E402
from cellnova.report_html import render_dashboard  # noqa: E402


def sanitize(value):
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main() -> int:
    seeds = (SEEDS[0],) if "--quick" in sys.argv else SEEDS
    report = sanitize(run_benchmark(seeds))
    results = ROOT / "results"
    dashboard = ROOT / "dashboard"
    results.mkdir(exist_ok=True)
    dashboard.mkdir(exist_ok=True)
    (results / "trl5_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (dashboard / "index.html").write_text(render_dashboard(report), encoding="utf-8")
    print(f"claim={report['trl_claim']} criteria={report['criteria_passed']}/{report['criteria_total']}")
    for item in report["criteria"]:
        mark = "PASS" if item["passed"] else "FAIL"
        print(f"  {mark} {item['id']} value={item['value']}")
    for scenario in report["scenarios"]:
        camlc = scenario["methods"]["camlc"]
        combat = scenario["methods"]["combat"]
        print(
            f"{scenario['id']} camlc_rmse={camlc['rmse_mean']} combat_bias={combat['bias_mean']} "
            f"accept={camlc['cohort_accept_rate']} shift={camlc['shift_recovery_mean']}"
        )
    return 0 if report["trl_claim"] == "5" or "--quick" in sys.argv else 1


if __name__ == "__main__":
    raise SystemExit(main())
