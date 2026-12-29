#!/usr/bin/env python3
"""Verify representative cached manuscript values without fitting a model."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_reference"


def read_json(path: str) -> dict:
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def find_csv(path: str, **keys: str) -> dict[str, str]:
    with (RESULTS / path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    matches = [row for row in rows if all(row.get(key) == value for key, value in keys.items())]
    if len(matches) != 1:
        raise AssertionError(f"expected one row in {path} for {keys}, found {len(matches)}")
    return matches[0]


def check(name: str, observed: float, expected: float, tolerance: float = 1e-15) -> None:
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{name}: observed {observed!r}, expected {expected!r}")
    print(f"PASS {name}: {observed:.17g}")


def main() -> None:
    role = read_json("roles/v3_confirmation_role_gate.json")
    check("E01 macro-F1 gain", float(role["d2_mean_macro_f1_gain"]), 0.49419931550805213)
    check("E01 confounder recall", float(role["minimum_primary_confounder_recall"]), 1.0)

    effect = read_json("effect/v3_confirmation_effect_gate.json")
    check("E04 RMSE improvement", float(effect["mean_relative_rmse_improvement"]), 0.5132971280569048)

    scb = read_json("borrowing/v31b_validation_adjudication.json")
    check("E09 coverage", float(scb["metrics"]["scb_overall"]["finite_v_coverage"]), 0.9583333333333334)
    check("E09 RMSE ratio versus target-only", float(scb["metrics"]["overall_rmse_ratio_vs_target_only"]), 0.8837904781057694)
    check("E09 mean-L1 jump ratio", float(scb["metrics"]["weight_jump_ratio_vs_binary"]), 1.293511095949044)

    mimic_death = find_csv(
        "mimic/contrasts_clinical_temporal_recorded_death_by_end.csv",
        estimator="sdr",
        contrast="delta_2_minus_delta_0.5",
        scale="risk_difference",
    )
    check("E11 MIMIC death", float(mimic_death["estimate"]), -0.001579605537054659)

    eicu_death = find_csv(
        "eicu/contrasts.csv",
        outcome="recorded_death_by_24h",
        estimator="sdr",
        contrast="delta_2_minus_delta_0.5",
        scale="risk_difference",
    )
    check("E13 eICU death", float(eicu_death["estimate"]), -0.0014393315800415064)

    source = find_csv("cross_source/source_decisions.csv", method="hs_iut_omt")
    if source["gate_state"] != "UNCERTAIN":
        raise AssertionError(f"E14 source state: {source['gate_state']}")
    check("E14 minimum source ESS", float(source["minimum_source_weight_ess_fraction"]), 0.1885449532802576)
    print("PASS E14 source state: UNCERTAIN (borrowing disabled in the frozen config)")
    print("Cached-result verification completed; no model fitting was performed.")


if __name__ == "__main__":
    main()
