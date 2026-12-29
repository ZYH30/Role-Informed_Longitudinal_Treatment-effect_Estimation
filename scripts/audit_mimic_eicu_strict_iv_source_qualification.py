#!/usr/bin/env python3
"""Independent aggregate/formula audit of the clinical source qualification.

This auditor intentionally does not import the formal runner or qualification
implementation. It checks hashes, common-panel invariants, risk-set summaries,
IUT formulas, support classification, final abstention, and zero borrowing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_IDENTIFIER_COLUMNS = {
    "subject_id",
    "stay_id",
    "hadm_id",
    "patient_key",
    "stay_key",
    "hospital_key",
    "healthsystem_key",
}
FORBIDDEN_TOKENS = (
    "outcome",
    "death",
    "hypogly",
    "followup",
    "deathtime",
    "outtime",
    "discharge",
)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _maximum_error(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def run_audit(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = project_path(config["output_directory"])
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    formal_integrity = json.loads(
        (output / "gate_integrity.json").read_text(encoding="utf-8")
    )
    panel_path = project_path(config["private_common_panel"])
    panel = pd.read_parquet(panel_path)
    readiness = pd.read_csv(output / "crosswalk_readiness.csv")
    diagnostics = pd.read_csv(output / "support_diagnostics.csv")
    components = pd.read_csv(output / "component_results.csv")
    decisions = pd.read_csv(output / "source_decisions.csv")

    input_hash_checks = {
        "mimic_panel": sha256_file(project_path(config["mimic_panel"]))
        == config["mimic_panel_sha256"],
        "mimic_action_audit": sha256_file(project_path(config["mimic_action_audit"]))
        == config["mimic_action_audit_sha256"],
        "eicu_panel": sha256_file(project_path(config["eicu_panel"]))
        == config["eicu_panel_sha256"],
        "common_panel": sha256_file(panel_path) == manifest["common_panel_sha256"],
        "config": sha256_file(config_path) == manifest["config_sha256"],
        "protocol": sha256_file(project_path(config["protocol"]))
        == manifest["protocol_sha256"],
    }

    reconstructed_rows: list[dict[str, Any]] = []
    for domain in ("mimic", "eicu"):
        subset = panel.loc[panel["domain"].eq(domain)]
        for stage in (0, 1, 2):
            at_risk = subset.loc[subset[f"eligible{stage}"].eq(1)]
            reconstructed_rows.append(
                {
                    "domain": domain,
                    "decision_index": stage,
                    "decision_hour": int(config["decision_hours"][stage]),
                    "independent_patients": len(subset),
                    "risk_set_patients": len(at_risk),
                    "observed_glucose": int(at_risk[f"R{stage}"].sum()),
                    "unobserved_glucose": int(at_risk[f"R{stage}"].eq(0).sum()),
                    "action_positive": int(at_risk[f"A{stage}"].sum()),
                    "action_negative": int(at_risk[f"A{stage}"].eq(0).sum()),
                }
            )
    reconstructed = pd.DataFrame(reconstructed_rows).sort_values(
        ["domain", "decision_index"]
    )
    reported = readiness.sort_values(["domain", "decision_index"])
    count_columns = [
        "decision_hour",
        "independent_patients",
        "risk_set_patients",
        "observed_glucose",
        "unobserved_glucose",
        "action_positive",
        "action_negative",
    ]
    maximum_readiness_count_error = _maximum_error(
        reconstructed[count_columns].to_numpy(dtype=float),
        reported[count_columns].to_numpy(dtype=float),
    )

    parent = components.loc[components["method"].eq("hs_omt")].sort_values(
        "component"
    )
    primary = components.loc[components["method"].eq("hs_iut_omt")].sort_values(
        "component"
    )
    coverage = float(
        config["qualification"]["iut_componentwise_equivalence_coverage"]
    )
    critical = float(NormalDist().inv_cdf(0.5 + coverage / 2.0))
    lower = primary["estimate"].to_numpy(dtype=float) - critical * primary[
        "standard_error"
    ].to_numpy(dtype=float)
    upper = primary["estimate"].to_numpy(dtype=float) + critical * primary[
        "standard_error"
    ].to_numpy(dtype=float)
    equivalent = (lower >= -primary["practical_margin"].to_numpy(dtype=float)) & (
        upper <= primary["practical_margin"].to_numpy(dtype=float)
    )
    maximum_iut_lower_error = _maximum_error(
        lower, primary["componentwise_equivalence_lower"].to_numpy(dtype=float)
    )
    maximum_iut_upper_error = _maximum_error(
        upper, primary["componentwise_equivalence_upper"].to_numpy(dtype=float)
    )

    q = config["qualification"]
    minimum_overlap = float(diagnostics["target_history_overlap_fraction"].min())
    minimum_ess = float(diagnostics["source_weight_ess_fraction"].min())
    maximum_clip = float(diagnostics["source_probability_clip_fraction"].max())
    maximum_smd = float(diagnostics["maximum_weighted_absolute_smd"].max())
    support_qualified = (
        minimum_overlap >= float(q["minimum_target_overlap_fraction"])
        and minimum_ess >= float(q["minimum_source_weight_ess_fraction"])
        and maximum_clip <= float(q["maximum_source_weight_clip_fraction"])
        and maximum_smd <= float(q["maximum_weighted_absolute_smd"])
    )
    empirical_state = (
        "FAIL"
        if primary["component_failed"].astype(bool).any()
        else ("PASS" if equivalent.all() else "UNCERTAIN")
    )
    if not bool(config["history_sufficiency_qualified"]):
        final_state = "UNCERTAIN"
    elif not support_qualified:
        final_state = "UNCERTAIN"
    else:
        final_state = empirical_state

    primary_decision = decisions.loc[
        decisions["method"].eq("hs_iut_omt")
    ].iloc[0]
    forbidden_columns = sorted(
        column
        for column in panel.columns
        if any(token in column.lower() for token in FORBIDDEN_TOKENS)
    )
    fold_counts = (
        panel.assign(fold=panel["id"] % int(config["model"]["crossfit_folds"]))
        .groupby(["domain", "fold"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    checks = {
        "all_hashes_match": all(input_hash_checks.values()),
        "common_panel_row_count_matches": len(panel) == int(manifest["common_panel_rows"]),
        "readiness_counts_exact": maximum_readiness_count_error == 0.0,
        "trajectory_keys_unique": not panel["trajectory_key"].duplicated().any(),
        "integer_ids_unique": not panel["id"].duplicated().any(),
        "risk_sets_nested": bool(
            (panel["eligible1"] <= panel["eligible0"]).all()
            and (panel["eligible2"] <= panel["eligible1"]).all()
        ),
        "every_fold_has_both_domains": bool((fold_counts.to_numpy() > 0).all()),
        "raw_identifiers_absent": not bool(RAW_IDENTIFIER_COLUMNS.intersection(panel.columns)),
        "outcome_future_columns_absent": not forbidden_columns,
        "six_parent_and_primary_components": len(parent) == 6 and len(primary) == 6,
        "parent_primary_estimates_exact": _maximum_error(
            parent["estimate"].to_numpy(dtype=float),
            primary["estimate"].to_numpy(dtype=float),
        ) == 0.0,
        "parent_primary_standard_errors_exact": _maximum_error(
            parent["standard_error"].to_numpy(dtype=float),
            primary["standard_error"].to_numpy(dtype=float),
        ) == 0.0,
        "parent_primary_failure_flags_exact": bool(
            np.array_equal(
                parent["component_failed"].astype(bool).to_numpy(),
                primary["component_failed"].astype(bool).to_numpy(),
            )
        ),
        "iut_intervals_reproduced": max(
            maximum_iut_lower_error, maximum_iut_upper_error
        ) <= 1e-12,
        "iut_equivalence_flags_reproduced": bool(
            np.array_equal(
                equivalent,
                primary["component_equivalent_iut"].astype(bool).to_numpy(),
            )
        ),
        "support_state_reproduced": support_qualified
        == bool(primary_decision["support_qualified"]),
        "empirical_state_reproduced": empirical_state
        == str(primary_decision["empirical_compatibility_state"]),
        "identification_state_reproduced": final_state
        == str(primary_decision["identification_qualified_state"]),
        "history_sufficiency_veto_preserved": (
            bool(config["history_sufficiency_qualified"])
            or final_state == "UNCERTAIN"
        ),
        "nonpass_source_borrowing_zero": final_state == "PASS"
        or float(formal_integrity["source_borrowing_weight"]) == 0.0,
        "formal_gate_integrity_pass": bool(formal_integrity["gate_integrity_pass"]),
    }
    return {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "auditor_does_not_import_formal_runner_or_gate": True,
        "input_hash_checks": input_hash_checks,
        "forbidden_columns": forbidden_columns,
        "maximum_readiness_count_error": maximum_readiness_count_error,
        "maximum_iut_lower_error": maximum_iut_lower_error,
        "maximum_iut_upper_error": maximum_iut_upper_error,
        "minimum_target_history_overlap_fraction": minimum_overlap,
        "minimum_source_weight_ess_fraction": minimum_ess,
        "maximum_source_probability_clip_fraction": maximum_clip,
        "maximum_weighted_absolute_smd": maximum_smd,
        "reconstructed_support_qualified": support_qualified,
        "reconstructed_empirical_compatibility_state": empirical_state,
        "reconstructed_identification_qualified_state": final_state,
        "reconstructed_source_borrowing_weight": 0.0 if final_state != "PASS" else None,
        "checks": checks,
        "independent_audit_pass": all(checks.values()),
        "clinical_effect_interpretation_gate_open": False,
        "policy_gate_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/mimic_eicu_strict_iv_source_qualification_v1.json",
    )
    args = parser.parse_args()
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    audit = run_audit(config_path)
    output = project_path(config["output_directory"]) / "independent_audit_v1"
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    if not audit["independent_audit_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
