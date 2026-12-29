#!/usr/bin/env python3
"""Outcome-blind MIMIC-to-eICU strict-IV source qualification.

The runner builds a common patient-trajectory glucose interface, evaluates the
confirmed risk-set-aware HS-IUT-OMT Gate, and keeps cross-database borrowing at
zero whenever the final identification-qualified state is not PASS.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.qualification.v3_history_standardized_gate import (
    HSOMTThresholds,
    evaluate_history_standardized_gate,
)
from src.qualification.v3_iut_equivalence_gate import (
    build_iut_component_results,
    classify_iut_gate,
)


MIMIC_COLUMNS = [
    "subject_id",
    "stay_id",
    "intime",
    "decision_index",
    "decision_hour",
    "anchor_age",
    "gender",
    "prior_diabetes",
    "entry_glucose_last",
    "h_glucose_recent_n",
    "h_glucose_recent_last",
    "h_glucose_last",
    "h_glucose_time_since_hours",
]
MIMIC_ACTION_COLUMNS = [
    "stay_id",
    "decision_index",
    "decision_hour",
    "cohort_core_shared_evidence",
    "entry_prior_strict_iv",
    "strict_iv_union",
]
EICU_COLUMNS = [
    "stay_key",
    "patient_key",
    "decision_index",
    "decision_hour",
    "a_iv_event",
    "age_numeric",
    "gender",
    "last_entry_glucose",
    "prior_positive_iv",
    "prior_diabetes",
    "glucose_recent_count",
    "glucose_last",
    "glucose_minutes_since_last",
]
FORBIDDEN_OUTPUT_TOKENS = (
    "outcome",
    "death",
    "hypogly",
    "followup",
    "deathtime",
    "outtime",
    "discharge",
)
RAW_IDENTIFIER_COLUMNS = {
    "subject_id",
    "stay_id",
    "hadm_id",
    "patient_key",
    "stay_key",
    "hospital_key",
    "healthsystem_key",
}
STAGES = (0, 1, 2)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trajectory_key(domain: str, value: object) -> str:
    return hashlib.sha256(
        f"dynamic-rite-source-qualification-v1:{domain}:{value}".encode("utf-8")
    ).hexdigest()


def _integer_id(key: str) -> int:
    return int(key[:15], 16)


def _female_and_unknown(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    normalized = series.fillna("").astype(str).str.strip().str.upper()
    female = normalized.isin({"F", "FEMALE"}).astype(np.int8)
    known = normalized.isin({"F", "FEMALE", "M", "MALE"})
    return female, (~known).astype(np.int8)


def _assert_input_hashes(config: dict[str, Any]) -> dict[str, bool]:
    pairs = {
        "mimic_panel": (config["mimic_panel"], config["mimic_panel_sha256"]),
        "mimic_action_audit": (
            config["mimic_action_audit"],
            config["mimic_action_audit_sha256"],
        ),
        "eicu_panel": (config["eicu_panel"], config["eicu_panel_sha256"]),
    }
    checks: dict[str, bool] = {}
    for name, (path_value, expected) in pairs.items():
        observed = sha256_file(project_path(path_value))
        checks[name] = observed == str(expected)
        if not checks[name]:
            raise AssertionError(f"{name} input hash changed")
    return checks


def load_mimic_source(config: dict[str, Any]) -> pd.DataFrame:
    panel = pd.read_parquet(project_path(config["mimic_panel"]), columns=MIMIC_COLUMNS)
    actions = pd.read_parquet(
        project_path(config["mimic_action_audit"]), columns=MIMIC_ACTION_COLUMNS
    )
    decisions = set(int(value) for value in config["decision_indices"])
    panel = panel.loc[panel["decision_index"].isin(decisions)].copy()
    actions = actions.loc[actions["decision_index"].isin(decisions)].copy()
    if panel.duplicated(["stay_id", "decision_index"]).any():
        raise AssertionError("duplicate MIMIC panel stay-stage row")
    if actions.duplicated(["stay_id", "decision_index"]).any():
        raise AssertionError("duplicate MIMIC strict-action stay-stage row")
    frame = panel.merge(
        actions,
        on=["stay_id", "decision_index", "decision_hour"],
        how="inner",
        validate="one_to_one",
    )
    frame = frame.loc[frame["cohort_core_shared_evidence"].astype(bool)].copy()
    entry = frame.loc[frame["decision_index"].eq(0)].copy()
    entry = entry.sort_values(["subject_id", "intime", "stay_id"])
    selected = entry.drop_duplicates("subject_id", keep="first")[["subject_id", "stay_id"]]
    frame = frame.merge(selected, on=["subject_id", "stay_id"], how="inner")
    if not frame.loc[frame["decision_index"].eq(0), "subject_id"].is_unique:
        raise AssertionError("MIMIC source has multiple entry stays per patient")
    return frame.sort_values(["subject_id", "decision_index"]).reset_index(drop=True)


def load_eicu_target(config: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_parquet(project_path(config["eicu_panel"]), columns=EICU_COLUMNS)
    decisions = set(int(value) for value in config["decision_indices"])
    frame = frame.loc[frame["decision_index"].isin(decisions)].copy()
    if frame.duplicated(["stay_key", "decision_index"]).any():
        raise AssertionError("duplicate eICU panel stay-stage row")
    entry = frame.loc[frame["decision_index"].eq(0)].copy()
    selected = (
        entry.sort_values(["patient_key", "stay_key"])
        .drop_duplicates("patient_key", keep="first")[["patient_key", "stay_key"]]
    )
    frame = frame.merge(selected, on=["patient_key", "stay_key"], how="inner")
    if not frame.loc[frame["decision_index"].eq(0), "patient_key"].is_unique:
        raise AssertionError("eICU target has multiple entry stays per patient")
    return frame.sort_values(["patient_key", "decision_index"]).reset_index(drop=True)


def _build_wide_domain(
    frame: pd.DataFrame,
    domain: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    if domain not in {"mimic", "eicu"}:
        raise ValueError("unknown source-qualification domain")
    history = config["common_history"]
    if domain == "mimic":
        patient_col = "subject_id"
        age_col = "anchor_age"
        entry_glucose_col = "entry_glucose_last"
        prior_iv_col = "entry_prior_strict_iv"
        action_col = "strict_iv_union"
        recent_count_col = "h_glucose_recent_n"
        recent_value_col = "h_glucose_recent_last"
        proxy_col = "h_glucose_last"
        age_hours_col = "h_glucose_time_since_hours"
        age_divisor = 1.0
    else:
        patient_col = "patient_key"
        age_col = "age_numeric"
        entry_glucose_col = "last_entry_glucose"
        prior_iv_col = "prior_positive_iv"
        action_col = "a_iv_event"
        recent_count_col = "glucose_recent_count"
        recent_value_col = "glucose_last"
        proxy_col = "glucose_last"
        age_hours_col = "glucose_minutes_since_last"
        age_divisor = 60.0

    entry = frame.loc[frame["decision_index"].eq(0)].set_index(patient_col)
    patients = entry.index
    keys = pd.Series(
        [_trajectory_key(domain, value) for value in patients], index=patients
    )
    female, sex_unknown = _female_and_unknown(entry["gender"])
    output = pd.DataFrame(index=patients)
    output["trajectory_key"] = keys
    output["id"] = keys.map(_integer_id).astype(np.int64)
    output["domain"] = domain
    output["C"] = pd.to_numeric(entry[age_col], errors="coerce").clip(
        *history["age_clip"]
    )
    output["S"] = pd.to_numeric(entry[entry_glucose_col], errors="coerce").clip(
        *history["entry_glucose_clip"]
    )
    output["female"] = female.to_numpy(dtype=np.int8)
    output["sex_unknown"] = sex_unknown.to_numpy(dtype=np.int8)
    output["prior_diabetes_common"] = (
        entry["prior_diabetes"].fillna(False).astype(bool).astype(np.int8)
    )
    output["prior_positive_iv_common"] = (
        entry[prior_iv_col].fillna(False).astype(bool).astype(np.int8)
    )

    for stage in STAGES:
        current = frame.loc[frame["decision_index"].eq(stage)].set_index(patient_col)
        output[f"eligible{stage}"] = output.index.isin(current.index).astype(np.int8)
        output[f"A{stage}"] = current[action_col].reindex(output.index).astype("float")
        count = pd.to_numeric(current[recent_count_col], errors="coerce").reindex(
            output.index
        )
        observed = count.fillna(0).ge(
            int(history["minimum_measurements_for_R"])
        ) & output[f"eligible{stage}"].eq(1)
        output[f"R{stage}"] = np.where(
            output[f"eligible{stage}"].eq(1), observed.astype(np.int8), np.nan
        )
        recent_value = pd.to_numeric(
            current[recent_value_col], errors="coerce"
        ).reindex(output.index)
        output[f"M{stage}"] = recent_value.where(observed).clip(
            *history["glucose_proxy_clip"]
        )
        proxy = pd.to_numeric(current[proxy_col], errors="coerce").reindex(output.index)
        output[f"Lproxy{stage}"] = proxy.clip(*history["glucose_proxy_clip"])
        age_hours = (
            pd.to_numeric(current[age_hours_col], errors="coerce").reindex(output.index)
            / age_divisor
        )
        output[f"Lage{stage}"] = age_hours.clip(
            *history["glucose_age_hours_clip"]
        )

    output = output.reset_index(drop=True)
    for stage in STAGES:
        eligible = output[f"eligible{stage}"].eq(1)
        output.loc[eligible, f"A{stage}"] = (
            output.loc[eligible, f"A{stage}"].astype(bool).astype(np.int8)
        )
        if output.loc[eligible, f"Lproxy{stage}"].isna().any():
            output.loc[eligible, f"Lproxy{stage}"] = output.loc[eligible, "S"]
        if output.loc[eligible, f"Lage{stage}"].isna().any():
            output.loc[eligible, f"Lage{stage}"] = history[
                "glucose_age_hours_clip"
            ][1]
        observed = eligible & output[f"R{stage}"].eq(1)
        if output.loc[observed, f"M{stage}"].isna().any():
            raise AssertionError(f"{domain} observed glucose has missing value at stage {stage}")
    return output


def build_common_panel(config: dict[str, Any]) -> pd.DataFrame:
    mimic = _build_wide_domain(load_mimic_source(config), "mimic", config)
    eicu = _build_wide_domain(load_eicu_target(config), "eicu", config)
    panel = pd.concat([mimic, eicu], ignore_index=True)
    if panel["trajectory_key"].duplicated().any() or panel["id"].duplicated().any():
        raise AssertionError("common source panel trajectory hash collision")
    for later in (1, 2):
        if (panel[f"eligible{later}"] > panel[f"eligible{later - 1}"]).any():
            raise AssertionError("source qualification risk sets are not nested")
    raw_present = RAW_IDENTIFIER_COLUMNS.intersection(panel.columns)
    if raw_present:
        raise AssertionError(f"raw identifiers persisted in common panel: {raw_present}")
    forbidden = [
        column
        for column in panel.columns
        if any(token in column.lower() for token in FORBIDDEN_OUTPUT_TOKENS)
    ]
    if forbidden:
        raise AssertionError(f"outcome/future columns persisted in common panel: {forbidden}")
    return panel


def summarize_readiness(panel: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for domain in ("mimic", "eicu"):
        subset = panel.loc[panel["domain"].eq(domain)]
        for stage in STAGES:
            at_risk = subset.loc[subset[f"eligible{stage}"].eq(1)]
            rows.append(
                {
                    "domain": domain,
                    "decision_index": stage,
                    "decision_hour": config["decision_hours"][stage],
                    "independent_patients": len(subset),
                    "risk_set_patients": len(at_risk),
                    "observed_glucose": int(at_risk[f"R{stage}"].sum()),
                    "unobserved_glucose": int(at_risk[f"R{stage}"].eq(0).sum()),
                    "action_positive": int(at_risk[f"A{stage}"].sum()),
                    "action_negative": int(at_risk[f"A{stage}"].eq(0).sum()),
                }
            )
    return pd.DataFrame(rows)


def readiness_integrity(
    panel: pd.DataFrame,
    readiness: pd.DataFrame,
    config: dict[str, Any],
    input_hash_checks: dict[str, bool],
) -> dict[str, Any]:
    patient_counts = panel.groupby("domain", observed=True).size().to_dict()
    risk_minimum = readiness.groupby("domain", observed=True)[
        "risk_set_patients"
    ].min().to_dict()
    observed_minimum = readiness.groupby("domain", observed=True)[
        "observed_glucose"
    ].min().to_dict()
    fold_table = (
        panel.assign(fold=panel["id"] % int(config["model"]["crossfit_folds"]))
        .groupby(["domain", "fold"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    required_domains = {"mimic", "eicu"}
    checks = {
        "all_input_hashes_match": all(input_hash_checks.values()),
        "both_domains_present": set(patient_counts) == required_domains,
        "minimum_independent_patients": all(
            int(patient_counts.get(domain, 0))
            >= int(config["minimum_independent_patients_per_domain"])
            for domain in required_domains
        ),
        "minimum_stage_risk_sets": bool(
            (readiness["risk_set_patients"] >= int(
                config["minimum_risk_set_patients_per_domain_stage"]
            )).all()
        ),
        "minimum_observed_value_rows": bool(
            (readiness["observed_glucose"] >= int(
                config["minimum_observed_value_rows_per_domain_stage"]
            )).all()
        ),
        "rate_cells_two_sided": bool(
            (readiness[["observed_glucose", "unobserved_glucose"]].min(axis=1) > 0).all()
        ),
        "action_cells_two_sided": bool(
            (readiness[["action_positive", "action_negative"]].min(axis=1) > 0).all()
        ),
        "trajectory_keys_unique": not panel["trajectory_key"].duplicated().any(),
        "integer_ids_unique": not panel["id"].duplicated().any(),
        "risk_sets_nested": bool(
            (panel["eligible1"] <= panel["eligible0"]).all()
            and (panel["eligible2"] <= panel["eligible1"]).all()
        ),
        "every_fold_has_both_domains": bool(
            set(fold_table.index) == required_domains
            and (fold_table.to_numpy() > 0).all()
        ),
        "raw_identifiers_absent": not bool(RAW_IDENTIFIER_COLUMNS.intersection(panel.columns)),
        "outcome_columns_absent": not any(
            any(token in column.lower() for token in FORBIDDEN_OUTPUT_TOKENS)
            for column in panel.columns
        ),
    }
    return {
        "input_hash_checks": input_hash_checks,
        "patient_counts": {key: int(value) for key, value in patient_counts.items()},
        "minimum_risk_set_counts": {key: int(value) for key, value in risk_minimum.items()},
        "minimum_observed_glucose_counts": {
            key: int(value) for key, value in observed_minimum.items()
        },
        "fold_domain_counts": {
            domain: {str(int(fold)): int(value) for fold, value in row.items()}
            for domain, row in fold_table.to_dict(orient="index").items()
        },
        "checks": checks,
        "readiness_pass": all(checks.values()),
        "outcomes_loaded": False,
        "source_borrowing_enabled": False,
    }


def run_gate(
    panel: pd.DataFrame, config: dict[str, Any]
) -> dict[str, pd.DataFrame | dict[str, Any]]:
    source = panel.loc[panel["domain"].eq("mimic")].drop(
        columns=["trajectory_key", "domain"]
    )
    target = panel.loc[panel["domain"].eq("eicu")].drop(
        columns=["trajectory_key", "domain"]
    )
    thresholds = HSOMTThresholds(
        **{
            key: value
            for key, value in config["qualification"].items()
            if key in HSOMTThresholds.__dataclass_fields__
        }
    )
    parent = evaluate_history_standardized_gate(
        source,
        target,
        config["model"],
        thresholds,
        multiplier_draws=int(config["multiplier_draws"]),
        multiplier_seed=int(config["multiplier_seed"]),
        history_sufficiency_qualified=bool(
            config["history_sufficiency_qualified"]
        ),
        extra_history_features=list(
            config["common_history"]["extra_history_features"]
        ),
        eligibility_columns=[f"eligible{stage}" for stage in STAGES],
    )
    parent_components = parent["component_results"].loc[
        parent["component_results"]["method"].eq("hs_omt")
    ].copy()
    iut_components = build_iut_component_results(
        parent_components,
        coverage=float(
            config["qualification"]["iut_componentwise_equivalence_coverage"]
        ),
        expected_critical_value=float(
            config["qualification"]["iut_expected_critical_value"]
        ),
    )
    parent_decision = parent["decisions"].loc[
        parent["decisions"]["method"].eq("hs_omt")
    ].iloc[0].to_dict()
    iut_decision = classify_iut_gate(
        parent_decision,
        iut_components,
        qualification=config["qualification"],
        coverage=float(
            config["qualification"]["iut_componentwise_equivalence_coverage"]
        ),
    )
    decisions = pd.concat(
        [parent["decisions"], pd.DataFrame([iut_decision])], ignore_index=True
    )
    components = pd.concat(
        [parent["component_results"], iut_components], ignore_index=True
    )
    return {
        "diagnostics": parent["diagnostics"],
        "components": components,
        "decisions": decisions,
        "bootstrap": parent["bootstrap"],
        "iut_decision": iut_decision,
    }


def gate_integrity(
    result: dict[str, pd.DataFrame | dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    components = result["components"]
    decisions = result["decisions"]
    iut = result["iut_decision"]
    parent = components.loc[components["method"].eq("hs_omt")].sort_values("component")
    primary = components.loc[components["method"].eq("hs_iut_omt")].sort_values(
        "component"
    )
    final_state = str(iut["identification_qualified_state"])
    checks = {
        "six_primary_components": len(primary) == 6 and primary["component"].nunique() == 6,
        "all_gate_outputs_finite": bool(
            np.isfinite(
                components[
                    ["estimate", "standard_error", "max_adjusted_p_value", "practical_margin"]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "iut_estimates_unchanged": bool(
            np.allclose(
                parent["estimate"].to_numpy(dtype=float),
                primary["estimate"].to_numpy(dtype=float),
                rtol=0.0,
                atol=0.0,
            )
        ),
        "iut_standard_errors_unchanged": bool(
            np.allclose(
                parent["standard_error"].to_numpy(dtype=float),
                primary["standard_error"].to_numpy(dtype=float),
                rtol=0.0,
                atol=0.0,
            )
        ),
        "iut_failure_flags_unchanged": bool(
            np.array_equal(
                parent["component_failed"].to_numpy(dtype=bool),
                primary["component_failed"].to_numpy(dtype=bool),
            )
        ),
        "history_sufficiency_veto_preserved": (
            bool(config["history_sufficiency_qualified"])
            or final_state == "UNCERTAIN"
        ),
        "nonpass_borrowing_zero": final_state == "PASS" or not bool(
            config["source_borrowing_enabled"]
        ),
        "one_primary_decision": int(
            decisions["method"].eq("hs_iut_omt").sum()
        ) == 1,
    }
    return {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "empirical_compatibility_state": str(iut["empirical_compatibility_state"]),
        "identification_qualified_state": final_state,
        "gate_reason": str(iut["gate_reason"]),
        "source_action": str(iut["source_action"]),
        "support_qualified": bool(iut["support_qualified"]),
        "history_sufficiency_qualified": bool(iut["history_sufficiency_qualified"]),
        "source_borrowing_weight": 0.0 if final_state != "PASS" else None,
        "checks": checks,
        "gate_integrity_pass": all(checks.values()),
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
    parser.add_argument(
        "--readiness-only",
        action="store_true",
        help="Build and audit the outcome-blind common panel without evaluating compatibility.",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = project_path(args.config)
    config = load_json(config_path)
    input_hash_checks = _assert_input_hashes(config)
    panel = build_common_panel(config)
    readiness = summarize_readiness(panel, config)
    readiness_audit = readiness_integrity(panel, readiness, config, input_hash_checks)
    private_path = project_path(config["private_common_panel"])
    output = project_path(config["output_directory"])
    private_path.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(private_path, index=False)
    readiness.to_csv(output / "crosswalk_readiness.csv", index=False)
    (output / "readiness_integrity.json").write_text(
        json.dumps(readiness_audit, indent=2), encoding="utf-8"
    )
    if not readiness_audit["readiness_pass"]:
        raise AssertionError("source-qualification common-panel readiness failed")

    manifest: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(project_path(config["protocol"])),
        "input_hash_checks": input_hash_checks,
        "common_panel_sha256": sha256_file(private_path),
        "common_panel_rows": len(panel),
        "outcomes_loaded": False,
        "readiness_only": bool(args.readiness_only),
    }
    if not args.readiness_only:
        result = run_gate(panel, config)
        integrity = gate_integrity(result, config)
        if not integrity["gate_integrity_pass"]:
            raise AssertionError("clinical source-Gate integrity failed")
        result["diagnostics"].to_csv(output / "support_diagnostics.csv", index=False)
        result["components"].to_csv(output / "component_results.csv", index=False)
        result["decisions"].to_csv(output / "source_decisions.csv", index=False)
        result["bootstrap"].to_csv(output / "multiplier_calibration.csv", index=False)
        (output / "gate_integrity.json").write_text(
            json.dumps(integrity, indent=2), encoding="utf-8"
        )
        manifest.update(
            {
                "empirical_compatibility_state": integrity[
                    "empirical_compatibility_state"
                ],
                "identification_qualified_state": integrity[
                    "identification_qualified_state"
                ],
                "source_borrowing_weight": integrity["source_borrowing_weight"],
            }
        )
    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
