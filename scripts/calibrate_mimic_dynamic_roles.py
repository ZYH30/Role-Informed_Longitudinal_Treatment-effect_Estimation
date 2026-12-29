#!/usr/bin/env python3
"""Freeze empirical MIMIC roles from discovery/calibration block signals."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configuration import load_json_with_extends


BASELINE_BLOCKS = {"baseline_demographics", "baseline_comorbidity"}


def load_json(path: Path) -> dict[str, object]:
    return load_json_with_extends(path)


def pair_signals(signals: pd.DataFrame) -> pd.DataFrame:
    values = [
        "delta_loss",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_probability_positive",
    ]
    paired = signals.pivot(
        index=["decision_index", "target", "target_type", "block"],
        columns="evaluation_sample",
        values=values,
    ).reset_index()
    paired.columns = [
        "decision_index",
        "target",
        "target_type",
        "block",
        "calibration_delta",
        "discovery_delta",
        "calibration_ci_lower",
        "discovery_ci_lower",
        "calibration_ci_upper",
        "discovery_ci_upper",
        "calibration_probability_positive",
        "discovery_probability_positive",
    ]
    return paired


def evidence_status(row: pd.Series, threshold: float) -> str:
    present = bool(
        row["calibration_delta"] >= threshold
        and row["discovery_delta"] >= threshold
        and row["calibration_ci_lower"] > 0
        and row["discovery_ci_lower"] > 0
    )
    absent = bool(
        row["calibration_ci_upper"] < threshold
        and row["discovery_ci_upper"] < threshold
    )
    if present:
        return "present"
    if absent:
        return "absent"
    return "uncertain"


def add_statuses(
    paired: pd.DataFrame, binary_threshold: float, regression_threshold: float
) -> pd.DataFrame:
    output = paired.copy()
    output["practical_threshold"] = np.where(
        output["target_type"].eq("binary"),
        binary_threshold,
        regression_threshold,
    )
    output["status"] = [
        evidence_status(row, float(row.practical_threshold))
        for _, row in output.iterrows()
    ]
    return output


def pair_trace(trace: pd.DataFrame, binary_threshold: float) -> pd.DataFrame:
    values = [
        "delta_loss",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_probability_positive",
    ]
    paired = trace.pivot(
        index=["decision_index", "block"],
        columns="evaluation_sample",
        values=values,
    ).reset_index()
    paired.columns = [
        "decision_index",
        "block",
        "calibration_delta",
        "discovery_delta",
        "calibration_ci_lower",
        "discovery_ci_lower",
        "calibration_ci_upper",
        "discovery_ci_upper",
        "calibration_probability_positive",
        "discovery_probability_positive",
    ]
    paired["status"] = [
        evidence_status(row, binary_threshold) for _, row in paired.iterrows()
    ]
    return paired


def future_status(terminal: str, state: str) -> str:
    if terminal == "present" or state == "present":
        return "present"
    if terminal == "absent" and state == "absent":
        return "absent"
    return "uncertain"


def empirical_role(
    treatment: str, future: str, descendant: str
) -> tuple[str, str]:
    if treatment == "present" and future == "present":
        return "C", "replicated_treatment_and_biological_future_signal"
    if treatment == "absent" and future == "present":
        if descendant in {"present", "uncertain"}:
            return "abstain", "future_signal_with_descendant_or_collider_risk"
        return "S", "replicated_future_without_practical_treatment_signal"
    if treatment == "present" and future == "absent":
        return "E", "treatment_only_empirical_signal"
    if treatment == "absent" and future == "absent":
        return "E", "no_practical_treatment_or_biological_future_signal"
    return "abstain", "uncertain_treatment_or_biological_future_signal"


def build_roles(
    statuses: pd.DataFrame,
    trace: pd.DataFrame,
    blocks: list[str],
    stages: list[int],
    semantic: dict[str, object],
) -> pd.DataFrame:
    lookup = statuses.set_index(["decision_index", "block", "target"])["status"]
    trace_lookup = trace.set_index(["decision_index", "block"])["status"]
    process_blocks = set(semantic["process_blocks"])
    era_sensitive = set(semantic["era_sensitive_blocks"])
    rows: list[dict[str, object]] = []
    for stage in stages:
        for block in blocks:
            treatment = lookup.loc[(stage, block, "treatment")]
            terminal = lookup.loc[(stage, block, "terminal_harm")]
            state = lookup.loc[(stage, block, "next_glucose")]
            observation = lookup.loc[(stage, block, "next_glucose_observed")]
            retention = lookup.loc[(stage, block, "retention")]
            future = future_status(terminal, state)
            if stage == 0 or block in BASELINE_BLOCKS:
                descendant = "not_applicable_baseline_or_first_decision"
            else:
                descendant = trace_lookup.loc[(stage, block)]
            empirical, empirical_reason = empirical_role(
                treatment, future, descendant
            )
            if empirical == "C":
                audited = "C"
                abstention_reason = ""
            elif empirical in {"S", "E"}:
                audited = "abstain"
                abstention_reason = f"semantic_adjudication_required_for_empirical_{empirical}"
            else:
                audited = "abstain"
                abstention_reason = empirical_reason
            flags: list[str] = []
            if block in process_blocks:
                flags.append("measurement_process")
            if block in era_sensitive:
                flags.append("era_sensitive")
            if descendant == "present":
                flags.append("prior_action_trace")
            rows.append(
                {
                    "decision_index": stage,
                    "block": block,
                    "treatment_status": treatment,
                    "terminal_harm_status": terminal,
                    "next_glucose_status": state,
                    "biological_future_status": future,
                    "next_glucose_observation_status": observation,
                    "retention_status": retention,
                    "prior_action_trace_status": descendant,
                    "empirical_role": empirical,
                    "empirical_reason": empirical_reason,
                    "audited_role": audited,
                    "abstention_reason": abstention_reason,
                    "semantic_flags": "|".join(flags),
                    "allowed_strict_adjustment": audited == "C",
                    "allowed_safe_fallback_adjustment": audited in {"C", "abstain"},
                    "allowed_outcome_q": audited in {"C", "S", "abstain"},
                    "allowed_reference_propensity": True,
                    "allowed_observation_model": observation != "absent",
                    "allowed_exit_model": retention != "absent",
                    "allowed_policy_state": False,
                    "history_only_violation": 0,
                }
            )
    return pd.DataFrame(rows)


def threshold_sensitivity(
    paired: pd.DataFrame,
    trace_raw: pd.DataFrame,
    blocks: list[str],
    stages: list[int],
    binary_values: list[float],
    regression_values: list[float],
    semantic: dict[str, object],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for binary_threshold in binary_values:
        for regression_threshold in regression_values:
            statuses = add_statuses(
                paired, binary_threshold, regression_threshold
            )
            trace = pair_trace(trace_raw, binary_threshold)
            roles = build_roles(statuses, trace, blocks, stages, semantic)
            counts = roles.groupby("empirical_role").size().to_dict()
            glycemic = roles.loc[roles["block"].eq("glycemic_state")]
            rows.append(
                {
                    "binary_threshold": binary_threshold,
                    "regression_threshold": regression_threshold,
                    "n_C": int(counts.get("C", 0)),
                    "n_S": int(counts.get("S", 0)),
                    "n_E": int(counts.get("E", 0)),
                    "n_abstain": int(counts.get("abstain", 0)),
                    "glycemic_state_C_at_all_times": bool(
                        len(glycemic) == len(stages)
                        and glycemic["empirical_role"].eq("C").all()
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mimic_dynamic_role.json")
    parser.add_argument(
        "--threshold-config",
        default="configs/mimic_dynamic_role_thresholds_v1_1.json",
    )
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/role_calibration_v1_1",
    )
    args = parser.parse_args()
    config = load_json(Path(args.config))
    threshold_config = load_json(Path(args.threshold_config))
    signal_root = Path(str(threshold_config["signal_results"]))
    signal_manifest = load_json(signal_root / "run_manifest.json")
    signal_audit = load_json(signal_root / "signal_integrity_audit.json")
    signals = pd.read_csv(signal_root / "block_relevance_signals.csv")
    trace_raw = pd.read_csv(signal_root / "prior_action_trace_signals.csv")
    paired = pair_signals(signals)
    binary_threshold = float(
        threshold_config["thresholds"]["binary_delta_log_loss"]
    )
    regression_threshold = float(
        threshold_config["thresholds"]["standardized_regression_delta_mse"]
    )
    statuses = add_statuses(paired, binary_threshold, regression_threshold)
    trace = pair_trace(trace_raw, binary_threshold)
    blocks = list(config["candidate_blocks"])
    stages = list(config["decision_indices"])
    roles = build_roles(
        statuses,
        trace,
        blocks,
        stages,
        threshold_config["semantic_audit"],
    )
    sensitivity = threshold_sensitivity(
        paired,
        trace_raw,
        blocks,
        stages,
        config["block_signal_protocol"]["candidate_practical_thresholds"][
            "binary_delta_log_loss"
        ],
        config["block_signal_protocol"]["candidate_practical_thresholds"][
            "standardized_regression_delta_mse"
        ],
        threshold_config["semantic_audit"],
    )

    expected_rows = len(blocks) * len(stages)
    glycemic = roles.loc[roles["block"].eq("glycemic_state")]
    audit = {
        "source_signal_integrity_pass": bool(
            signal_audit["all_integrity_checks_pass"]
        ),
        "validation_or_test_rows_used": int(
            signal_manifest["validation_or_test_rows_used"]
        ),
        "role_rows": len(roles),
        "expected_role_rows": expected_rows,
        "duplicate_role_keys": int(
            roles.duplicated(["decision_index", "block"]).sum()
        ),
        "history_only_violations": int(roles["history_only_violation"].sum()),
        "glycemic_state_C_at_all_times": bool(
            len(glycemic) == len(stages)
            and glycemic["empirical_role"].eq("C").all()
        ),
        "glycemic_state_C_across_threshold_grid": bool(
            sensitivity["glycemic_state_C_at_all_times"].all()
        ),
        "automatic_clinical_exclusions": int(roles["audited_role"].eq("E").sum()),
        "automatic_precision_only_assignments": int(
            roles["audited_role"].eq("S").sum()
        ),
        "audited_abstention_fraction": float(
            roles["audited_role"].eq("abstain").mean()
        ),
    }
    audit["role_calibration_gate_pass"] = bool(
        audit["source_signal_integrity_pass"]
        and audit["validation_or_test_rows_used"] == 0
        and audit["role_rows"] == audit["expected_role_rows"]
        and audit["duplicate_role_keys"] == 0
        and audit["history_only_violations"] == 0
        and audit["glycemic_state_C_at_all_times"]
        and audit["glycemic_state_C_across_threshold_grid"]
        and audit["automatic_clinical_exclusions"] == 0
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    statuses.to_csv(output_root / "paired_block_signal_summary.csv", index=False)
    trace.to_csv(output_root / "paired_prior_action_trace_summary.csv", index=False)
    roles.to_csv(output_root / "calibrated_dynamic_roles.csv", index=False)
    sensitivity.to_csv(output_root / "threshold_sensitivity.csv", index=False)
    (output_root / "role_calibration_gate.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "threshold_config": threshold_config,
        "signal_manifest": signal_manifest,
        "validation_or_test_role_results_used": False,
        "role_informed_effect_results_used": False,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(roles.to_string(index=False))
    print(json.dumps(audit, indent=2))
    if not audit["role_calibration_gate_pass"]:
        raise SystemExit("MIMIC role calibration gate failed")


if __name__ == "__main__":
    main()
