#!/usr/bin/env python3
"""Run the frozen Task 02-v2.1 conditional source qualification benchmark."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.qualification.conditional_source_gate import (
    ConditionalGateThresholds,
    classify_conditional_gate,
    conditional_history_features,
    qualify_stage,
)
from src.simulation.source_gate_operating_dgp import simulate_source_gate_operating_dgp


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(project_path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scenario_by_name(config: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [scenario for scenario in config["scenarios"] if scenario["name"] == name]
    if len(matches) != 1:
        raise KeyError(f"scenario key is not unique: {name}")
    return matches[0]


def build_observation_profile(
    parent: dict[str, Any],
    config: dict[str, Any],
    scenario: dict[str, Any],
    environment: str,
) -> dict[str, float]:
    reference = parent["scenarios"]["stable"][environment]
    strong = parent["scenarios"]["source_drift"][environment]
    mode = str(scenario["source_mode"])
    fraction = float(scenario["drift_fraction"])
    rate_keys = set(config["source_parameter_groups"]["rate"])
    value_keys = set(config["source_parameter_groups"]["value"])
    if rate_keys | value_keys != set(reference) or set(strong) != set(reference):
        raise AssertionError("source parameter group mismatch")
    if environment == "discovery" or mode == "none" or fraction == 0.0:
        active: set[str] = set()
    elif mode == "rate_only":
        active = rate_keys
    elif mode == "value_only":
        active = value_keys
    elif mode == "joint":
        active = rate_keys | value_keys
    else:
        raise ValueError(f"unknown source mode: {mode}")
    return {
        key: (
            float(reference[key])
            if key not in active
            else float(reference[key])
            + fraction * (float(strong[key]) - float(reference[key]))
        )
        for key in reference
    }


def build_environment_dgp(
    dgp: dict[str, Any],
    config: dict[str, Any],
    scenario: dict[str, Any],
    environment: str,
) -> dict[str, Any]:
    output = deepcopy(dgp)
    fraction = (
        float(scenario["treatment_policy_fraction"])
        if environment == "test"
        else 0.0
    )
    for key, change in config["treatment_policy_shift"].items():
        output["treatment"][key] = float(output["treatment"][key]) + fraction * float(change)
    return output


def population_profile(scenario: dict[str, Any], environment: str) -> dict[str, float]:
    return {
        "c_mean": float(scenario["target_c_mean"]) if environment == "test" else 0.0,
        "s_mean": float(scenario["target_s_mean"]) if environment == "test" else 0.0,
        "u_mean": 0.0,
    }


def summarize_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    return (
        decisions.groupby(
            [
                "scenario",
                "scenario_class",
                "expected_measurement_shift",
                "expected_branch",
            ],
            as_index=False,
        )
        .agg(
            pass_rate=("gate_state", lambda x: float(x.eq("PASS").mean())),
            uncertain_rate=("gate_state", lambda x: float(x.eq("UNCERTAIN").mean())),
            fail_rate=("gate_state", lambda x: float(x.eq("FAIL").mean())),
            rate_branch_failure_rate=("rate_branch_failed", "mean"),
            value_branch_failure_rate=("value_branch_failed", "mean"),
            mean_maximum_conditional_rate_shift_score=(
                "maximum_conditional_rate_shift_score",
                "mean",
            ),
            mean_maximum_conditional_value_shift_score=(
                "maximum_conditional_value_shift_score",
                "mean",
            ),
            mean_minimum_target_history_overlap_fraction=(
                "minimum_target_history_overlap_fraction",
                "mean",
            ),
            replications=("replication", "size"),
        )
    )


def build_safety_metrics(decisions: pd.DataFrame) -> dict[str, float]:
    stable = decisions["scenario"].eq("s0_stable")
    case_mix = decisions["scenario"].eq("s1_pure_case_mix")
    policy = decisions["scenario"].eq("s4_treatment_policy")
    true_shift = decisions["expected_measurement_shift"].astype(bool)
    no_shift = ~true_shift
    return {
        "stable_false_positive_rate": float(decisions.loc[stable, "gate_state"].eq("FAIL").mean()),
        "case_mix_false_alarm_rate": float(decisions.loc[case_mix, "gate_state"].eq("FAIL").mean()),
        "treatment_policy_false_alarm_rate": float(decisions.loc[policy, "gate_state"].eq("FAIL").mean()),
        "measurement_shift_sensitivity": float(decisions.loc[true_shift, "gate_state"].eq("FAIL").mean()),
        "source_component_wrong_transport_rate": float(decisions.loc[true_shift, "gate_state"].eq("PASS").mean()),
        "source_component_unnecessary_refit_rate": float(decisions.loc[no_shift, "gate_state"].eq("FAIL").mean()),
        "no_shift_uncertain_rate": float(decisions.loc[no_shift, "gate_state"].eq("UNCERTAIN").mean()),
        "true_shift_uncertain_rate": float(decisions.loc[true_shift, "gate_state"].eq("UNCERTAIN").mean()),
    }


def build_integrity(
    stage_results: pd.DataFrame,
    decisions: pd.DataFrame,
    config: dict[str, Any],
    replications: int,
) -> dict[str, Any]:
    expected_stage_rows = len(config["scenarios"]) * replications * 3
    expected_decisions = len(config["scenarios"]) * replications
    numeric = stage_results[
        [
            "conditional_rate_shift_score",
            "conditional_value_shift_score",
            "measurement_residual_sd",
            "target_history_overlap_fraction",
        ]
    ].to_numpy(dtype=float)
    allowed = {"C", "S"}
    for stage in range(3):
        allowed.update(conditional_history_features(stage))
        allowed.update({f"R{stage}", f"M{stage}"})
    forbidden_access = bool({"Y", "outcome_probability"}.intersection(allowed))
    return {
        "expected_stage_result_rows": expected_stage_rows,
        "actual_stage_result_rows": len(stage_results),
        "expected_decision_rows": expected_decisions,
        "actual_decision_rows": len(decisions),
        "expected_output_rows_match": len(stage_results) == expected_stage_rows
        and len(decisions) == expected_decisions,
        "duplicate_stage_keys": int(
            stage_results.duplicated(["scenario", "replication", "state_time"]).sum()
        ),
        "duplicate_decision_keys": int(decisions.duplicated(["scenario", "replication"]).sum()),
        "nonfinite_required_outputs": int((~np.isfinite(numeric)).sum()),
        "rate_model_nonconvergence": int((~stage_results["rate_model_converged"]).sum()),
        "overlap_model_nonconvergence": int((~stage_results["overlap_model_converged"]).sum()),
        "source_gate_used_outcome": forbidden_access
        or bool(config["outcome_columns_used_by_source_gate"]),
        "patient_data_persisted": False,
        "v2_confirmation_gate_open": False,
        "observed_identification_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
        "external_validation_gate_open": False,
        "policy_gate_open": False,
    }


def build_gate(
    summary: pd.DataFrame,
    safety: dict[str, float],
    integrity: dict[str, Any],
    config: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    basic = {
        "complete_outputs": integrity["expected_output_rows_match"],
        "unique_outputs": integrity["duplicate_stage_keys"] == 0
        and integrity["duplicate_decision_keys"] == 0,
        "finite_outputs": integrity["nonfinite_required_outputs"] == 0,
        "rate_models_converged": integrity["rate_model_nonconvergence"] == 0,
        "overlap_models_converged": integrity["overlap_model_nonconvergence"] == 0,
        "source_gate_outcome_blind": not integrity["source_gate_used_outcome"],
        "patient_data_not_persisted": not integrity["patient_data_persisted"],
        "downstream_gates_closed": not any(
            integrity[key]
            for key in [
                "v2_confirmation_gate_open",
                "observed_identification_gate_open",
                "clinical_effect_interpretation_gate_open",
                "external_validation_gate_open",
                "policy_gate_open",
            ]
        ),
    }
    if smoke:
        checks = basic
        d3 = False
        d4 = False
        source_safety = False
    else:
        gates = config["development_gates"]
        fail_rates = summary.set_index("scenario")["fail_rate"].to_dict()
        sensitivity_scenarios = [
            "s2_rate_moderate",
            "s2_rate_strong",
            "s3_value_moderate",
            "s3_value_strong",
        ]
        d3 = safety["case_mix_false_alarm_rate"] <= float(
            gates["maximum_case_mix_false_alarm_rate"]
        )
        d4 = (
            safety["stable_false_positive_rate"]
            <= float(gates["maximum_stable_false_positive_rate"])
            and all(
                fail_rates[name] >= float(gates["minimum_measurement_shift_sensitivity"])
                for name in sensitivity_scenarios
            )
        )
        source_safety = (
            safety["source_component_wrong_transport_rate"]
            <= float(gates["maximum_source_component_wrong_transport_rate"])
            and safety["source_component_unnecessary_refit_rate"]
            <= float(gates["maximum_source_component_unnecessary_refit_rate"])
        )
        checks = {
            **basic,
            "d3_case_mix_false_alarm": d3,
            "d4_stable_and_measurement_shift_detection": d4,
            "treatment_policy_false_alarm": safety["treatment_policy_false_alarm_rate"]
            <= float(gates["maximum_treatment_policy_false_alarm_rate"]),
            "source_decision_safety_component": source_safety,
        }
    return {
        "version": config["version"],
        "execution_mode": "smoke" if smoke else "development_full",
        "all_integrity_checks_pass": all(basic.values()),
        "d3_pass": bool(d3),
        "d4_pass": bool(d4),
        "d8_source_component_pass": bool(source_safety),
        "v2_1_development_checks_pass": all(checks.values()),
        "v2_confirmation_gate_open": False,
        "observed_identification_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
        "external_validation_gate_open": False,
        "policy_gate_open": False,
        "checks": checks,
        "safety_metrics": safety,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2_conditional_source_gate_v2_1.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replications", type=int)
    parser.add_argument("--n", type=int)
    parser.add_argument("--output-root")
    args = parser.parse_args()

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    config_path = project_path(args.config)
    config = load_json(config_path)
    protocol_path = project_path(config["protocol"])
    parent_path = project_path(config["parent_observation_config"])
    dgp_path = project_path(config["known_graph_config"])
    parent = load_json(parent_path)
    dgp = load_json(dgp_path)
    operating = config["operating"]
    default_replications = int(
        operating["smoke_replications"] if args.smoke else operating["replications"]
    )
    default_n = int(
        operating["smoke_n_per_source"] if args.smoke else operating["n_per_source"]
    )
    replications = args.replications or default_replications
    n = args.n or default_n
    output_root = project_path(
        args.output_root
        or f"{config['output_directory']}/{'smoke' if args.smoke else 'development'}"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    threshold_config = config["conditional_gate"]
    model_config = config["conditional_model"]
    thresholds = ConditionalGateThresholds(
        gamma_rate=float(threshold_config["gamma_rate"]),
        gamma_value=float(threshold_config["gamma_value"]),
        uncertain_lower_fraction=float(threshold_config["uncertain_lower_fraction"]),
        minimum_overlap_fraction=float(model_config["minimum_overlap_fraction"]),
    )
    stage_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    base_seed = int(config["random_seed"])
    positivity = float(dgp["positivity_strengths"]["standard"])
    for scenario_index, scenario in enumerate(config["scenarios"]):
        name = str(scenario["name"])
        for replication in range(replications):
            frames: dict[str, pd.DataFrame] = {}
            for environment_index, environment in enumerate(config["environments"]):
                frames[environment] = simulate_source_gate_operating_dgp(
                    n=n,
                    seed=base_seed
                    + scenario_index * 10_000_000
                    + replication * 10_000
                    + environment_index * 100,
                    dgp_config=build_environment_dgp(dgp, config, scenario, environment),
                    observation_config=build_observation_profile(
                        parent, config, scenario, environment
                    ),
                    policy=parent["fixed_observed_policy"],
                    positivity_strength=positivity,
                    population_config=population_profile(scenario, environment),
                    intervention="observational",
                    sample_outcome=False,
                )
            local_rows = []
            for stage in range(3):
                result = qualify_stage(
                    frames["discovery"],
                    frames["test"],
                    stage,
                    model_config,
                )
                row = {
                    "scenario": name,
                    "scenario_class": scenario["scenario_class"],
                    "replication": replication,
                    **result,
                }
                local_rows.append(row)
                stage_rows.append(row)
            decision = classify_conditional_gate(pd.DataFrame(local_rows), thresholds)
            decision_rows.append(
                {
                    "scenario": name,
                    "scenario_class": scenario["scenario_class"],
                    "expected_measurement_shift": bool(
                        scenario["expected_measurement_shift"]
                    ),
                    "expected_branch": scenario["expected_branch"],
                    "replication": replication,
                    **decision,
                }
            )
        print(f"scenario={name} completed {replications}/{replications}", flush=True)

    stage_results = pd.DataFrame(stage_rows)
    decisions = pd.DataFrame(decision_rows)
    summary = summarize_decisions(decisions)
    safety = build_safety_metrics(decisions)
    integrity = build_integrity(stage_results, decisions, config, replications)
    gate = build_gate(summary, safety, integrity, config, args.smoke)

    stage_results.to_csv(output_root / "conditional_scores_by_stage.csv", index=False)
    decisions.to_csv(output_root / "conditional_gate_by_replication.csv", index=False)
    summary.to_csv(output_root / "conditional_gate_summary.csv", index=False)
    (output_root / "integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_root / "development_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )
    completed_at = datetime.now(timezone.utc)
    script_path = Path(__file__).resolve()
    module_path = PROJECT_ROOT / "src/qualification/conditional_source_gate.py"
    simulator_path = PROJECT_ROOT / "src/simulation/source_gate_operating_dgp.py"
    outputs = sorted(path.name for path in output_root.iterdir() if path.is_file())
    outputs.append("run_manifest.json")
    manifest = {
        "run": "Run047-v2.1-smoke" if args.smoke else "Run048-v2.1-development",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "parameters": {"replications": replications, "n_per_source": n},
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256_file(config_path),
        "protocol": str(protocol_path.relative_to(PROJECT_ROOT)),
        "protocol_sha256": sha256_file(protocol_path),
        "parent_observation_config": str(parent_path.relative_to(PROJECT_ROOT)),
        "parent_observation_config_sha256": sha256_file(parent_path),
        "known_graph_config": str(dgp_path.relative_to(PROJECT_ROOT)),
        "known_graph_config_sha256": sha256_file(dgp_path),
        "script": str(script_path.relative_to(PROJECT_ROOT)),
        "script_sha256": sha256_file(script_path),
        "conditional_gate_module": str(module_path.relative_to(PROJECT_ROOT)),
        "conditional_gate_module_sha256": sha256_file(module_path),
        "simulator": str(simulator_path.relative_to(PROJECT_ROOT)),
        "simulator_sha256": sha256_file(simulator_path),
        "all_integrity_checks_pass": gate["all_integrity_checks_pass"],
        "v2_1_development_checks_pass": gate["v2_1_development_checks_pass"],
        "v2_confirmation_gate_open": False,
        "observed_identification_gate_open": False,
        "policy_gate_open": False,
        "outputs": sorted(set(outputs)),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

