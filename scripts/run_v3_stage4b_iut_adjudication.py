#!/usr/bin/env python3
"""Run frozen-seed Stage 4b adjudication for HS-IUT-OMT.

The expensive score construction is delegated to the frozen Stage 4.0 runner.
This runner adds one auditable layer: componentwise TOST intervals combined by
an intersection-union rule for PASS.  The parent's max-multiplier FAIL channel
and all identification/support vetoes remain unchanged.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v3_stage4_source_qualification import (
    build_integrity as build_parent_integrity,
    load_json,
    project_path,
    run_replication_task as run_parent_replication_task,
    summarize_decisions,
)
from src.qualification.v3_iut_equivalence_gate import (
    build_iut_component_results,
    classify_iut_gate,
    normal_equivalence_critical_value,
)


UINT32_MAX = 2**32 - 1
PRIMARY_COMPONENTS = 6
PARENT_PRIMARY_METHOD = "hs_omt"
PRIMARY_METHOD = "hs_iut_omt"
PARENT_ORACLE_METHOD = "oracle_full_history_hs_omt"
ORACLE_METHOD = "oracle_full_history_hs_iut_omt"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_unique_json(path: Path) -> dict[str, Any]:
    """Load a config while rejecting silently shadowed duplicate JSON keys."""
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise ValueError(f"duplicate JSON key in Stage 4b config: {key}")
            output[key] = value
        return output

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def validate_frozen_design(
    config: dict[str, Any], parent: dict[str, Any]
) -> dict[str, Any]:
    """Fail before result generation if any frozen parent/design item changed."""
    hash_checks: dict[str, bool] = {}
    observed_hashes: dict[str, str] = {}
    for relative, expected in config["required_parent_sha256"].items():
        path = project_path(relative)
        observed = sha256_file(path)
        observed_hashes[relative] = observed
        hash_checks[relative] = observed == expected
    if not all(hash_checks.values()):
        failed = [key for key, value in hash_checks.items() if not value]
        raise AssertionError(f"frozen Stage 4 parent hash mismatch: {failed}")

    equality_checks = {
        "parent_method": config["parent_method"] == PARENT_PRIMARY_METHOD,
        "primary_method": config["primary_method"] == PRIMARY_METHOD,
        "development_gates": config["development_gates"]
        == parent["development_gates"],
        "equivalence_coverage": float(config["equivalence"]["component_coverage"])
        == float(parent["qualification"]["equivalence_simultaneous_coverage"]),
        "failure_alpha_unchanged": float(
            parent["qualification"]["failure_familywise_alpha"]
        )
        == 0.05,
        "rate_margin_unchanged": float(
            parent["qualification"]["rate_practical_margin"]
        )
        == 0.06,
        "value_margin_unchanged": float(
            parent["qualification"]["value_standardized_practical_margin"]
        )
        == 0.15,
        "eleven_scenarios": len(parent["scenarios"]) == 11,
        "outcome_blind": parent["outcome_columns_used_by_source_gate"] == [],
        "downstream_closed_before_run": not any(
            bool(config[field])
            for field in [
                "whole_pipeline_inference_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            ]
        ),
        "worker_count": int(config["execution"]["workers"]) == 4,
    }
    thread_environment = config["execution"]["thread_environment"]
    for variable, expected in thread_environment.items():
        equality_checks[f"thread_environment_{variable}"] = (
            os.environ.get(variable) == str(expected)
        )
    expected_critical = float(config["equivalence"]["critical_value"])
    equality_checks["iut_critical_value"] = bool(
        np.isclose(
            normal_equivalence_critical_value(
                float(config["equivalence"]["component_coverage"])
            ),
            expected_critical,
            rtol=0.0,
            atol=1e-14,
        )
    )
    seeds = [
        int(config["seeds"][key])
        for key in ["smoke", "independent_adjudication", "formal_development"]
    ]
    equality_checks["unique_stage4b_seeds"] = len(seeds) == len(set(seeds))
    equality_checks["uint32_master_seeds"] = all(0 <= seed <= UINT32_MAX for seed in seeds)
    maximum_derived_seed = (
        max(seeds)
        + (len(parent["scenarios"]) - 1) * 10_000_000
        + (int(config["operating"]["formal_replications"]) - 1) * 10_000
        + 100
        + int(config["seeds"]["multiplier_offset"])
    )
    equality_checks["uint32_derived_seed_namespace"] = maximum_derived_seed <= UINT32_MAX
    if not all(equality_checks.values()):
        failed = [key for key, value in equality_checks.items() if not value]
        raise AssertionError(f"Stage 4b design mismatch: {failed}")
    return {
        "frozen_parent_hash_checks": hash_checks,
        "observed_parent_sha256": observed_hashes,
        "design_equality_checks": equality_checks,
        "maximum_derived_seed": maximum_derived_seed,
        "design_matches_contract": True,
    }


def _add_iut_method(
    result: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    parent: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    stage_scores = pd.DataFrame(result["stage_scores"])
    decisions = pd.DataFrame(result["decisions"])
    calibration = pd.DataFrame(result["bootstrap"])
    coverage = float(config["equivalence"]["component_coverage"])
    expected_critical = float(config["equivalence"]["critical_value"])

    parent_components = stage_scores.loc[
        stage_scores["method"].eq(PARENT_PRIMARY_METHOD)
    ].copy()
    parent_decisions = decisions.loc[decisions["method"].eq(PARENT_PRIMARY_METHOD)]
    if len(parent_decisions) != 1:
        raise AssertionError("one parent HS-OMT decision is required per replication")
    iut_components = build_iut_component_results(
        parent_components,
        coverage=coverage,
        parent_method=PARENT_PRIMARY_METHOD,
        new_method=PRIMARY_METHOD,
        expected_critical_value=expected_critical,
    )
    iut_decision = classify_iut_gate(
        parent_decisions.iloc[0].to_dict(),
        iut_components,
        qualification=parent["qualification"],
        coverage=coverage,
        parent_method=PARENT_PRIMARY_METHOD,
        new_method=PRIMARY_METHOD,
    )

    added_components = [iut_components]
    added_decisions = [iut_decision]
    oracle_components = stage_scores.loc[
        stage_scores["method"].eq(PARENT_ORACLE_METHOD)
    ].copy()
    oracle_decisions = decisions.loc[decisions["method"].eq(PARENT_ORACLE_METHOD)]
    if len(oracle_components) or len(oracle_decisions):
        if len(oracle_components) != PRIMARY_COMPONENTS or len(oracle_decisions) != 1:
            raise AssertionError("incomplete parent full-history oracle result")
        iut_oracle_components = build_iut_component_results(
            oracle_components,
            coverage=coverage,
            parent_method=PARENT_ORACLE_METHOD,
            new_method=ORACLE_METHOD,
            expected_critical_value=expected_critical,
        )
        iut_oracle_decision = classify_iut_gate(
            oracle_decisions.iloc[0].to_dict(),
            iut_oracle_components,
            qualification=parent["qualification"],
            coverage=coverage,
            parent_method=PARENT_ORACLE_METHOD,
            new_method=ORACLE_METHOD,
        )
        added_components.append(iut_oracle_components)
        added_decisions.append(iut_oracle_decision)

    parent_calibration = calibration.loc[
        calibration["method"].eq(PARENT_PRIMARY_METHOD)
    ]
    if len(parent_calibration) != 1:
        raise AssertionError("one parent HS-OMT calibration row is required")
    iut_calibration = parent_calibration.copy()
    iut_calibration["parent_method"] = PARENT_PRIMARY_METHOD
    iut_calibration["method"] = PRIMARY_METHOD
    iut_calibration["equivalence_joint_rule"] = (
        "intersection_union_all_components"
    )
    iut_calibration["componentwise_equivalence_coverage"] = coverage
    iut_calibration["componentwise_equivalence_critical_value"] = expected_critical
    iut_calibration["failure_rule_unchanged"] = True

    return {
        "stage_scores": result["stage_scores"]
        + pd.concat(added_components, ignore_index=True).to_dict("records"),
        "baseline_scores": result["baseline_scores"],
        "decisions": result["decisions"] + added_decisions,
        "bootstrap": result["bootstrap"] + iut_calibration.to_dict("records"),
    }


def run_replication_task(
    task: tuple[
        tuple[Any, ...],
        dict[str, Any],
        dict[str, Any],
    ]
) -> dict[str, list[dict[str, Any]]]:
    parent_task, config, parent = task
    result = run_parent_replication_task(parent_task)
    return _add_iut_method(result, config, parent)


def _maximum_exact_numeric_difference(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: list[str],
) -> float:
    difference = np.abs(
        left[columns].to_numpy(dtype=float) - right[columns].to_numpy(dtype=float)
    )
    return float(np.max(difference)) if difference.size else 0.0


def build_integrity(
    stage_scores: pd.DataFrame,
    decisions: pd.DataFrame,
    calibration: pd.DataFrame,
    parent_integrity: dict[str, Any],
    scenarios: list[dict[str, Any]],
    replications: int,
    design_audit: dict[str, Any],
    coverage: float,
) -> dict[str, Any]:
    primary = stage_scores.loc[stage_scores["method"].eq(PRIMARY_METHOD)].copy()
    parent = stage_scores.loc[stage_scores["method"].eq(PARENT_PRIMARY_METHOD)].copy()
    primary_decisions = decisions.loc[decisions["method"].eq(PRIMARY_METHOD)].copy()
    parent_decisions = decisions.loc[
        decisions["method"].eq(PARENT_PRIMARY_METHOD)
    ].copy()
    primary_calibration = calibration.loc[
        calibration["method"].eq(PRIMARY_METHOD)
    ].copy()
    expected_decisions = len(scenarios) * replications
    expected_components = expected_decisions * PRIMARY_COMPONENTS

    component_keys = ["scenario", "replication", "component"]
    decision_keys = ["scenario", "replication"]
    compare_parent = parent.sort_values(component_keys).reset_index(drop=True)
    compare_primary = primary.sort_values(component_keys).reset_index(drop=True)
    component_keys_match = compare_parent[component_keys].equals(
        compare_primary[component_keys]
    )
    exact_columns = [
        "estimate",
        "standard_error",
        "max_adjusted_p_value",
        "practical_margin",
        "absolute_z",
        "target_history_overlap_fraction",
        "source_weight_ess_fraction",
        "source_probability_clip_fraction",
        "maximum_weighted_absolute_smd",
    ]
    maximum_parent_numeric_difference = (
        _maximum_exact_numeric_difference(compare_parent, compare_primary, exact_columns)
        if component_keys_match
        else float("inf")
    )
    failure_flag_disagreements = (
        int(
            np.not_equal(
                compare_parent["component_failed"].astype(bool).to_numpy(),
                compare_primary["component_failed"].astype(bool).to_numpy(),
            ).sum()
        )
        if component_keys_match
        else expected_components
    )
    history_feature_disagreements = (
        int(
            np.not_equal(
                compare_parent["history_features"].astype(str).to_numpy(),
                compare_primary["history_features"].astype(str).to_numpy(),
            ).sum()
        )
        if component_keys_match
        else expected_components
    )

    compare_parent_decisions = parent_decisions.sort_values(decision_keys).reset_index(
        drop=True
    )
    compare_primary_decisions = primary_decisions.sort_values(decision_keys).reset_index(
        drop=True
    )
    decision_keys_match = compare_parent_decisions[decision_keys].equals(
        compare_primary_decisions[decision_keys]
    )
    branch_failure_disagreements = 0
    if decision_keys_match:
        for column in ["rate_branch_failed", "value_branch_failed"]:
            branch_failure_disagreements += int(
                np.not_equal(
                    compare_parent_decisions[column].astype(bool).to_numpy(),
                    compare_primary_decisions[column].astype(bool).to_numpy(),
                ).sum()
            )
    else:
        branch_failure_disagreements = expected_decisions * 2

    critical = normal_equivalence_critical_value(coverage)
    expected_lower = (
        primary["estimate"].to_numpy(dtype=float)
        - critical * primary["standard_error"].to_numpy(dtype=float)
    )
    expected_upper = (
        primary["estimate"].to_numpy(dtype=float)
        + critical * primary["standard_error"].to_numpy(dtype=float)
    )
    maximum_iut_interval_identity_error = float(
        max(
            np.max(
                np.abs(
                    primary["componentwise_equivalence_lower"].to_numpy(dtype=float)
                    - expected_lower
                )
            ),
            np.max(
                np.abs(
                    primary["componentwise_equivalence_upper"].to_numpy(dtype=float)
                    - expected_upper
                )
            ),
        )
    )

    numeric_columns = exact_columns + [
        "componentwise_equivalence_lower",
        "componentwise_equivalence_upper",
        "componentwise_equivalence_critical_value",
    ]
    numeric = primary[numeric_columns].to_numpy(dtype=float)
    temporal_violations = 0
    for row in primary.itertuples(index=False):
        features = set(str(row.history_features).split("|"))
        stage = int(row.state_time)
        forbidden = {"Y", "outcome_probability", f"A{stage}", f"R{stage}", f"M{stage}"}
        for future in range(stage + 1, 4):
            forbidden.update(
                {
                    f"A{future}",
                    f"R{future}",
                    f"M{future}",
                    f"Lproxy{future}",
                    f"Lage{future}",
                }
            )
        temporal_violations += int(bool(features.intersection(forbidden)))

    integrity: dict[str, Any] = {
        "design_matches_contract": bool(design_audit["design_matches_contract"]),
        "all_parent_source_hashes_match": all(
            design_audit["frozen_parent_hash_checks"].values()
        ),
        "parent_stage4_execution_integrity_pass": bool(
            parent_integrity["integrity_pass"]
        ),
        "expected_primary_decision_rows": expected_decisions,
        "observed_primary_decision_rows": len(primary_decisions),
        "expected_primary_component_rows": expected_components,
        "observed_primary_component_rows": len(primary),
        "expected_primary_calibration_rows": expected_decisions,
        "observed_primary_calibration_rows": len(primary_calibration),
        "duplicate_primary_decision_keys": int(
            primary_decisions.duplicated([*decision_keys, "method"]).sum()
        ),
        "duplicate_primary_component_keys": int(
            primary.duplicated([*component_keys, "method"]).sum()
        ),
        "duplicate_primary_calibration_keys": int(
            primary_calibration.duplicated([*decision_keys, "method"]).sum()
        ),
        "nonfinite_primary_outputs": int((~np.isfinite(numeric)).sum()),
        "source_model_nonconvergence": int(
            (~primary["source_models_converged"].astype(bool)).sum()
        ),
        "response_model_nonconvergence": int(
            (~primary["response_models_converged"].astype(bool)).sum()
        ),
        "history_only_violations": temporal_violations,
        "outcome_access_violations": int(
            primary["history_features"]
            .fillna("")
            .str.contains(
                r"(?:^|\|)(?:Y|outcome_probability)(?:$|\|)", regex=True
            )
            .sum()
        ),
        "parent_component_keys_match": bool(component_keys_match),
        "maximum_parent_numeric_difference": maximum_parent_numeric_difference,
        "failure_flag_disagreements_vs_parent": failure_flag_disagreements,
        "history_feature_disagreements_vs_parent": history_feature_disagreements,
        "parent_decision_keys_match": bool(decision_keys_match),
        "branch_failure_disagreements_vs_parent": branch_failure_disagreements,
        "maximum_iut_interval_identity_error": maximum_iut_interval_identity_error,
        "failure_rule_unchanged_flags_false": int(
            (~primary["failure_rule_unchanged"].astype(bool)).sum()
        ),
        "patient_level_trajectories_persisted": False,
        "parent_integrity": parent_integrity,
        "design_audit": design_audit,
    }
    integrity["integrity_pass"] = bool(
        integrity["design_matches_contract"]
        and integrity["all_parent_source_hashes_match"]
        and integrity["parent_stage4_execution_integrity_pass"]
        and integrity["observed_primary_decision_rows"] == expected_decisions
        and integrity["observed_primary_component_rows"] == expected_components
        and integrity["observed_primary_calibration_rows"] == expected_decisions
        and integrity["duplicate_primary_decision_keys"] == 0
        and integrity["duplicate_primary_component_keys"] == 0
        and integrity["duplicate_primary_calibration_keys"] == 0
        and integrity["nonfinite_primary_outputs"] == 0
        and integrity["source_model_nonconvergence"] == 0
        and integrity["response_model_nonconvergence"] == 0
        and integrity["history_only_violations"] == 0
        and integrity["outcome_access_violations"] == 0
        and integrity["parent_component_keys_match"]
        and integrity["maximum_parent_numeric_difference"] == 0.0
        and integrity["failure_flag_disagreements_vs_parent"] == 0
        and integrity["history_feature_disagreements_vs_parent"] == 0
        and integrity["parent_decision_keys_match"]
        and integrity["branch_failure_disagreements_vs_parent"] == 0
        and integrity["maximum_iut_interval_identity_error"] <= 1e-14
        and integrity["failure_rule_unchanged_flags_false"] == 0
        and not integrity["patient_level_trajectories_persisted"]
    )
    return integrity


def build_gate(
    summary: pd.DataFrame,
    decisions: pd.DataFrame,
    integrity: dict[str, Any],
    config: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    primary_summary = summary.loc[summary["method"].eq(PRIMARY_METHOD)].set_index(
        "scenario"
    )
    primary = decisions.loc[decisions["method"].eq(PRIMARY_METHOD)]
    base = {
        "stage": "V3_Stage_4b_HS_IUT_OMT",
        "mode": mode,
        "primary_method": PRIMARY_METHOD,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    if mode == "smoke":
        return {
            **base,
            "scientific_interpretation_allowed": False,
            "stage4b_independent_adjudication_open": bool(
                integrity["integrity_pass"]
            ),
            "stage4b_formal_development_open": False,
            "whole_pipeline_inference_development_open": False,
            "whole_pipeline_inference_validated": False,
        }

    gates = config["development_gates"]
    fail_rate = primary_summary["fail_rate"].to_dict()
    uncertain_rate = primary_summary["uncertain_rate"].to_dict()
    d3_checks = {
        "stable_specificity": fail_rate["s0_stable"]
        <= float(gates["maximum_stable_fail_rate"]),
        "case_mix_specificity": fail_rate["s1_pure_case_mix"]
        <= float(gates["maximum_case_mix_fail_rate"]),
        "treatment_policy_specificity": fail_rate["s2_treatment_policy"]
        <= float(gates["maximum_treatment_policy_fail_rate"]),
    }
    d4_checks = {
        "rate_moderate_power": fail_rate["s3_rate_moderate"]
        >= float(gates["minimum_moderate_shift_sensitivity"]),
        "rate_strong_power": fail_rate["s4_rate_strong"]
        >= float(gates["minimum_strong_shift_sensitivity"]),
        "value_moderate_power": fail_rate["s5_value_moderate"]
        >= float(gates["minimum_moderate_shift_sensitivity"]),
        "value_strong_power": fail_rate["s6_value_strong"]
        >= float(gates["minimum_strong_shift_sensitivity"]),
    }
    identifiable_shift = primary.loc[
        primary["expected_measurement_shift"].astype(bool)
        & primary["history_sufficiency_design_qualified"].astype(bool)
    ]
    identifiable_null = primary.loc[
        primary["scenario"].isin(
            ["s0_stable", "s1_pure_case_mix", "s2_treatment_policy"]
        )
    ]
    unsafe_continuation = float(identifiable_shift["gate_state"].eq("PASS").mean())
    false_stop = float(identifiable_null["gate_state"].eq("FAIL").mean())
    null_pass = float(identifiable_null["gate_state"].eq("PASS").mean())
    d8_checks = {
        "unsafe_continuation": unsafe_continuation
        <= float(gates["maximum_unsafe_continuation_rate"]),
        "false_stop": false_stop <= float(gates["maximum_false_stop_rate"]),
        "nontrivial_null_pass_rate": null_pass
        >= float(gates["minimum_identifiable_null_pass_rate"]),
        "partial_overlap_abstention": uncertain_rate["s9_partial_history_overlap"]
        >= float(gates["minimum_partial_overlap_uncertain_rate"]),
        "latent_identifiability_abstention": uncertain_rate[
            "s10_latent_residual_case_mix"
        ]
        >= float(gates["minimum_latent_sensitivity_uncertain_rate"]),
    }
    checks = {
        "integrity": bool(integrity["integrity_pass"]),
        **d3_checks,
        **d4_checks,
        **d8_checks,
    }
    stage_pass = all(checks.values())
    return {
        **base,
        "scientific_interpretation_allowed": True,
        "d3_pass": all(d3_checks.values()),
        "d4_pass": all(d4_checks.values()),
        "d8_source_component_pass": all(d8_checks.values()),
        "stage4b_independent_adjudication_pass": bool(stage_pass)
        if mode == "adjudication"
        else False,
        "stage4b_formal_development_open": bool(stage_pass)
        if mode == "adjudication"
        else False,
        "stage4b_formal_development_pass": bool(stage_pass)
        if mode == "formal"
        else False,
        "whole_pipeline_inference_development_open": bool(stage_pass)
        if mode == "formal"
        else False,
        "whole_pipeline_inference_validated": False,
        "checks": checks,
        "metrics": {
            "unsafe_continuation_rate": unsafe_continuation,
            "false_stop_rate": false_stop,
            "identifiable_null_pass_rate": null_pass,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage4b_iut_adjudication_v1.json"
    )
    parser.add_argument(
        "--mode", choices=["smoke", "adjudication", "formal"], default="smoke"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    config_path = project_path(args.config)
    config = load_unique_json(config_path)
    if args.workers != int(config["execution"]["workers"]):
        raise ValueError("worker count differs from the frozen Stage 4b execution plan")
    parent_config_path = project_path(config["parent_stage4_config"])
    parent = load_json(parent_config_path)
    design_audit = validate_frozen_design(config, parent)

    parent_v2_1 = load_json(parent["parent_v2_1_config"])
    v2_2_config = load_json(parent["parent_v2_2_config"])
    v2_3_config = load_json(parent["parent_v2_3_config"])
    observation_parent = load_json(parent_v2_1["parent_observation_config"])
    dgp = load_json(parent_v2_1["known_graph_config"])
    execution_parent = deepcopy(parent)
    execution_parent["seeds"]["multiplier_offset"] = int(
        config["seeds"]["multiplier_offset"]
    )

    mode_fields = {
        "smoke": ("smoke_n_per_source", "smoke_replications", "smoke_multiplier_draws", "smoke"),
        "adjudication": (
            "adjudication_n_per_source",
            "adjudication_replications",
            "adjudication_multiplier_draws",
            "independent_adjudication",
        ),
        "formal": (
            "formal_n_per_source",
            "formal_replications",
            "formal_multiplier_draws",
            "formal_development",
        ),
    }
    n_field, replication_field, draw_field, seed_field = mode_fields[args.mode]
    n = int(config["operating"][n_field])
    replications = int(config["operating"][replication_field])
    multiplier_draws = int(config["operating"][draw_field])
    base_seed = int(config["seeds"][seed_field])
    output_root = project_path(f"{config['output_directory']}/{args.mode}")
    output_root.mkdir(parents=True, exist_ok=True)

    tasks = []
    for scenario_index, scenario in enumerate(parent["scenarios"]):
        for replication in range(replications):
            parent_task = (
                scenario_index,
                scenario,
                replication,
                n,
                base_seed,
                multiplier_draws,
                execution_parent,
                parent_v2_1,
                v2_2_config,
                v2_3_config,
                observation_parent,
                dgp,
            )
            tasks.append((parent_task, config, parent))

    if args.workers == 1:
        result_iterator = map(run_replication_task, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        result_iterator = executor.map(run_replication_task, tasks, chunksize=1)

    stage_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    completed = {scenario["name"]: 0 for scenario in parent["scenarios"]}
    try:
        for result in result_iterator:
            stage_rows.extend(result["stage_scores"])
            baseline_rows.extend(result["baseline_scores"])
            decision_rows.extend(result["decisions"])
            calibration_rows.extend(result["bootstrap"])
            scenario_name = result["decisions"][0]["scenario"]
            completed[scenario_name] += 1
            if completed[scenario_name] == replications:
                print(
                    f"scenario={scenario_name} completed {replications}/{replications}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    stage_scores = pd.DataFrame(stage_rows).sort_values(
        ["scenario", "replication", "method", "state_time", "channel"]
    )
    baseline_scores = pd.DataFrame(baseline_rows).sort_values(
        ["scenario", "replication", "method", "state_time"]
    )
    decisions = pd.DataFrame(decision_rows).sort_values(
        ["scenario", "replication", "method"]
    )
    calibration = pd.DataFrame(calibration_rows).sort_values(
        ["scenario", "replication", "method"]
    )
    summary = summarize_decisions(decisions)
    parent_integrity = build_parent_integrity(
        stage_scores,
        decisions,
        calibration,
        parent["scenarios"],
        replications,
        True,
    )
    integrity = build_integrity(
        stage_scores,
        decisions,
        calibration,
        parent_integrity,
        parent["scenarios"],
        replications,
        design_audit,
        float(config["equivalence"]["component_coverage"]),
    )
    gate = build_gate(summary, decisions, integrity, config, args.mode)

    outputs = {
        "v3_stage4b_component_scores.csv": stage_scores,
        "v3_stage4b_baseline_stage_scores.csv": baseline_scores,
        "v3_stage4b_method_decisions.csv": decisions,
        "v3_stage4b_decision_summary.csv": summary,
        "v3_stage4b_multiplier_calibration.csv": calibration,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage4b_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_root / "v3_stage4b_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )

    source_paths = [
        config_path,
        project_path(config["contract"]),
        project_path(config["root_cause_analysis"]),
        project_path("scripts/run_v3_stage4b_iut_adjudication.py"),
        project_path("src/qualification/v3_iut_equivalence_gate.py"),
        *(project_path(path) for path in config["required_parent_sha256"]),
    ]
    source_paths = list(dict.fromkeys(source_paths))
    output_paths = [
        *(output_root / filename for filename in outputs),
        output_root / "v3_stage4b_integrity.json",
        output_root / "v3_stage4b_gate.json",
    ]
    completed_at = datetime.now(timezone.utc)
    manifest = {
        "stage": "V3_Stage_4b_HS_IUT_OMT",
        "mode": args.mode,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "workers": args.workers,
        "thread_environment": {
            variable: os.environ.get(variable)
            for variable in config["execution"]["thread_environment"]
        },
        "n_per_source": n,
        "replications_per_scenario": replications,
        "scenarios": len(parent["scenarios"]),
        "multiplier_draws": multiplier_draws,
        "base_seed": base_seed,
        "multiplier_seed_offset": int(config["seeds"]["multiplier_offset"]),
        "python": sys.version.split()[0],
        "packages": {
            package: importlib.metadata.version(package)
            for package in ["numpy", "pandas", "scipy", "scikit-learn"]
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in source_paths
        },
        "output_sha256": {path.name: sha256_file(path) for path in output_paths},
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
