#!/usr/bin/env python3
"""Run frozen V3 Stage-5B expanded-source whole-pipeline D7 development."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fixed_target_propensity_benchmark import fold_assignments  # noqa: E402
from scripts.run_v3_stage2_bias_variance import _v3_role_map  # noqa: E402
from scripts.run_v3_stage5a_honest_refit_inference import (  # noqa: E402
    _pool_for_selection,
    _precision_role,
    _role_core_complete,
    _scenario,
    _source_gate,
    build_integrity,
    load_unique_json,
    project_path,
    sha256,
)
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    apply_precision_role,
    balanced_group_assignments,
    select_factorized_structure,
    two_sample_delete_group_refit,
)
from src.roles.v2_competitor_selectors import role_and_safety_metrics  # noqa: E402
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    environment_profile,
    simulate_v3_stage5b_factorial_source_dgp,
)


UINT32_MAX = 2**32 - 1
PRIMARY_SOURCE_METHOD = "hs_iut_omt"
EXPECTED_SOURCE_SCENARIOS = [
    "s0_stable",
    "s1_pure_case_mix",
    "s3_rate_moderate",
    "s9_partial_history_overlap",
]
KEYS = ["cell_id", "source_scenario", "replication"]


def validate_design(
    config: dict[str, Any],
    mode: str,
    stage5a: dict[str, Any],
    stage2: dict[str, Any],
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
    truth_gate: dict[str, Any],
) -> dict[str, bool]:
    block = config["blocks"][mode]
    stage5a_gate = load_unique_json(config["stage5a_gate"])
    checks = {
        "stage5a_architecture_pass": bool(
            stage5a_gate["architecture_reachability_pass"]
        ),
        "stage5b_truth_adequacy": bool(truth_gate["truth_adequacy_pass"]),
        "source_scenarios_frozen": config["source_scenarios"]
        == EXPECTED_SOURCE_SCENARIOS,
        "source_method_frozen": str(stage4b["primary_method"])
        == PRIMARY_SOURCE_METHOD,
        "effect_cells_frozen": len(stage2["cells"]) == 4,
        "target_frozen": config["inference"] == stage5a["inference"],
        "factorized_model_frozen": config["factorized"] == stage5a["factorized"],
        "nuisance_selection_frozen": config["nuisance_selection"]
        == stage5a["nuisance_selection"],
        "role_interface_frozen": config["role_interface"]
        == stage5a["role_interface"],
        "crossfit_frozen": int(config["crossfit_folds"])
        == int(stage5a["crossfit_folds"])
        == 3,
        "development_delete_groups_frozen": int(
            config["blocks"]["development"]["delete_groups"]
        )
        == int(stage5a["blocks"]["architecture"]["delete_groups"])
        == 12,
        "development_replications_expanded": int(
            config["blocks"]["development"]["replications"]
        )
        > int(stage5a["blocks"]["architecture"]["replications"]),
        "outcome_blind_source_gate": stage4["outcome_columns_used_by_source_gate"]
        == [],
        "workers": int(config["execution"]["workers"]) == 4,
        "clinical_closed": not bool(config["clinical_effect_open"]),
        "external_closed": not bool(config["external_validation_open"]),
        "policy_closed": not bool(config["policy_open"]),
        "integrated_confirmation_closed": not bool(
            config["integrated_confirmation_open"]
        ),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    maximum_seed = (
        int(block["random_seed"])
        + 3 * int(config["seed_stride"]["cell"])
        + 3 * int(config["seed_stride"]["source_scenario"])
        + (int(block["replications"]) - 1)
        * int(config["seed_stride"]["replication"])
        + max(map(int, config["seed_offsets"].values()))
        + 400000
    )
    checks["derived_seed_uint32"] = maximum_seed <= UINT32_MAX
    checks["selection_estimation_size_positive"] = (
        int(block["selection_n_per_source"]) > 0
        and int(block["estimation_n_per_source"]) > 0
    )
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise AssertionError(f"Stage-5B design validation failed: {failed}")
    return checks


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        block,
        stage2,
        stage1,
        role_config,
        oracle_role_records,
        base_dgp,
        stage4,
        stage4b,
        parent_source,
        observation_parent,
        cell,
        cell_index,
        scenario,
        scenario_index,
        replication,
        truth_record,
    ) = payload
    stride = config["seed_stride"]
    offsets = config["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(cell_index) * int(stride["cell"])
        + int(scenario_index) * int(stride["source_scenario"])
        + int(replication) * int(stride["replication"])
    )
    selection_n = int(block["selection_n_per_source"])
    estimation_n = int(block["estimation_n_per_source"])

    def simulate(n: int, offset: str, environment: str) -> pd.DataFrame:
        return simulate_v3_stage5b_factorial_source_dgp(
            n,
            base_seed + int(offsets[offset]),
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
            scenario,
            environment,
            parent_source["treatment_policy_shift"],
        )

    selection_source = simulate(selection_n, "selection_source", "discovery")
    selection_target = simulate(selection_n, "selection_target", "test")
    source_decision, source_components = _source_gate(
        selection_source,
        selection_target,
        scenario,
        parent_source,
        observation_parent,
        stage4,
        stage4b,
        base_seed + int(offsets["selection_observation_source"]),
        base_seed + int(offsets["selection_observation_target"]),
        base_seed + int(offsets["source_multiplier"]),
        int(block["multiplier_draws"]),
    )
    source_pass = str(source_decision["gate_state"]) == "PASS"
    role_data = (
        _pool_for_selection(selection_source, selection_target)
        if source_pass
        else selection_target.copy()
    )
    role_data["id"] = np.arange(len(role_data), dtype=int)
    _, safe_map, role_records, nonlinear_diagnostics, role_integrity = _v3_role_map(
        role_data,
        stage2,
        stage1,
        role_config,
        base_seed + int(offsets["role"]),
    )
    oracle_roles = pd.DataFrame(oracle_role_records)
    role_metrics, _ = role_and_safety_metrics(role_records, oracle_roles)
    core_complete, missing_core = _role_core_complete(safe_map, config)
    include_precision_s, precision_role = _precision_role(
        role_records, str(config["role_interface"]["precision_feature"])
    )
    borrowing = bool(source_pass and core_complete)
    nuisance_data = role_data if core_complete else selection_target.copy()
    nuisance_data["id"] = np.arange(len(nuisance_data), dtype=int)
    nuisance_data = apply_precision_role(nuisance_data, include_precision_s)
    nuisance_assignments = fold_assignments(
        len(nuisance_data),
        int(config["crossfit_folds"]),
        base_seed + int(offsets["nuisance_fold"]),
    )
    selected_raw, nuisance_rows, nuisance_summary = select_factorized_structure(
        nuisance_data,
        nuisance_assignments,
        config["factorized"],
        float(config["nuisance_selection"]["one_se_multiplier"]),
        base_seed + int(offsets["nuisance_fit"]),
    )
    selected = (
        "factorized_time_specific"
        if (
            not core_complete
            and bool(
                config["nuisance_selection"][
                    "force_time_specific_if_role_core_incomplete"
                ]
            )
        )
        else selected_raw
    )

    estimation_source = apply_precision_role(
        simulate(estimation_n, "estimation_source", "discovery"),
        include_precision_s,
    )
    estimation_target = apply_precision_role(
        simulate(estimation_n, "estimation_target", "test"),
        include_precision_s,
    )
    auxiliary = estimation_source if borrowing else None
    estimation_assignments = fold_assignments(
        len(estimation_target),
        int(config["crossfit_folds"]),
        base_seed + int(offsets["estimation_fold"]),
    )
    groups = int(block["delete_groups"])
    target_groups = balanced_group_assignments(
        len(estimation_target),
        groups,
        base_seed + int(offsets["target_delete_group"]),
    )
    source_groups = (
        balanced_group_assignments(
            len(estimation_source),
            groups,
            base_seed + int(offsets["source_delete_group"]),
        )
        if borrowing
        else None
    )
    inference, refit_rows, fit_rows = two_sample_delete_group_refit(
        estimation_target,
        estimation_assignments,
        auxiliary,
        target_groups,
        source_groups,
        stage2["fixed_policy"],
        config["inference"]["deltas"],
        config["factorized"],
        selected == "factorized_shared_action",
        base_seed + int(offsets["estimation_fit"]),
        float(config["inference"]["normal_critical_value"]),
    )

    source_profile = environment_profile(scenario, "discovery")
    target_profile = environment_profile(scenario, "test")
    common = {
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "source_scenario": str(scenario["name"]),
        "source_scenario_class": str(scenario["scenario_class"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "selection_source_seed": int(base_seed + int(offsets["selection_source"])),
        "selection_target_seed": int(base_seed + int(offsets["selection_target"])),
        "estimation_source_seed": int(base_seed + int(offsets["estimation_source"])),
        "estimation_target_seed": int(base_seed + int(offsets["estimation_target"])),
    }
    estimate = float(inference["estimate"])
    truth = float(truth_record["truth"])
    estimate_row = {
        **common,
        "target": str(config["inference"]["target"]),
        "truth_profile": str(truth_record["truth_profile"]),
        "truth": truth,
        "truth_mc_se": float(truth_record["mc_se"]),
        **inference,
        "error": estimate - truth,
        "naive_coverage_95": bool(
            float(inference["naive_ci_lower"]) <= truth
            <= float(inference["naive_ci_upper"])
        ),
        "refit_coverage_95": bool(
            float(inference["refit_ci_lower"]) <= truth
            <= float(inference["refit_ci_upper"])
        ),
    }
    selection_row = {
        **common,
        "source_expected_state": str(scenario["expected_state"]),
        "source_gate_state": str(source_decision["gate_state"]),
        "source_gate_reason": str(source_decision["gate_reason"]),
        "source_action": str(source_decision["source_action"]),
        "source_pass": source_pass,
        "role_selection_domain": "source_plus_target" if source_pass else "target_only",
        "nuisance_selection_domain": (
            "source_plus_target" if source_pass and core_complete else "target_only"
        ),
        "final_source_borrowing": borrowing,
        "role_core_complete": core_complete,
        "missing_role_core": missing_core,
        "include_precision_s": include_precision_s,
        "precision_s_role": precision_role,
        "raw_selected_nuisance": selected_raw,
        "selected_nuisance": selected,
        "role_forced_fallback": selected != selected_raw,
        "role_history_only_violations": int(role_metrics["history_only_violations"]),
        "role_confounder_recall": float(role_metrics["confounder_recall"]),
        "role_harmful_exclusion_rate": float(role_metrics["harmful_exclusion_rate"]),
        "role_macro_f1": float(role_metrics["macro_f1"]),
        "role_integrity_pass": bool(role_integrity["integrity_pass"]),
        "complete_pipeline_rerun": True,
        "source_c_mean_parameter": float(source_profile["c_mean"]),
        "target_c_mean_parameter": float(target_profile["c_mean"]),
        "source_u_mean_parameter": float(source_profile["u_mean"]),
        "target_u_mean_parameter": float(target_profile["u_mean"]),
        "source_treatment_policy_fraction": float(
            source_profile["treatment_policy_fraction"]
        ),
        "target_treatment_policy_fraction": float(
            target_profile["treatment_policy_fraction"]
        ),
        "latent_state_loading": float(target_profile["latent_state_loading"]),
        "truth_profile": str(truth_record["truth_profile"]),
        "selection_source_observed_c_mean": float(selection_source["C"].mean()),
        "selection_target_observed_c_mean": float(selection_target["C"].mean()),
        "estimation_source_observed_c_mean": float(estimation_source["C"].mean()),
        "estimation_target_observed_c_mean": float(estimation_target["C"].mean()),
        **nuisance_summary,
    }
    source_rows = [{**common, **source_decision}]
    source_component_rows = [
        {**common, **row} for row in source_components.to_dict("records")
    ]
    role_rows = [{**common, **row} for row in role_records.to_dict("records")]
    nonlinear_rows = [
        {**common, **row} for row in nonlinear_diagnostics.to_dict("records")
    ]
    nuisance_output = [
        {**common, **row} for row in nuisance_rows.to_dict("records")
    ]
    refit_output = [{**common, **row} for row in refit_rows.to_dict("records")]
    fit_output = [{**common, **row} for row in fit_rows.to_dict("records")]
    expected_refits = groups * (2 if borrowing else 1)
    integrity_row = {
        **common,
        "source_component_rows": int(len(source_components)),
        "role_assignment_rows": int(len(role_records)),
        "nuisance_fit_rows": int(len(nuisance_rows)),
        "observed_refit_rows": int(len(refit_rows)),
        "expected_refit_rows": int(expected_refits),
        "effect_full_fit_rows": int(len(fit_rows)),
        "source_models_converged": bool(
            source_components["source_models_converged"].astype(bool).all()
        ),
        "source_response_models_converged": bool(
            source_components["response_models_converged"].astype(bool).all()
        ),
        "role_integrity_pass": bool(role_integrity["integrity_pass"]),
        "effect_models_converged": bool(
            inference["full_fit_nonconverged_outcome_fits"] == 0
            and refit_rows["nonconverged_outcome_fits"].sum() == 0
            and nuisance_rows["outcome_converged"].astype(bool).all()
        ),
        "estimation_outcome_access_violations": int(
            inference["full_fit_evaluation_outcome_columns_read"]
            + refit_rows["evaluation_outcome_columns_read"].sum()
        ),
        "finite_inference": bool(
            np.isfinite(
                [
                    inference["estimate"],
                    inference["naive_se"],
                    inference["refit_se"],
                    inference["target_delete_group_variance"],
                    inference["source_delete_group_variance"],
                ]
            ).all()
        ),
    }
    return {
        "estimates": [estimate_row],
        "selection": [selection_row],
        "source_decisions": source_rows,
        "source_components": source_component_rows,
        "role_assignments": role_rows,
        "nonlinear_diagnostics": nonlinear_rows,
        "nuisance_diagnostics": nuisance_output,
        "refits": refit_output,
        "fit_diagnostics": fit_output,
        "integrity": [integrity_row],
    }


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def exact_binomial_interval(successes: int, total: int) -> tuple[float, float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(0.975, successes + 1, total - successes))
    return lower, upper


def summarize_estimates(estimates: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    iterator = estimates.groupby(groups, sort=True) if groups else [((), estimates)]
    rows: list[dict[str, Any]] = []
    for keys, frame in iterator:
        if groups and not isinstance(keys, tuple):
            keys = (keys,)
        prefix = dict(zip(groups, keys)) if groups else {}
        error = frame["error"].to_numpy(dtype=float)
        empirical_sd = float(np.std(error, ddof=1)) if len(frame) > 1 else np.nan
        mean_refit_se = float(frame["refit_se"].mean())
        mean_naive_se = float(frame["naive_se"].mean())
        refit_hits = int(frame["refit_coverage_95"].astype(bool).sum())
        naive_hits = int(frame["naive_coverage_95"].astype(bool).sum())
        refit_exact = exact_binomial_interval(refit_hits, len(frame))
        naive_exact = exact_binomial_interval(naive_hits, len(frame))
        rows.append(
            {
                **prefix,
                "truth": float(frame["truth"].iloc[0])
                if frame["truth"].nunique() == 1
                else np.nan,
                "mean_truth": float(frame["truth"].mean()),
                "mean_estimate": float(frame["estimate"].mean()),
                "bias": float(np.mean(error)),
                "empirical_error_sd": empirical_sd,
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
                "mean_naive_se": mean_naive_se,
                "mean_refit_se": mean_refit_se,
                "empirical_sd_to_mean_refit_se": empirical_sd / mean_refit_se,
                "refit_to_naive_se_ratio": mean_refit_se / mean_naive_se,
                "naive_coverage_count": naive_hits,
                "naive_coverage_95": naive_hits / len(frame),
                "naive_coverage_exact_lower": naive_exact[0],
                "naive_coverage_exact_upper": naive_exact[1],
                "refit_coverage_count": refit_hits,
                "refit_coverage_95": refit_hits / len(frame),
                "refit_coverage_exact_lower": refit_exact[0],
                "refit_coverage_exact_upper": refit_exact[1],
                "coverage_gain": (refit_hits - naive_hits) / len(frame),
                "mean_naive_interval_width": float(
                    (frame["naive_ci_upper"] - frame["naive_ci_lower"]).mean()
                ),
                "mean_refit_interval_width": float(
                    (frame["refit_ci_upper"] - frame["refit_ci_lower"]).mean()
                ),
                "mean_target_variance_fraction": float(
                    np.mean(
                        frame["target_delete_group_variance"]
                        / np.maximum(frame["refit_variance"], 1e-20)
                    )
                ),
                "replications": int(len(frame)),
            }
        )
    return pd.DataFrame(rows)


def summarize_selection(selection: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario, frame in selection.groupby("source_scenario", sort=True):
        rows.append(
            {
                "source_scenario": scenario,
                "expected_state": str(frame["source_expected_state"].iloc[0]),
                "pass_rate": float(frame["source_gate_state"].eq("PASS").mean()),
                "uncertain_rate": float(
                    frame["source_gate_state"].eq("UNCERTAIN").mean()
                ),
                "fail_rate": float(frame["source_gate_state"].eq("FAIL").mean()),
                "borrowing_rate": float(frame["final_source_borrowing"].mean()),
                "role_core_complete_rate": float(frame["role_core_complete"].mean()),
                "shared_nuisance_rate": float(frame["shared_selected"].mean()),
                "precision_s_inclusion_rate": float(frame["include_precision_s"].mean()),
                "mean_role_macro_f1": float(frame["role_macro_f1"].mean()),
                "mean_observed_source_c": float(
                    frame["selection_source_observed_c_mean"].mean()
                ),
                "mean_observed_target_c": float(
                    frame["selection_target_observed_c_mean"].mean()
                ),
                "target_c_mean_parameter": float(frame["target_c_mean_parameter"].iloc[0]),
                "replications": int(len(frame)),
            }
        )
    return pd.DataFrame(rows)


def augment_integrity(
    integrity: dict[str, Any],
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    scenarios: list[dict[str, Any]],
    truth: pd.DataFrame,
) -> dict[str, Any]:
    scenario_map = {str(row["name"]): row for row in scenarios}
    profile_violations = 0
    for row in selection.itertuples(index=False):
        scenario = scenario_map[str(row.source_scenario)]
        source_profile = environment_profile(scenario, "discovery")
        target_profile = environment_profile(scenario, "test")
        profile_violations += int(
            not np.isclose(row.source_c_mean_parameter, source_profile["c_mean"])
            or not np.isclose(row.target_c_mean_parameter, target_profile["c_mean"])
            or not np.isclose(row.source_u_mean_parameter, source_profile["u_mean"])
            or not np.isclose(row.target_u_mean_parameter, target_profile["u_mean"])
            or not np.isclose(
                row.source_treatment_policy_fraction,
                source_profile["treatment_policy_fraction"],
            )
            or not np.isclose(
                row.target_treatment_policy_fraction,
                target_profile["treatment_policy_fraction"],
            )
            or not np.isclose(
                row.latent_state_loading, target_profile["latent_state_loading"]
            )
        )
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    truth_violations = 0
    for row in estimates.itertuples(index=False):
        expected = truth_index.loc[(row.cell_id, row.source_scenario)]
        truth_violations += int(
            not np.isclose(row.truth, expected["truth"], rtol=0.0, atol=0.0)
            or str(row.truth_profile) != str(expected["truth_profile"])
        )
    integrity["environment_profile_violations"] = int(profile_violations)
    integrity["target_truth_assignment_violations"] = int(truth_violations)
    integrity["truth_mc_se_nonfinite"] = int((~np.isfinite(estimates["truth_mc_se"])).sum())
    integrity["source_scenario_set_exact"] = set(selection["source_scenario"]) == set(
        EXPECTED_SOURCE_SCENARIOS
    )
    integrity["integrity_pass"] = bool(
        integrity["integrity_pass"]
        and profile_violations == 0
        and truth_violations == 0
        and integrity["truth_mc_se_nonfinite"] == 0
        and integrity["source_scenario_set_exact"]
    )
    return integrity


def build_gate(
    mode: str,
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    overall: pd.DataFrame,
    by_effect: pd.DataFrame,
    by_source: pd.DataFrame,
    by_cell_source: pd.DataFrame,
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    selection_summary = summarize_selection(selection).set_index("source_scenario")
    metrics = {
        "overall_refit_coverage": float(overall.iloc[0]["refit_coverage_95"]),
        "overall_naive_coverage": float(overall.iloc[0]["naive_coverage_95"]),
        "minimum_effect_coverage": float(by_effect["refit_coverage_95"].min()),
        "maximum_effect_coverage": float(by_effect["refit_coverage_95"].max()),
        "minimum_source_coverage": float(by_source["refit_coverage_95"].min()),
        "maximum_source_coverage": float(by_source["refit_coverage_95"].max()),
        "minimum_cell_source_coverage": float(
            by_cell_source["refit_coverage_95"].min()
        ),
        "minimum_effect_sd_se_ratio": float(
            by_effect["empirical_sd_to_mean_refit_se"].min()
        ),
        "maximum_effect_sd_se_ratio": float(
            by_effect["empirical_sd_to_mean_refit_se"].max()
        ),
        "minimum_source_sd_se_ratio": float(
            by_source["empirical_sd_to_mean_refit_se"].min()
        ),
        "maximum_source_sd_se_ratio": float(
            by_source["empirical_sd_to_mean_refit_se"].max()
        ),
        "mean_refit_to_naive_se_ratio": float(
            estimates["refit_se"].mean() / estimates["naive_se"].mean()
        ),
        "role_core_complete_rate": float(selection["role_core_complete"].mean()),
        "stable_pass_rate": float(selection_summary.loc["s0_stable", "pass_rate"]),
        "stable_fail_rate": float(selection_summary.loc["s0_stable", "fail_rate"]),
        "case_mix_pass_rate": float(
            selection_summary.loc["s1_pure_case_mix", "pass_rate"]
        ),
        "case_mix_fail_rate": float(
            selection_summary.loc["s1_pure_case_mix", "fail_rate"]
        ),
        "rate_moderate_fail_rate": float(
            selection_summary.loc["s3_rate_moderate", "fail_rate"]
        ),
        "rate_moderate_unsafe_pass_rate": float(
            selection_summary.loc["s3_rate_moderate", "pass_rate"]
        ),
        "partial_overlap_uncertain_rate": float(
            selection_summary.loc["s9_partial_history_overlap", "uncertain_rate"]
        ),
        "partial_overlap_unsafe_pass_rate": float(
            selection_summary.loc["s9_partial_history_overlap", "pass_rate"]
        ),
    }
    base = {
        "stage": "V3_Stage_5B_Expanded_Source_D7_Development",
        "mode": mode,
        "metrics": metrics,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "v3_d7_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    if mode == "smoke":
        return {
            **base,
            "scientific_interpretation_allowed": False,
            "smoke_pass": bool(integrity["integrity_pass"]),
            "development_execution_open": bool(integrity["integrity_pass"]),
            "v3_d7_core_development_pass": False,
            "stage5c_inference_stress_open": False,
        }

    gates = config["d7_development_gates"]
    lower = float(gates["coverage_lower"])
    upper = float(gates["coverage_upper"])
    marginal_ratios = pd.concat(
        [
            by_effect["empirical_sd_to_mean_refit_se"],
            by_source["empirical_sd_to_mean_refit_se"],
        ],
        ignore_index=True,
    )
    checks = {
        "integrity": bool(integrity["integrity_pass"]),
        "overall_coverage": lower <= metrics["overall_refit_coverage"] <= upper,
        "effect_marginal_coverage": bool(
            by_effect["refit_coverage_95"].between(lower, upper, inclusive="both").all()
        ),
        "source_marginal_coverage": bool(
            by_source["refit_coverage_95"].between(lower, upper, inclusive="both").all()
        ),
        "cell_source_catastrophic_guardrail": metrics[
            "minimum_cell_source_coverage"
        ]
        >= float(gates["minimum_cell_source_coverage"]),
        "marginal_sd_se_lower": bool(
            (
                marginal_ratios
                >= float(gates["minimum_marginal_empirical_sd_to_mean_se_ratio"])
            ).all()
        ),
        "marginal_sd_se_upper": bool(
            (
                marginal_ratios
                <= float(gates["maximum_marginal_empirical_sd_to_mean_se_ratio"])
            ).all()
        ),
        "se_inflation_mechanism": metrics["mean_refit_to_naive_se_ratio"]
        >= float(gates["minimum_mean_se_ratio_vs_naive"]),
        "role_core": metrics["role_core_complete_rate"]
        >= float(gates["minimum_role_core_complete_rate"]),
        "stable_source": (
            metrics["stable_pass_rate"]
            >= float(gates["minimum_identifiable_pass_rate"])
            and metrics["stable_fail_rate"]
            <= float(gates["maximum_identifiable_fail_rate"])
        ),
        "case_mix_source": (
            metrics["case_mix_pass_rate"]
            >= float(gates["minimum_identifiable_pass_rate"])
            and metrics["case_mix_fail_rate"]
            <= float(gates["maximum_identifiable_fail_rate"])
        ),
        "rate_moderate_source": (
            metrics["rate_moderate_fail_rate"]
            >= float(gates["minimum_rate_moderate_fail_rate"])
            and metrics["rate_moderate_unsafe_pass_rate"]
            <= float(gates["maximum_unsafe_pass_rate"])
        ),
        "partial_overlap_source": (
            metrics["partial_overlap_uncertain_rate"]
            >= float(gates["minimum_partial_overlap_uncertain_rate"])
            and metrics["partial_overlap_unsafe_pass_rate"]
            <= float(gates["maximum_unsafe_pass_rate"])
        ),
    }
    passed = bool(all(checks.values()))
    return {
        **base,
        "scientific_interpretation_allowed": True,
        "checks": checks,
        "v3_d7_core_development_pass": passed,
        "stage5c_inference_stress_open": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage5b_d7_development_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "development"], default="smoke")
    args = parser.parse_args()
    started = time.time()
    config = load_unique_json(args.config)
    stage5a = load_unique_json(config["stage5a_config"])
    stage2 = load_unique_json(config["stage2_config"])
    stage1 = load_unique_json(config["stage1_config"])
    role_config = load_unique_json(config["role_threshold_config"])
    base_dgp = load_unique_json(config["base_dgp_config"])
    stage4 = load_unique_json(config["stage4_config"])
    stage4b = load_unique_json(config["stage4b_config"])
    parent_source = load_unique_json(stage4["parent_v2_1_config"])
    observation_parent = load_unique_json(parent_source["parent_observation_config"])
    truth_gate_path = project_path(config["output_directory"]) / "truth/v3_stage5b_truth_gate.json"
    truth_gate = load_unique_json(truth_gate_path)
    block = config["blocks"][args.mode]
    design_checks = validate_design(
        config, args.mode, stage5a, stage2, stage4, stage4b, truth_gate
    )
    oracle_roles = pd.read_csv(project_path(config["oracle_roles_path"]))
    truth_all = pd.read_csv(project_path(config["truth_path"]))
    truth = truth_all.loc[truth_all["target"].eq(config["inference"]["target"])].copy()
    if len(truth) != 16 or truth.duplicated(["cell_id", "source_scenario"]).any():
        raise AssertionError("Stage-5B truth must contain exactly 16 unique contrasts")
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    scenarios = [_scenario(stage4, name) for name in config["source_scenarios"]]
    tasks = [
        (
            config,
            block,
            stage2,
            stage1,
            role_config,
            oracle_roles.to_dict("records"),
            base_dgp,
            stage4,
            stage4b,
            parent_source,
            observation_parent,
            cell,
            cell_index,
            scenario,
            scenario_index,
            replication,
            truth_index.loc[(str(cell["cell_id"]), str(scenario["name"]))].to_dict(),
        )
        for cell_index, cell in enumerate(stage2["cells"])
        for scenario_index, scenario in enumerate(scenarios)
        for replication in range(int(block["replications"]))
    ]
    print(
        f"stage5b mode={args.mode} tasks={len(tasks)} "
        f"n={block['estimation_n_per_source']} groups={block['delete_groups']} "
        f"workers={config['execution']['workers']}",
        flush=True,
    )
    collected: dict[str, list[dict[str, Any]]] = {}
    completed = 0
    with ProcessPoolExecutor(max_workers=int(config["execution"]["workers"])) as executor:
        futures = [executor.submit(run_replication, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            for name, rows in result.items():
                collected.setdefault(name, []).extend(rows)
            completed += 1
            if completed % max(1, len(tasks) // 16) == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_map = {
        "estimates": KEYS,
        "selection": KEYS,
        "source_decisions": KEYS,
        "source_components": KEYS + ["component"],
        "role_assignments": KEYS + ["decision_time", "variable"],
        "nonlinear_diagnostics": KEYS + ["decision_time", "fold", "variable", "channel"],
        "nuisance_diagnostics": KEYS + ["method", "fold"],
        "refits": KEYS + ["deleted_source", "deleted_group"],
        "fit_diagnostics": KEYS + ["fold"],
        "integrity": KEYS,
    }
    for name, columns in sort_map.items():
        frames[name] = frames[name].sort_values(columns).reset_index(drop=True)

    overall = summarize_estimates(frames["estimates"], [])
    by_effect = summarize_estimates(frames["estimates"], ["cell_id"])
    by_source = summarize_estimates(frames["estimates"], ["source_scenario"])
    by_cell_source = summarize_estimates(
        frames["estimates"], ["cell_id", "source_scenario"]
    )
    selection_summary = summarize_selection(frames["selection"])
    integrity = build_integrity(
        frames,
        len(tasks),
        int(block["delete_groups"]),
        design_checks,
    )
    integrity = augment_integrity(
        integrity, frames["estimates"], frames["selection"], scenarios, truth
    )
    gate = build_gate(
        args.mode,
        frames["estimates"],
        frames["selection"],
        overall,
        by_effect,
        by_source,
        by_cell_source,
        integrity,
        config,
    )

    output_dir = project_path(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    output_frames = {
        "v3_stage5b_estimates.csv": frames["estimates"],
        "v3_stage5b_selection.csv": frames["selection"],
        "v3_stage5b_source_decisions.csv": frames["source_decisions"],
        "v3_stage5b_source_components.csv": frames["source_components"],
        "v3_stage5b_role_assignments.csv": frames["role_assignments"],
        "v3_stage5b_nonlinear_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage5b_nuisance_diagnostics.csv": frames["nuisance_diagnostics"],
        "v3_stage5b_refits.csv": frames["refits"],
        "v3_stage5b_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage5b_integrity_by_replication.csv": frames["integrity"],
        "v3_stage5b_performance_overall.csv": overall,
        "v3_stage5b_performance_by_effect_cell.csv": by_effect,
        "v3_stage5b_performance_by_source.csv": by_source,
        "v3_stage5b_performance_by_cell_source.csv": by_cell_source,
        "v3_stage5b_selection_summary.csv": selection_summary,
    }
    for filename, frame in output_frames.items():
        frame.to_csv(output_dir / filename, index=False)
    integrity_path = output_dir / "v3_stage5b_integrity.json"
    gate_path = output_dir / "v3_stage5b_gate.json"
    integrity_path.write_text(json.dumps(integrity, indent=2) + "\n")
    gate_path.write_text(json.dumps(gate, indent=2) + "\n")

    source_paths = [
        project_path(args.config),
        PROJECT_ROOT / config["contract"],
        Path(__file__).resolve(),
        PROJECT_ROOT / "scripts/run_v3_stage5a_honest_refit_inference.py",
        PROJECT_ROOT / "scripts/run_v3_stage2_bias_variance.py",
        PROJECT_ROOT / "scripts/run_fixed_target_propensity_benchmark.py",
        PROJECT_ROOT / "src/estimation/v3_honest_refit_inference.py",
        PROJECT_ROOT / "src/estimation/v3_factorized_gformula.py",
        PROJECT_ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
        PROJECT_ROOT / "src/simulation/v3_whole_pipeline_dgp.py",
        PROJECT_ROOT / "src/simulation/v2_factorial_role_dgp.py",
        PROJECT_ROOT / "src/qualification/v3_history_standardized_gate.py",
        PROJECT_ROOT / "src/qualification/v3_iut_equivalence_gate.py",
        PROJECT_ROOT / "src/roles/v3_maxcal_role_learner.py",
        PROJECT_ROOT / "src/roles/v3_protected_role_learner.py",
        project_path(config["truth_path"]),
        truth_gate_path,
        project_path(config["stage1_config"]),
        project_path(config["stage2_config"]),
        project_path(config["stage4_config"]),
        project_path(config["stage4b_config"]),
        project_path(config["base_dgp_config"]),
        project_path(config["role_threshold_config"]),
        project_path(stage4["parent_v2_1_config"]),
        project_path(parent_source["parent_observation_config"]),
        project_path(config["oracle_roles_path"]),
    ]
    output_paths = [*(output_dir / name for name in output_frames), integrity_path, gate_path]
    manifest = {
        "stage": "V3_Stage_5B_Expanded_Source_D7_Development",
        "mode": args.mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "tasks": len(tasks),
        "workers": int(config["execution"]["workers"]),
        "thread_environment": {
            name: os.environ.get(name)
            for name in config["execution"]["thread_environment"]
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "patient_level_trajectories_persisted": False,
        "gate": gate,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in output_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(gate, indent=2), flush=True)
    print(f"elapsed_seconds={time.time() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()
