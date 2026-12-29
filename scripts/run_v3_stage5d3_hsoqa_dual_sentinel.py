#!/usr/bin/env python3
"""Run the frozen V3 Stage-5D.3 HS-OQA dual-sentinel screen."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v3_history_safe_orthogonal_q_aggregation import (  # noqa: E402
    ANCHOR,
    HISTORY,
    PRIMARY,
    independent_selection_estimation_hsoqa,
)


SHARED_ENDPOINT = util.SHARED_ENDPOINT
LATENT_ENDPOINT = util.LATENT_ENDPOINT
ENDPOINTS = [SHARED_ENDPOINT, LATENT_ENDPOINT]
METHODS = [ANCHOR, HISTORY, PRIMARY]
TARGET = util.TARGET
ORACLE_COLUMNS = ["U_hidden", "g0", "g1", "g2", "outcome_probability"]


def seed_envelope(
    config: dict[str, Any], block: dict[str, Any]
) -> tuple[int, int]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    stride = config["seed_stride"]
    lower = int(block["random_seed"])
    upper = (
        lower
        + (len(ENDPOINTS) - 1) * int(stride["endpoint"])
        + (cells - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, config["seed_offsets"].values()))
        + 100000
    )
    return lower, upper


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    d7_gate: dict[str, Any],
    d7_audit: dict[str, Any],
    c2c: dict[str, Any],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    stage4: dict[str, Any],
    stage5c1b: dict[str, Any],
    truth_shared: pd.DataFrame,
    truth_latent: pd.DataFrame,
) -> dict[str, bool]:
    blocks = config["blocks"]
    envelopes = {name: seed_envelope(config, block) for name, block in blocks.items()}
    scenario = next(
        row for row in stage4["scenarios"] if row["name"] == LATENT_ENDPOINT
    )
    shared_truth = truth_shared.loc[
        truth_shared["structure"].eq(SHARED_ENDPOINT)
        & truth_shared["target"].eq(TARGET)
    ]
    latent_truth = truth_latent.loc[
        truth_latent["source_scenario"].eq(LATENT_ENDPOINT)
        & truth_latent["target"].eq(TARGET)
    ]
    inherited_risk = {
        key: value
        for key, value in config["target_risk"].items()
        if key != "minimum_departure_alpha"
    }
    expected_risk = {
        key: value
        for key, value in c2c["target_risk"].items()
        if key != "departure_alpha_upper"
    }
    checks = {
        "parent_jrsahq_failed": not bool(parent_gate["jrsahq_dual_sentinel_pass"]),
        "parent_jrsahq_integrity": bool(parent_gate["integrity_pass"]),
        "parent_jrsahq_audit": bool(parent_audit["audit_pass"]),
        "parent_jrsahq_gate_agreement": bool(parent_audit["gate_agreement"]),
        "parent_d7_pass": bool(d7_gate["v3_d7_full_pass"]),
        "parent_d7_integrity": bool(d7_gate["integrity_pass"]),
        "parent_d7_audit": bool(d7_audit["audit_pass"]),
        "endpoints_exact": config["endpoints"] == ENDPOINTS,
        "methods_exact": config["methods"] == METHODS,
        "primary_exact": config["primary_method"] == PRIMARY,
        "anchor_exact": config["anchor_method"] == ANCHOR,
        "history_exact": config["history_method"] == HISTORY,
        "factorized_matches_stage3": config["factorized"] == stage3["factorized"],
        "factorized_matches_history_parent": config["factorized"]
        == stage5c1b["factorized"],
        "target_risk_inherits_cc_str": inherited_risk == expected_risk,
        "minimum_departure_fixed": float(
            config["target_risk"]["minimum_departure_alpha"]
        )
        == 0.01,
        "three_fold_crossfit": int(config["crossfit_folds"]) == 3,
        "four_cells": len(stage2["cells"]) == 4,
        "shared_structure_exists": sum(
            row["name"] == SHARED_ENDPOINT for row in stage3["structures"]
        )
        == 1,
        "latent_scenario_uncertain": scenario["expected_state"] == "UNCERTAIN"
        and scenario["scenario_class"] == "latent_sensitivity"
        and not bool(scenario["history_sufficiency_qualified"]),
        "shared_truth_exact": len(shared_truth) == 4
        and not shared_truth.duplicated("base_cell_id").any(),
        "latent_truth_exact": len(latent_truth) == 4
        and not latent_truth.duplicated("cell_id").any(),
        "smoke_budget": int(blocks["smoke"]["selection_n"]) == 600
        and int(blocks["smoke"]["estimation_n"]) == 600
        and int(blocks["smoke"]["replications"]) == 1
        and bool(blocks["smoke"]["anchor_cell_only"]),
        "pilot_budget": int(blocks["pilot"]["selection_n"]) == 2000
        and int(blocks["pilot"]["estimation_n"]) == 2000
        and int(blocks["pilot"]["replications"]) == 10
        and not bool(blocks["pilot"]["anchor_cell_only"]),
        "seed_blocks_disjoint": util.disjoint(
            envelopes["smoke"], envelopes["pilot"]
        ),
        "seeds_after_stage5d2": min(start for start, _ in envelopes.values())
        > 1849000000,
        "seeds_before_legacy_boundary": max(end for _, end in envelopes.values())
        < 1920000000,
        "seeds_uint32": max(end for _, end in envelopes.values()) <= 2**32 - 1,
        "point_component_only": bool(config["point_component_only"]),
        "inference_and_d10_closed": not bool(config["stage5d_inference_open"])
        and not bool(config["v3_d10_full_pass"]),
        "downstream_closed": not any(
            bool(config[name])
            for name in (
                "integrated_confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "output_inside_project": util.resolved(
            config["output_directory"]
        ).is_relative_to(ROOT),
        "resource_wall_limit": int(
            config["execution"]["maximum_pilot_wall_minutes"]
        )
        == 30,
        "mode_known": mode in blocks,
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.3 design validation failed: {failed}")
    return checks


def _estimate_row(
    common: dict[str, Any], method: str, values: np.ndarray, truth: float
) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    estimate = float(np.mean(values))
    return {
        **common,
        "method": method,
        "primary_candidate": method == PRIMARY,
        "truth": float(truth),
        "estimate": estimate,
        "error": estimate - float(truth),
        "individual_contrast_sd": float(np.std(values, ddof=1)),
        "individual_contrast_se": float(np.std(values, ddof=1) / np.sqrt(len(values))),
    }


def _simulate(
    endpoint: str,
    n: int,
    seed: int,
    base_dgp: dict[str, Any],
    cell: dict[str, Any],
    shared_structure: dict[str, Any],
    latent_scenario: dict[str, Any],
    treatment_policy_shift: dict[str, Any],
) -> pd.DataFrame:
    if endpoint == SHARED_ENDPOINT:
        data = util.simulate_v3_q_robustness_dgp(
            n,
            seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
            shared_structure,
        )
    elif endpoint == LATENT_ENDPOINT:
        data = util.simulate_v3_stage5b_factorial_source_dgp(
            n,
            seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
            latent_scenario,
            "test",
            treatment_policy_shift,
        )
    else:
        raise ValueError(f"unknown Stage-5D.3 endpoint: {endpoint}")
    return data.drop(columns=ORACLE_COLUMNS, errors="ignore")


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        block,
        stage2,
        base_dgp,
        shared_structure,
        latent_scenario,
        treatment_policy_shift,
        endpoint,
        endpoint_index,
        cell,
        cell_index,
        replication,
        truth,
    ) = payload
    stride = config["seed_stride"]
    offsets = config["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(endpoint_index) * int(stride["endpoint"])
        + int(cell_index) * int(stride["cell"])
        + int(replication) * int(stride["replication"])
    )
    seeds = {name: base_seed + int(value) for name, value in offsets.items()}
    selection = _simulate(
        endpoint,
        int(block["selection_n"]),
        seeds["selection_data"],
        base_dgp,
        cell,
        shared_structure,
        latent_scenario,
        treatment_policy_shift,
    )
    estimation = _simulate(
        endpoint,
        int(block["estimation_n"]),
        seeds["estimation_data"],
        base_dgp,
        cell,
        shared_structure,
        latent_scenario,
        treatment_policy_shift,
    )
    selection_assignments = util.fold_assignments(
        len(selection), int(config["crossfit_folds"]), seeds["selection_fold"]
    )
    estimation_assignments = util.fold_assignments(
        len(estimation), int(config["crossfit_folds"]), seeds["estimation_fold"]
    )
    predictions, q_fits, behavior_fits, risk_rows, selector = (
        independent_selection_estimation_hsoqa(
            selection,
            selection_assignments,
            estimation,
            estimation_assignments,
            stage2["fixed_policy"],
            config,
            seeds["selection_q_fit"],
            seeds["estimation_q_fit"],
            seeds["behavior_fit"],
        )
    )
    common = {
        "endpoint": endpoint,
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "selection_n": int(block["selection_n"]),
        "estimation_n": int(block["estimation_n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        **{f"{name}_seed": int(value) for name, value in seeds.items()},
        "target": TARGET,
    }
    estimates = [
        _estimate_row(common, method, predictions[method], truth)
        for method in METHODS
    ]
    q_fit_rows = [
        {**common, **row} for row in q_fits.to_dict(orient="records")
    ]
    behavior_rows = [
        {**common, **row} for row in behavior_fits.to_dict(orient="records")
    ]
    risk_output = [
        {**common, **row} for row in risk_rows.to_dict(orient="records")
    ]
    selector_row = {**common, **selector}
    expected = predictions[ANCHOR] + float(selector["selected_alpha"]) * (
        predictions[HISTORY] - predictions[ANCHOR]
    )
    seed_values = list(seeds.values())
    integrity = {
        **common,
        "estimate_rows": len(estimates),
        "q_fit_rows": len(q_fit_rows),
        "behavior_fit_rows": len(behavior_rows),
        "risk_rows": len(risk_output),
        "q_folds_complete": len(q_fits) == 12,
        "behavior_folds_complete": len(behavior_fits) == 9,
        "selection_estimation_seed_overlap": int(
            len(seed_values) != len(set(seed_values))
        ),
        "oracle_columns_after_drop": int(
            len(set(ORACLE_COLUMNS).intersection(selection.columns))
            + len(set(ORACLE_COLUMNS).intersection(estimation.columns))
        ),
        "endpoint_identity_error": float(selector["endpoint_identity_error"]),
        "selected_mixture_identity_error": float(
            np.max(np.abs(predictions[PRIMARY] - expected))
        ),
        "q_nonconvergence": int((~q_fits["outcome_converged"].astype(bool)).sum()),
        "behavior_nonconvergence": int(
            (~behavior_fits["converged"].astype(bool)).sum()
        ),
        "history_or_future_violations": int(
            (~behavior_fits["history_only"].astype(bool)).sum()
            + behavior_fits["contains_treatment_induced_k"].astype(bool).sum()
            + (
                q_fits.loc[q_fits["architecture"].eq(HISTORY), "observed_history_retained"]
                .astype(bool)
                .eq(False)
                .sum()
            )
        ),
        "oracle_u_use": int(q_fits["oracle_u_used"].astype(bool).sum()),
        "truth_or_architecture_selection": int(
            bool(selector["selection_uses_truth"])
        ),
        "effect_evaluation_outcome_access": int(
            q_fits["effect_evaluation_outcome_columns_read"].sum()
            + int(selector["effect_evaluation_outcome_columns_read"])
        ),
        "weight_support_failure": int(not bool(selector["weight_brake_pass"])),
        "selected_alpha_out_of_bounds": int(
            not 0.0 <= float(selector["selected_alpha"]) <= 1.0
        ),
        "probability_bound_violations": 0,
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    return {
        "estimates": estimates,
        "q_fit_diagnostics": q_fit_rows,
        "behavior_diagnostics": behavior_rows,
        "risk_diagnostics": risk_output,
        "selectors": [selector_row],
        "integrity": [integrity],
    }


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def build_comparison(by_cell: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (endpoint, cell_id), frame in by_cell.groupby(
        ["endpoint", "cell_id"], sort=True
    ):
        lookup = frame.set_index("method")
        primary = lookup.loc[PRIMARY]
        anchor = lookup.loc[ANCHOR]
        history = lookup.loc[HISTORY]
        candidate_shift = float(primary["bias"] - anchor["bias"])
        needed_shift = float(-anchor["bias"])
        rows.append(
            {
                "endpoint": endpoint,
                "cell_id": cell_id,
                "primary_rmse": float(primary["rmse"]),
                "primary_bias": float(primary["bias"]),
                "anchor_rmse": float(anchor["rmse"]),
                "anchor_bias": float(anchor["bias"]),
                "full_history_rmse": float(history["rmse"]),
                "full_history_bias": float(history["bias"]),
                "relative_rmse_improvement_vs_anchor": float(
                    1.0 - primary["rmse"] / anchor["rmse"]
                ),
                "relative_rmse_improvement_vs_full_history": float(
                    1.0 - primary["rmse"] / history["rmse"]
                ),
                "absolute_bias_improvement_vs_anchor": float(
                    abs(anchor["bias"]) - abs(primary["bias"])
                ),
                "mean_candidate_shift": candidate_shift,
                "mean_needed_shift": needed_shift,
                "shift_toward_truth": bool(candidate_shift * needed_shift > 0.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["endpoint", "cell_id"], ignore_index=True)


def summarize_selectors(selectors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for endpoint, frame in selectors.groupby("endpoint", sort=True):
        rows.append(
            {
                "endpoint": endpoint,
                "tasks": int(len(frame)),
                "departure_rate": float(frame["departed_from_anchor"].astype(bool).mean()),
                "mean_selected_alpha": float(frame["selected_alpha"].mean()),
                "mean_analytic_alpha": float(frame["analytic_alpha"].mean()),
                "minimum_selected_alpha": float(frame["selected_alpha"].min()),
                "maximum_selected_alpha": float(frame["selected_alpha"].max()),
                "weight_pass_rate": float(frame["weight_brake_pass"].astype(bool).mean()),
                "convergence_pass_rate": float(
                    frame["convergence_brake_pass"].astype(bool).mean()
                ),
                "truth_free_rate": float((~frame["selection_uses_truth"].astype(bool)).mean()),
                "mean_raw_weight_p99": float(frame["raw_weight_p99"].mean()),
                "maximum_raw_weight_p99": float(frame["raw_weight_p99"].max()),
                "maximum_raw_weight_max": float(frame["raw_weight_max"].max()),
                "maximum_capped_weight_fraction": float(
                    frame["capped_weight_fraction"].max()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_integrity(
    config: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    elapsed_seconds: float,
) -> dict[str, Any]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    expected_tasks = len(ENDPOINTS) * cells * int(block["replications"])
    estimate_keys = ["endpoint", "cell_id", "replication", "method"]
    q_keys = ["endpoint", "cell_id", "replication", "cohort", "architecture", "fold"]
    behavior_keys = ["endpoint", "cell_id", "replication", "fold", "stage"]
    risk_keys = ["endpoint", "cell_id", "replication", "row_type", "label"]
    task_keys = ["endpoint", "cell_id", "replication"]
    facts = {
        "expected_tasks": expected_tasks,
        "observed_tasks": int(len(frames["integrity"])),
        "expected_estimate_rows": expected_tasks * len(METHODS),
        "observed_estimate_rows": int(len(frames["estimates"])),
        "expected_q_fit_rows": expected_tasks * 12,
        "observed_q_fit_rows": int(len(frames["q_fit_diagnostics"])),
        "expected_behavior_fit_rows": expected_tasks * 9,
        "observed_behavior_fit_rows": int(len(frames["behavior_diagnostics"])),
        "expected_risk_rows": expected_tasks * 6,
        "observed_risk_rows": int(len(frames["risk_diagnostics"])),
        "duplicate_estimate_keys": int(frames["estimates"].duplicated(estimate_keys).sum()),
        "duplicate_q_fit_keys": int(frames["q_fit_diagnostics"].duplicated(q_keys).sum()),
        "duplicate_behavior_keys": int(frames["behavior_diagnostics"].duplicated(behavior_keys).sum()),
        "duplicate_risk_keys": int(frames["risk_diagnostics"].duplicated(risk_keys).sum()),
        "duplicate_selector_keys": int(frames["selectors"].duplicated(task_keys).sum()),
        "incomplete_q_folds": int((~frames["integrity"]["q_folds_complete"].astype(bool)).sum()),
        "incomplete_behavior_folds": int((~frames["integrity"]["behavior_folds_complete"].astype(bool)).sum()),
        "q_nonconvergence": int(frames["integrity"]["q_nonconvergence"].sum()),
        "behavior_nonconvergence": int(frames["integrity"]["behavior_nonconvergence"].sum()),
        "nonfinite_estimates": int(
            (~np.isfinite(frames["estimates"][["truth", "estimate", "error"]].to_numpy(dtype=float))).sum()
        ),
        "history_or_future_violations": int(frames["integrity"]["history_or_future_violations"].sum()),
        "oracle_u_use": int(frames["integrity"]["oracle_u_use"].sum()),
        "truth_or_architecture_selection": int(frames["integrity"]["truth_or_architecture_selection"].sum()),
        "effect_evaluation_outcome_access": int(frames["integrity"]["effect_evaluation_outcome_access"].sum()),
        "selection_estimation_seed_overlap": int(frames["integrity"]["selection_estimation_seed_overlap"].sum()),
        "oracle_columns_after_drop": int(frames["integrity"]["oracle_columns_after_drop"].sum()),
        "maximum_endpoint_identity_error": float(frames["integrity"]["endpoint_identity_error"].max()),
        "maximum_selected_mixture_identity_error": float(frames["integrity"]["selected_mixture_identity_error"].max()),
        "weight_support_failures": int(frames["integrity"]["weight_support_failure"].sum()),
        "selected_alpha_out_of_bounds": int(frames["integrity"]["selected_alpha_out_of_bounds"].sum()),
        "probability_bound_violations": int(frames["integrity"]["probability_bound_violations"].sum()),
        "patient_or_hidden_output": int(
            frames["integrity"][["patient_trajectory_written", "hidden_u_written"]]
            .astype(bool)
            .sum()
            .sum()
        ),
        "elapsed_seconds": float(elapsed_seconds),
    }
    threshold = config["integrity_thresholds"]
    checks = {
        "design": all(design_checks.values()),
        "task_count": facts["observed_tasks"] == facts["expected_tasks"],
        "estimate_count": facts["observed_estimate_rows"] == facts["expected_estimate_rows"],
        "q_fit_count": facts["observed_q_fit_rows"] == facts["expected_q_fit_rows"],
        "behavior_fit_count": facts["observed_behavior_fit_rows"] == facts["expected_behavior_fit_rows"],
        "risk_count": facts["observed_risk_rows"] == facts["expected_risk_rows"],
        "unique_keys": sum(value for key, value in facts.items() if key.startswith("duplicate_"))
        <= int(threshold["maximum_duplicate_keys"]),
        "folds_complete": facts["incomplete_q_folds"] == 0
        and facts["incomplete_behavior_folds"] == 0,
        "convergence": facts["q_nonconvergence"] + facts["behavior_nonconvergence"]
        <= int(threshold["maximum_nonconvergence"]),
        "finite": facts["nonfinite_estimates"] <= int(threshold["maximum_nonfinite"]),
        "history_only": facts["history_or_future_violations"]
        <= int(threshold["maximum_history_or_future_violations"]),
        "no_oracle_u": facts["oracle_u_use"] <= int(threshold["maximum_oracle_u_use"])
        and facts["oracle_columns_after_drop"] == 0,
        "no_truth_selection": facts["truth_or_architecture_selection"]
        <= int(threshold["maximum_truth_or_architecture_selection"]),
        "effect_blinded": facts["effect_evaluation_outcome_access"]
        <= int(threshold["maximum_effect_evaluation_outcome_access"]),
        "cohorts_disjoint": facts["selection_estimation_seed_overlap"]
        <= int(threshold["maximum_selection_estimation_seed_overlap"]),
        "endpoint_identity": max(
            facts["maximum_endpoint_identity_error"],
            facts["maximum_selected_mixture_identity_error"],
        )
        <= float(threshold["maximum_endpoint_identity_error"]),
        "probability_bounds": facts["probability_bound_violations"]
        <= int(threshold["maximum_probability_bound_violations"]),
        "support_qualified": facts["weight_support_failures"] == 0,
        "alpha_bounded": facts["selected_alpha_out_of_bounds"] == 0,
        "no_patient_or_hidden_output": facts["patient_or_hidden_output"] == 0,
        "wall_time_bounded": mode_is_smoke(block)
        or elapsed_seconds
        <= 60.0 * float(config["execution"]["maximum_pilot_wall_minutes"]),
    }
    return {
        "design_checks": design_checks,
        "facts": facts,
        "checks": {name: bool(value) for name, value in checks.items()},
        "integrity_pass": bool(all(checks.values())),
    }


def mode_is_smoke(block: dict[str, Any]) -> bool:
    return bool(block["anchor_cell_only"])


def build_gate(
    config: dict[str, Any],
    mode: str,
    aggregate: pd.DataFrame,
    comparison: pd.DataFrame,
    selector_summary: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "stage": "V3_Stage_5D3_HSOQA_Dual_Sentinel",
            "mode": mode,
            "interpretation_allowed": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "smoke_pass": bool(integrity["integrity_pass"]),
            "hsoqa_dual_sentinel_pass": False,
            "full_q_structure_bridge_open": False,
            "stage5d_inference_open": False,
            "v3_d10_full_pass": False,
        }
    thresholds = config["pilot_gates"]
    shared = comparison.loc[comparison["endpoint"].eq(SHARED_ENDPOINT)]
    shared_mean = float(shared["relative_rmse_improvement_vs_anchor"].mean())
    shared_worst = float(shared["relative_rmse_improvement_vs_anchor"].min())
    shared_bias_increase = float(
        np.mean(np.abs(shared["primary_bias"]))
        - np.mean(np.abs(shared["anchor_bias"]))
    )
    shared_checks = {
        "mean_rmse_guardrail": shared_mean
        >= float(thresholds["minimum_shared_mean_rmse_improvement_vs_anchor"]),
        "worst_cell_rmse_guardrail": shared_worst
        >= -float(thresholds["maximum_shared_worst_cell_rmse_degradation_vs_anchor"]),
        "bias_guardrail": shared_bias_increase
        <= float(thresholds["maximum_shared_mean_cell_absolute_bias_increase_vs_anchor"]),
    }
    latent = comparison.loc[comparison["endpoint"].eq(LATENT_ENDPOINT)]
    lookup = aggregate.loc[aggregate["endpoint"].eq(LATENT_ENDPOINT)].set_index("method")
    primary = lookup.loc[PRIMARY]
    anchor = lookup.loc[ANCHOR]
    history = lookup.loc[HISTORY]
    bias_reduction = float(
        1.0 - primary["mean_cell_absolute_bias"] / anchor["mean_cell_absolute_bias"]
    )
    rmse_reduction = float(1.0 - primary["pooled_rmse"] / anchor["pooled_rmse"])
    cells_improved = int((latent["absolute_bias_improvement_vs_anchor"] > 0.0).sum())
    maximum_degradation = float((-latent["absolute_bias_improvement_vs_anchor"]).max())
    history_ratio = float(primary["pooled_rmse"] / history["pooled_rmse"])
    cells_shift_toward_truth = int(latent["shift_toward_truth"].sum())
    latent_checks = {
        "absolute_bias": float(primary["mean_cell_absolute_bias"])
        <= float(thresholds["maximum_latent_primary_mean_cell_absolute_bias"]),
        "bias_reduction": bias_reduction
        >= float(thresholds["minimum_latent_mean_cell_absolute_bias_reduction_vs_anchor"]),
        "rmse_reduction": rmse_reduction
        >= float(thresholds["minimum_latent_pooled_rmse_reduction_vs_anchor"]),
        "cells_improved": cells_improved
        >= int(thresholds["minimum_latent_cells_with_bias_improvement"]),
        "cell_bias_degradation": maximum_degradation
        <= float(thresholds["maximum_latent_cell_bias_degradation"]),
        "max_cell_absolute_bias": float(np.abs(latent["primary_bias"]).max())
        <= float(thresholds["maximum_latent_cell_absolute_bias"]),
        "full_history_rmse_guardrail": history_ratio
        <= float(thresholds["maximum_latent_pooled_rmse_ratio_vs_full_history"]),
        "shift_direction": cells_shift_toward_truth
        >= int(thresholds["minimum_latent_cells_with_shift_toward_truth"]),
    }
    selector_lookup = selector_summary.set_index("endpoint")
    shared_selector = selector_lookup.loc[SHARED_ENDPOINT]
    latent_selector = selector_lookup.loc[LATENT_ENDPOINT]
    selector_checks = {
        "shared_departure_rate": float(shared_selector["departure_rate"])
        <= float(thresholds["maximum_shared_departure_rate"]),
        "shared_mean_alpha": float(shared_selector["mean_selected_alpha"])
        <= float(thresholds["maximum_shared_mean_selected_alpha"]),
        "latent_departure_rate": float(latent_selector["departure_rate"])
        >= float(thresholds["minimum_latent_departure_rate"]),
        "latent_mean_alpha": float(latent_selector["mean_selected_alpha"])
        >= float(thresholds["minimum_latent_mean_selected_alpha"]),
        "support_all_tasks": bool(
            (selector_summary["weight_pass_rate"] == 1.0).all()
        ),
        "convergence_all_tasks": bool(
            (selector_summary["convergence_pass_rate"] == 1.0).all()
        ),
        "truth_free_all_tasks": bool(
            (selector_summary["truth_free_rate"] == 1.0).all()
        ),
    }
    passed = bool(
        integrity["integrity_pass"]
        and all(shared_checks.values())
        and all(latent_checks.values())
        and all(selector_checks.values())
    )
    return {
        "stage": "V3_Stage_5D3_HSOQA_Dual_Sentinel",
        "mode": mode,
        "interpretation_allowed": True,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "shared_reference": {
            "mean_relative_rmse_improvement_vs_anchor": shared_mean,
            "worst_cell_relative_rmse_improvement_vs_anchor": shared_worst,
            "mean_cell_absolute_bias_increase_vs_anchor": shared_bias_increase,
            "checks": {name: bool(value) for name, value in shared_checks.items()},
        },
        "latent_history": {
            "primary_mean_cell_absolute_bias": float(primary["mean_cell_absolute_bias"]),
            "mean_cell_absolute_bias_reduction_vs_anchor": bias_reduction,
            "pooled_rmse_reduction_vs_anchor": rmse_reduction,
            "cells_with_bias_improvement": cells_improved,
            "maximum_cell_bias_degradation": maximum_degradation,
            "maximum_cell_absolute_bias": float(np.abs(latent["primary_bias"]).max()),
            "pooled_rmse_ratio_vs_full_history": history_ratio,
            "cells_with_shift_toward_truth": cells_shift_toward_truth,
            "checks": {name: bool(value) for name, value in latent_checks.items()},
        },
        "selector_discrimination": {
            "shared_departure_rate": float(shared_selector["departure_rate"]),
            "shared_mean_selected_alpha": float(shared_selector["mean_selected_alpha"]),
            "latent_departure_rate": float(latent_selector["departure_rate"]),
            "latent_mean_selected_alpha": float(latent_selector["mean_selected_alpha"]),
            "checks": {name: bool(value) for name, value in selector_checks.items()},
        },
        "hsoqa_dual_sentinel_pass": passed,
        "full_q_structure_bridge_open": passed,
        "stage5d_inference_open": False,
        "v3_d10_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def paired_bootstrap(
    estimates: pd.DataFrame, config: dict[str, Any], mode: str
) -> pd.DataFrame:
    draws = int(config["bootstrap"]["draws"])
    rows: list[dict[str, Any]] = []
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        endpoint_frame = estimates.loc[estimates["endpoint"].eq(endpoint)]
        cells = sorted(endpoint_frame["cell_id"].unique())
        for comparator_index, comparator in enumerate((ANCHOR, HISTORY)):
            rng = np.random.default_rng(
                int(config["bootstrap"]["seed"])
                + endpoint_index * 100000
                + comparator_index * 1000
                + (0 if mode == "smoke" else 1)
            )
            improvements = []
            for cell in cells:
                pivot = endpoint_frame.loc[
                    endpoint_frame["cell_id"].eq(cell)
                ].pivot(index="replication", columns="method", values="error").sort_index()
                index = rng.integers(0, len(pivot), size=(draws, len(pivot)))
                primary_rmse = np.sqrt(
                    np.mean(np.square(pivot[PRIMARY].to_numpy(dtype=float)[index]), axis=1)
                )
                other_rmse = np.sqrt(
                    np.mean(np.square(pivot[comparator].to_numpy(dtype=float)[index]), axis=1)
                )
                improvements.append(1.0 - primary_rmse / other_rmse)
            values = np.mean(np.column_stack(improvements), axis=1)
            rows.append(
                {
                    "endpoint": endpoint,
                    "comparator": comparator,
                    "bootstrap_mean": float(np.mean(values)),
                    "ci_lower": float(np.quantile(values, 0.025)),
                    "ci_upper": float(np.quantile(values, 0.975)),
                    "gate_used": False,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage5d3_hsoqa_dual_sentinel_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "pilot"], default="smoke")
    args = parser.parse_args()
    config_path = util.resolved(args.config)
    config = util.load_json(config_path)
    parent_gate = util.load_json(config["parent_stage5d2_gate"])
    parent_audit = util.load_json(config["parent_stage5d2_audit"])
    d7_gate = util.load_json(config["parent_d7_gate"])
    d7_audit = util.load_json(config["parent_d7_audit"])
    c2c = util.load_json(config["parent_stage5c2c_config"])
    stage2 = util.load_json(config["stage2_config"])
    stage3 = util.load_json(config["stage3_config"])
    stage4 = util.load_json(config["stage4_config"])
    stage5c1b = util.load_json(config["stage5c1b_config"])
    base_dgp = util.load_json(config["base_dgp_config"])
    source_parent = util.load_json(stage4["parent_v2_1_config"])
    truth_shared = pd.read_csv(util.resolved(config["stage3_truth"]))
    truth_latent = pd.read_csv(util.resolved(config["stage5c_truth"]))
    design_checks = validate_design(
        config,
        args.mode,
        parent_gate,
        parent_audit,
        d7_gate,
        d7_audit,
        c2c,
        stage2,
        stage3,
        stage4,
        stage5c1b,
        truth_shared,
        truth_latent,
    )
    block = config["blocks"][args.mode]
    shared_structure = next(
        row for row in stage3["structures"] if row["name"] == SHARED_ENDPOINT
    )
    latent_scenario = next(
        row for row in stage4["scenarios"] if row["name"] == LATENT_ENDPOINT
    )
    shared_truth = truth_shared.loc[
        truth_shared["structure"].eq(SHARED_ENDPOINT)
        & truth_shared["target"].eq(TARGET)
    ].set_index("base_cell_id")["truth"]
    latent_truth = truth_latent.loc[
        truth_latent["source_scenario"].eq(LATENT_ENDPOINT)
        & truth_latent["target"].eq(TARGET)
    ].set_index("cell_id")["truth"]
    cells = stage2["cells"][:1] if bool(block["anchor_cell_only"]) else stage2["cells"]
    payloads = []
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        truth_index = shared_truth if endpoint == SHARED_ENDPOINT else latent_truth
        for cell_index, cell in enumerate(cells):
            for replication in range(int(block["replications"])):
                payloads.append(
                    (
                        config,
                        block,
                        stage2,
                        base_dgp,
                        shared_structure,
                        latent_scenario,
                        source_parent["treatment_policy_shift"],
                        endpoint,
                        endpoint_index,
                        cell,
                        cell_index,
                        replication,
                        float(truth_index.loc[cell["cell_id"]]),
                    )
                )

    output_dir = util.resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    names = (
        "estimates",
        "q_fit_diagnostics",
        "behavior_diagnostics",
        "risk_diagnostics",
        "selectors",
        "integrity",
    )
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.3 {args.mode}: {len(payloads)} independent-selection tasks, "
        f"{len(payloads) * len(METHODS)} estimates, workers={workers}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_replication, payload) for payload in payloads]
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            for name in names:
                outputs[name].extend(result[name])
            if completed % max(1, min(10, len(payloads) // 8)) == 0 or completed == len(payloads):
                print(
                    f"completed {completed}/{len(payloads)}; elapsed={time.time()-started:.1f}s",
                    flush=True,
                )

    elapsed = float(time.time() - started)
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    sort_preference = [
        "endpoint",
        "cell_id",
        "replication",
        "method",
        "cohort",
        "architecture",
        "fold",
        "stage",
        "row_type",
        "label",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_stage5d3_{name}.csv", index=False)

    by_cell = util.summarize_by_cell(frames["estimates"])
    aggregate = util.summarize_aggregate(frames["estimates"], by_cell)
    comparison = build_comparison(by_cell)
    selector_summary = summarize_selectors(frames["selectors"])
    bootstrap = paired_bootstrap(frames["estimates"], config, args.mode)
    integrity = build_integrity(config, block, frames, design_checks, elapsed)
    gate = build_gate(
        config, args.mode, aggregate, comparison, selector_summary, integrity
    )
    by_cell.to_csv(output_dir / "v3_stage5d3_performance_by_cell.csv", index=False)
    aggregate.to_csv(output_dir / "v3_stage5d3_performance_aggregate.csv", index=False)
    comparison.to_csv(output_dir / "v3_stage5d3_comparison_by_cell.csv", index=False)
    selector_summary.to_csv(output_dir / "v3_stage5d3_selector_summary.csv", index=False)
    bootstrap.to_csv(output_dir / "v3_stage5d3_bootstrap_summary.csv", index=False)
    (output_dir / "v3_stage5d3_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d3_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    truth_output = pd.concat(
        [
            pd.DataFrame(
                {
                    "endpoint": SHARED_ENDPOINT,
                    "cell_id": shared_truth.index,
                    "truth": shared_truth.values,
                }
            ),
            pd.DataFrame(
                {
                    "endpoint": LATENT_ENDPOINT,
                    "cell_id": latent_truth.index,
                    "truth": latent_truth.values,
                }
            ),
        ],
        ignore_index=True,
    )
    truth_output.to_csv(output_dir / "v3_stage5d3_truth.csv", index=False)

    source_paths = [
        config_path,
        util.resolved(config["contract"]),
        util.resolved(config["feasibility_audit"]),
        util.resolved(config["parent_rca"]),
        util.resolved(config["parent_stage5c2c_config"]),
        Path(__file__).resolve(),
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_target_aware_source_shrinkage.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
        util.resolved(config["stage3_truth"]),
        util.resolved(config["stage5c_truth"]),
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    manifest = {
        "stage": "V3_Stage_5D3_HSOQA_Dual_Sentinel",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "workers": workers,
        "tasks": int(len(payloads)),
        "method_estimates": int(len(frames["estimates"])),
        "q_fits": int(len(frames["q_fit_diagnostics"])),
        "behavior_fits": int(len(frames["behavior_diagnostics"])),
        "package_versions": util.package_versions(),
        "source_sha256": {
            str(path.relative_to(ROOT)): util.sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): util.sha256(path) for path in output_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
