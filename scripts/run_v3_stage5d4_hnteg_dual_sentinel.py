#!/usr/bin/env python3
"""Run the frozen V3 Stage-5D.4 HN-TEG dual-sentinel screen."""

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
from scripts import run_v3_stage5d3_hsoqa_dual_sentinel as parent  # noqa: E402
from src.estimation.v3_history_necessity_target_equivalence import (  # noqa: E402
    ANCHOR,
    HISTORY,
    PRIMARY,
    independent_selection_estimation_hnteg,
)


SHARED_ENDPOINT = util.SHARED_ENDPOINT
LATENT_ENDPOINT = util.LATENT_ENDPOINT
ENDPOINTS = [SHARED_ENDPOINT, LATENT_ENDPOINT]
METHODS = [ANCHOR, HISTORY, PRIMARY]
TARGET = util.TARGET
ORACLE_COLUMNS = ["U_hidden", "g0", "g1", "g2", "outcome_probability"]
PARENT_PRIMARY = parent.PRIMARY


def seed_envelope(config: dict[str, Any], block: dict[str, Any]) -> tuple[int, int]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    stride = config["seed_stride"]
    return (
        int(block["random_seed"]),
        int(block["random_seed"])
        + (len(ENDPOINTS) - 1) * int(stride["endpoint"])
        + (cells - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, config["seed_offsets"].values())),
    )


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    parent_config: dict[str, Any],
    d7_gate: dict[str, Any],
    d7_audit: dict[str, Any],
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
    support_fields = (
        "deltas",
        "behavior_logistic_c",
        "behavior_max_iter",
        "behavior_tolerance",
        "behavior_probability_floor",
        "score_weight_cap",
        "maximum_raw_weight_p99",
        "maximum_capped_weight_fraction",
        "one_sided_z",
        "numeric_tolerance",
    )
    checks = {
        "parent_hsoqa_failed": not bool(parent_gate["hsoqa_dual_sentinel_pass"]),
        "parent_hsoqa_integrity": bool(parent_gate["integrity_pass"]),
        "parent_hsoqa_audit": bool(parent_audit["audit_pass"]),
        "parent_hsoqa_gate_agreement": bool(parent_audit["gate_agreement"]),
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
        "support_settings_inherited": all(
            config["target_shift"][name] == parent_config["target_risk"][name]
            for name in support_fields
        ),
        "practical_margin_fixed": float(config["target_shift"]["practical_margin"])
        == 0.005,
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
        "seed_blocks_disjoint": util.disjoint(envelopes["smoke"], envelopes["pilot"]),
        "seeds_after_stage5d3": min(start for start, _ in envelopes.values())
        > int(parent_config["bootstrap"]["seed"]),
        "pilot_before_bootstrap": envelopes["pilot"][1]
        < int(config["bootstrap"]["seed"]),
        "seeds_before_boundary": int(config["bootstrap"]["seed"]) < 1_920_000_000,
        "seeds_uint32": int(config["bootstrap"]["seed"]) <= 2**32 - 1,
        "scientific_gates_inherited": config["pilot_gates"]
        == parent_config["pilot_gates"],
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
        "output_inside_project": util.resolved(config["output_directory"]).is_relative_to(ROOT),
        "resource_wall_limit": int(config["execution"]["maximum_pilot_wall_minutes"])
        == 30,
        "mode_known": mode in blocks,
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.4 design validation failed: {failed}")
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
        raise ValueError(f"unknown Stage-5D.4 endpoint: {endpoint}")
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
    base_seed = (
        int(block["random_seed"])
        + int(endpoint_index) * int(stride["endpoint"])
        + int(cell_index) * int(stride["cell"])
        + int(replication) * int(stride["replication"])
    )
    seeds = {
        name: base_seed + int(value) for name, value in config["seed_offsets"].items()
    }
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
    predictions, q_fits, behavior_fits, shift_rows, selector = (
        independent_selection_estimation_hnteg(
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
        _estimate_row(common, method, predictions[method], truth) for method in METHODS
    ]
    q_rows = [{**common, **row} for row in q_fits.to_dict(orient="records")]
    behavior_rows = [
        {**common, **row} for row in behavior_fits.to_dict(orient="records")
    ]
    shift_output = [
        {**common, **row} for row in shift_rows.to_dict(orient="records")
    ]
    selector_row = {**common, **selector}
    expected = (
        predictions[HISTORY]
        if float(selector["selected_alpha"]) == 1.0
        else predictions[ANCHOR]
    )
    shift_formula = abs(float(selector["mean_target_shift"])) - float(
        config["target_shift"]["one_sided_z"]
    ) * float(selector["target_shift_standard_error"])
    integrity = {
        **common,
        "estimate_rows": len(estimates),
        "q_fit_rows": len(q_rows),
        "behavior_fit_rows": len(behavior_rows),
        "shift_rows": len(shift_output),
        "q_folds_complete": len(q_fits) == 12,
        "behavior_folds_complete": len(behavior_fits) == 9,
        "selection_estimation_seed_overlap": int(
            len(seeds.values()) != len(set(seeds.values()))
        ),
        "oracle_columns_after_drop": int(
            len(set(ORACLE_COLUMNS).intersection(selection.columns))
            + len(set(ORACLE_COLUMNS).intersection(estimation.columns))
        ),
        "endpoint_identity_error": float(selector["endpoint_identity_error"]),
        "selected_endpoint_identity_error": float(
            np.max(np.abs(predictions[PRIMARY] - expected))
        ),
        "target_shift_formula_error": float(
            abs(shift_formula - float(selector["target_shift_lower_bound"]))
        ),
        "non_equivalence_decision_mismatch": int(
            bool(selector["history_non_equivalence_pass"])
            != bool(
                float(selector["target_shift_lower_bound"])
                >= float(config["target_shift"]["practical_margin"])
            )
        ),
        "q_nonconvergence": int((~q_fits["outcome_converged"].astype(bool)).sum()),
        "behavior_nonconvergence": int((~behavior_fits["converged"].astype(bool)).sum()),
        "history_or_future_violations": int(
            (~behavior_fits["history_only"].astype(bool)).sum()
            + behavior_fits["contains_treatment_induced_k"].astype(bool).sum()
            + q_fits.loc[
                q_fits["architecture"].eq(HISTORY), "observed_history_retained"
            ].astype(bool).eq(False).sum()
        ),
        "oracle_u_use": int(q_fits["oracle_u_used"].astype(bool).sum())
        + int(bool(selector["selection_uses_oracle_u"])),
        "truth_or_architecture_selection": int(
            bool(selector["selection_uses_truth"])
            or bool(selector["selection_uses_dgp_structure_label"])
        ),
        "effect_evaluation_outcome_access": int(
            q_fits["effect_evaluation_outcome_columns_read"].sum()
            + int(selector["effect_evaluation_outcome_columns_read"])
        ),
        "weight_support_failure": int(not bool(selector["weight_brake_pass"])),
        "nonbinary_alpha": int(float(selector["selected_alpha"]) not in (0.0, 1.0)),
        "probability_bound_violations": 0,
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    return {
        "estimates": estimates,
        "q_fit_diagnostics": q_rows,
        "behavior_diagnostics": behavior_rows,
        "shift_diagnostics": shift_output,
        "selectors": [selector_row],
        "integrity": [integrity],
    }


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def build_comparison(by_cell: pd.DataFrame) -> pd.DataFrame:
    alias = by_cell.copy()
    alias.loc[alias["method"].eq(PRIMARY), "method"] = PARENT_PRIMARY
    return parent.build_comparison(alias)


def summarize_selectors(selectors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for endpoint, frame in selectors.groupby("endpoint", sort=True):
        rows.append(
            {
                "endpoint": endpoint,
                "tasks": int(len(frame)),
                "departure_rate": float(frame["departed_from_anchor"].astype(bool).mean()),
                "mean_selected_alpha": float(frame["selected_alpha"].mean()),
                "minimum_selected_alpha": float(frame["selected_alpha"].min()),
                "maximum_selected_alpha": float(frame["selected_alpha"].max()),
                "mean_target_shift": float(frame["mean_target_shift"].mean()),
                "mean_absolute_target_shift": float(frame["absolute_mean_target_shift"].mean()),
                "mean_target_shift_lower_bound": float(frame["target_shift_lower_bound"].mean()),
                "non_equivalence_pass_rate": float(frame["history_non_equivalence_pass"].astype(bool).mean()),
                "weight_pass_rate": float(frame["weight_brake_pass"].astype(bool).mean()),
                "convergence_pass_rate": float(frame["convergence_brake_pass"].astype(bool).mean()),
                "truth_free_rate": float((~frame["selection_uses_truth"].astype(bool)).mean()),
                "mean_raw_weight_p99": float(frame["raw_weight_p99"].mean()),
                "maximum_raw_weight_p99": float(frame["raw_weight_p99"].max()),
                "maximum_raw_weight_max": float(frame["raw_weight_max"].max()),
                "maximum_capped_weight_fraction": float(frame["capped_weight_fraction"].max()),
            }
        )
    return pd.DataFrame(rows)


def build_integrity(
    config: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    elapsed: float,
) -> dict[str, Any]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    tasks = len(ENDPOINTS) * cells * int(block["replications"])
    task_keys = ["endpoint", "cell_id", "replication"]
    facts = {
        "expected_tasks": tasks,
        "observed_tasks": int(len(frames["integrity"])),
        "observed_estimates": int(len(frames["estimates"])),
        "observed_q_fits": int(len(frames["q_fit_diagnostics"])),
        "observed_behavior_fits": int(len(frames["behavior_diagnostics"])),
        "observed_shift_rows": int(len(frames["shift_diagnostics"])),
        "duplicate_tasks": int(frames["integrity"].duplicated(task_keys).sum()),
        "duplicate_estimates": int(frames["estimates"].duplicated(task_keys + ["method"]).sum()),
        "duplicate_q_fits": int(frames["q_fit_diagnostics"].duplicated(task_keys + ["cohort", "architecture", "fold"]).sum()),
        "duplicate_behavior": int(frames["behavior_diagnostics"].duplicated(task_keys + ["stage", "fold"]).sum()),
        "duplicate_shift": int(frames["shift_diagnostics"].duplicated(task_keys + ["row_type", "fold"]).sum()),
        "nonfinite_estimates": int((~np.isfinite(frames["estimates"][["truth", "estimate", "error"]])).sum().sum()),
        "q_nonconvergence": int(frames["integrity"]["q_nonconvergence"].sum()),
        "behavior_nonconvergence": int(frames["integrity"]["behavior_nonconvergence"].sum()),
        "history_or_future_violations": int(frames["integrity"]["history_or_future_violations"].sum()),
        "oracle_u_use": int(frames["integrity"]["oracle_u_use"].sum()),
        "truth_or_architecture_selection": int(frames["integrity"]["truth_or_architecture_selection"].sum()),
        "effect_evaluation_outcome_access": int(frames["integrity"]["effect_evaluation_outcome_access"].sum()),
        "selection_estimation_seed_overlap": int(frames["integrity"]["selection_estimation_seed_overlap"].sum()),
        "oracle_columns_after_drop": int(frames["integrity"]["oracle_columns_after_drop"].sum()),
        "weight_support_failures": int(frames["integrity"]["weight_support_failure"].sum()),
        "nonbinary_alpha": int(frames["integrity"]["nonbinary_alpha"].sum()),
        "non_equivalence_decision_mismatches": int(frames["integrity"]["non_equivalence_decision_mismatch"].sum()),
        "maximum_endpoint_identity_error": float(frames["integrity"]["endpoint_identity_error"].max()),
        "maximum_selected_endpoint_identity_error": float(frames["integrity"]["selected_endpoint_identity_error"].max()),
        "maximum_target_shift_formula_error": float(frames["integrity"]["target_shift_formula_error"].max()),
        "patient_or_hidden_output": int(frames["integrity"][["patient_trajectory_written", "hidden_u_written"]].astype(bool).sum().sum()),
        "elapsed_seconds": float(elapsed),
    }
    threshold = config["integrity_thresholds"]
    checks = {
        "design": all(design_checks.values()),
        "task_count": facts["observed_tasks"] == tasks,
        "estimate_count": facts["observed_estimates"] == tasks * 3,
        "q_fit_count": facts["observed_q_fits"] == tasks * 12,
        "behavior_count": facts["observed_behavior_fits"] == tasks * 9,
        "shift_count": facts["observed_shift_rows"] == tasks * 4,
        "unique_keys": sum(value for key, value in facts.items() if key.startswith("duplicate_")) == 0,
        "finite": facts["nonfinite_estimates"] <= int(threshold["maximum_nonfinite"]),
        "convergence": facts["q_nonconvergence"] + facts["behavior_nonconvergence"] <= int(threshold["maximum_nonconvergence"]),
        "history_only": facts["history_or_future_violations"] <= int(threshold["maximum_history_or_future_violations"]),
        "no_oracle": facts["oracle_u_use"] <= int(threshold["maximum_oracle_u_use"]) and facts["oracle_columns_after_drop"] == 0,
        "truth_free": facts["truth_or_architecture_selection"] <= int(threshold["maximum_truth_or_architecture_selection"]),
        "effect_blinded": facts["effect_evaluation_outcome_access"] <= int(threshold["maximum_effect_evaluation_outcome_access"]),
        "cohorts_disjoint": facts["selection_estimation_seed_overlap"] <= int(threshold["maximum_selection_estimation_seed_overlap"]),
        "support": facts["weight_support_failures"] == 0,
        "binary_alpha": facts["nonbinary_alpha"] == 0,
        "target_shift_rule": facts["non_equivalence_decision_mismatches"] == 0 and facts["maximum_target_shift_formula_error"] <= 1e-15,
        "endpoint_identity": max(facts["maximum_endpoint_identity_error"], facts["maximum_selected_endpoint_identity_error"]) <= float(threshold["maximum_endpoint_identity_error"]),
        "no_patient_or_hidden": facts["patient_or_hidden_output"] == 0,
        "wall_time": bool(block["anchor_cell_only"]) or elapsed <= 60.0 * float(config["execution"]["maximum_pilot_wall_minutes"]),
    }
    return {
        "design_checks": design_checks,
        "facts": facts,
        "checks": {name: bool(value) for name, value in checks.items()},
        "integrity_pass": bool(all(checks.values())),
    }


def build_gate(
    config: dict[str, Any],
    mode: str,
    aggregate: pd.DataFrame,
    comparison: pd.DataFrame,
    selector_summary: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    alias = aggregate.copy()
    alias.loc[alias["method"].eq(PRIMARY), "method"] = PARENT_PRIMARY
    result = parent.build_gate(
        config, mode, alias, comparison, selector_summary, integrity
    )
    result["stage"] = "V3_Stage_5D4_HNTEG_Dual_Sentinel"
    result["hnteg_dual_sentinel_pass"] = bool(
        result.pop("hsoqa_dual_sentinel_pass")
    )
    return result


def paired_bootstrap(
    estimates: pd.DataFrame, config: dict[str, Any], mode: str
) -> pd.DataFrame:
    alias = estimates.copy()
    alias.loc[alias["method"].eq(PRIMARY), "method"] = PARENT_PRIMARY
    return parent.paired_bootstrap(alias, config, mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage5d4_hnteg_dual_sentinel_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "pilot"], default="smoke")
    args = parser.parse_args()
    config_path = util.resolved(args.config)
    config = util.load_json(config_path)
    parent_gate = util.load_json(config["parent_stage5d3_gate"])
    parent_audit = util.load_json(config["parent_stage5d3_audit"])
    parent_config = util.load_json(config["parent_stage5d3_config"])
    d7_gate = util.load_json(config["parent_d7_gate"])
    d7_audit = util.load_json(config["parent_d7_audit"])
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
        parent_config,
        d7_gate,
        d7_audit,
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
        "shift_diagnostics",
        "selectors",
        "integrity",
    )
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.4 {args.mode}: {len(payloads)} independent-selection tasks, "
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
        "stage",
        "row_type",
        "fold",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_stage5d4_{name}.csv", index=False)
    by_cell = util.summarize_by_cell(frames["estimates"])
    aggregate = util.summarize_aggregate(frames["estimates"], by_cell)
    comparison = build_comparison(by_cell)
    selector_summary = summarize_selectors(frames["selectors"])
    bootstrap = paired_bootstrap(frames["estimates"], config, args.mode)
    integrity = build_integrity(config, block, frames, design_checks, elapsed)
    gate = build_gate(
        config, args.mode, aggregate, comparison, selector_summary, integrity
    )
    by_cell.to_csv(output_dir / "v3_stage5d4_performance_by_cell.csv", index=False)
    aggregate.to_csv(output_dir / "v3_stage5d4_performance_aggregate.csv", index=False)
    comparison.to_csv(output_dir / "v3_stage5d4_comparison_by_cell.csv", index=False)
    selector_summary.to_csv(output_dir / "v3_stage5d4_selector_summary.csv", index=False)
    bootstrap.to_csv(output_dir / "v3_stage5d4_bootstrap_summary.csv", index=False)
    (output_dir / "v3_stage5d4_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d4_gate.json").write_text(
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
    truth_output.to_csv(output_dir / "v3_stage5d4_truth.csv", index=False)
    source_paths = [
        config_path,
        util.resolved(config["contract"]),
        util.resolved(config["feasibility_audit"]),
        util.resolved(config["parent_rca"]),
        util.resolved(config["parent_stage5d3_config"]),
        Path(__file__).resolve(),
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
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
        "stage": "V3_Stage_5D4_HNTEG_Dual_Sentinel",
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
