#!/usr/bin/env python3
"""Run the frozen V3 Stage-5A honest-selection refit-inference pilot."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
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
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fixed_target_propensity_benchmark import fold_assignments  # noqa: E402
from scripts.run_v2_conditional_source_gate import (  # noqa: E402
    build_observation_profile,
)
from scripts.run_v3_stage2_bias_variance import _v3_role_map  # noqa: E402
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    apply_precision_role,
    balanced_group_assignments,
    select_factorized_structure,
    two_sample_delete_group_refit,
)
from src.qualification.v3_history_standardized_gate import (  # noqa: E402
    HSOMTThresholds,
    evaluate_history_standardized_gate,
)
from src.qualification.v3_iut_equivalence_gate import (  # noqa: E402
    build_iut_component_results,
    classify_iut_gate,
)
from src.roles.v2_competitor_selectors import role_and_safety_metrics  # noqa: E402
from src.simulation.v2_factorial_role_dgp import (  # noqa: E402
    simulate_v2_factorial_role_dgp,
)
from src.simulation.v3_whole_pipeline_dgp import (  # noqa: E402
    attach_observation_process,
)


UINT32_MAX = 2**32 - 1
PRIMARY_SOURCE_METHOD = "hs_iut_omt"
PARENT_SOURCE_METHOD = "hs_omt"


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_unique_json(value: str | Path) -> dict[str, Any]:
    path = project_path(value)

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, item in pairs:
            if key in output:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            output[key] = item
        return output

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scenario(config: dict[str, Any], name: str) -> dict[str, Any]:
    rows = [row for row in config["scenarios"] if str(row["name"]) == name]
    if len(rows) != 1:
        raise ValueError(f"source scenario is not unique: {name}")
    return rows[0]


def validate_design(
    config: dict[str, Any],
    mode: str,
    stage2: dict[str, Any],
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
) -> dict[str, bool]:
    block = config["blocks"][mode]
    stage4_gate = load_unique_json(
        "results/simulation/v3_stage4b_iut_adjudication_v1/formal/v3_stage4b_gate.json"
    )
    checks = {
        "stage4b_formal_pass": bool(stage4_gate["stage4b_formal_development_pass"]),
        "whole_pipeline_open": bool(
            stage4_gate["whole_pipeline_inference_development_open"]
        ),
        "source_method_frozen": str(stage4b["primary_method"])
        == PRIMARY_SOURCE_METHOD,
        "fixed_target": str(config["inference"]["target"])
        == "fixed_delta_2_minus_delta_0.5",
        "fixed_deltas": list(map(float, config["inference"]["deltas"]))
        == list(map(float, stage2["deltas"])),
        "two_source_scenarios": config["source_scenarios"]
        == ["s0_stable", "s3_rate_moderate"],
        "four_effect_cells": len(stage2["cells"]) == 4,
        "crossfit_folds": int(config["crossfit_folds"]) == 3,
        "delete_groups_valid": 2 <= int(block["delete_groups"]) <= int(
            block["estimation_n_per_source"]
        ),
        "workers": int(config["execution"]["workers"]) == 4,
        "outcome_blind_source_gate": stage4["outcome_columns_used_by_source_gate"]
        == [],
        "clinical_closed": not bool(stage4b["clinical_effect_open"]),
        "external_closed": not bool(stage4b["external_validation_open"]),
        "policy_closed": not bool(stage4b["policy_open"]),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    maximum_seed = (
        int(block["random_seed"])
        + 3 * int(config["seed_stride"]["cell"])
        + int(config["seed_stride"]["source_scenario"])
        + (int(block["replications"]) - 1) * int(config["seed_stride"]["replication"])
        + max(map(int, config["seed_offsets"].values()))
        + 400000
    )
    checks["derived_seed_uint32"] = maximum_seed <= UINT32_MAX
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise AssertionError(f"Stage-5A design validation failed: {failed}")
    return checks


def _source_gate(
    source: pd.DataFrame,
    target: pd.DataFrame,
    scenario: dict[str, Any],
    parent_source: dict[str, Any],
    observation_parent: dict[str, Any],
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
    source_observation_seed: int,
    target_observation_seed: int,
    multiplier_seed: int,
    multiplier_draws: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    source_observed = attach_observation_process(
        source,
        build_observation_profile(
            observation_parent, parent_source, scenario, "discovery"
        ),
        source_observation_seed,
    )
    target_observed = attach_observation_process(
        target,
        build_observation_profile(
            observation_parent, parent_source, scenario, "test"
        ),
        target_observation_seed,
    )
    model = {
        **stage4["model"],
        "crossfit_folds": int(stage4["operating"]["crossfit_folds"]),
    }
    parent = evaluate_history_standardized_gate(
        source_observed,
        target_observed,
        model,
        HSOMTThresholds(**stage4["qualification"]),
        int(multiplier_draws),
        int(multiplier_seed),
        bool(scenario["history_sufficiency_qualified"]),
    )
    parent_components = parent["component_results"].loc[
        parent["component_results"]["method"].eq(PARENT_SOURCE_METHOD)
    ]
    components = build_iut_component_results(
        parent_components,
        coverage=float(stage4b["equivalence"]["component_coverage"]),
        parent_method=PARENT_SOURCE_METHOD,
        new_method=PRIMARY_SOURCE_METHOD,
        expected_critical_value=float(stage4b["equivalence"]["critical_value"]),
    ).merge(parent["diagnostics"], on=["component", "channel"], validate="one_to_one")
    parent_decision = parent["decisions"].set_index("method").loc[
        PARENT_SOURCE_METHOD
    ].to_dict()
    parent_decision["method"] = PARENT_SOURCE_METHOD
    decision = classify_iut_gate(
        parent_decision,
        components,
        qualification=stage4["qualification"],
        coverage=float(stage4b["equivalence"]["component_coverage"]),
        parent_method=PARENT_SOURCE_METHOD,
        new_method=PRIMARY_SOURCE_METHOD,
    )
    return decision, components


def _pool_for_selection(source: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    output = pd.concat([source, target], ignore_index=True)
    output["id"] = np.arange(len(output), dtype=int)
    return output


def _role_core_complete(
    feature_map: dict[int, list[str]], config: dict[str, Any]
) -> tuple[bool, str]:
    missing: list[str] = []
    for stage_text, required in config["role_interface"][
        "required_adjustment_features"
    ].items():
        stage = int(stage_text)
        absent = sorted(set(map(str, required)).difference(feature_map[stage]))
        missing.extend(f"t{stage}:{name}" for name in absent)
    return not missing, "|".join(missing)


def _precision_role(records: pd.DataFrame, variable: str) -> tuple[bool, str]:
    row = records.loc[
        records["decision_time"].eq(0) & records["variable"].eq(variable)
    ]
    if len(row) != 1:
        raise AssertionError("precision-role record is not unique")
    role = str(row.iloc[0]["role"])
    return role in {"C", "S", "abstain"}, role


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        block,
        stage2,
        stage1,
        role_config,
        oracle_roles_records,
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
        truth,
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

    def simulate(n: int, offset: str) -> pd.DataFrame:
        return simulate_v2_factorial_role_dgp(
            n,
            base_seed + int(offsets[offset]),
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
        )

    selection_source = simulate(selection_n, "selection_source")
    selection_target = simulate(selection_n, "selection_target")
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
    oracle_roles = pd.DataFrame(oracle_roles_records)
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
        simulate(estimation_n, "estimation_source"), include_precision_s
    )
    estimation_target = apply_precision_role(
        simulate(estimation_n, "estimation_target"), include_precision_s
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
    estimate_row = {
        **common,
        "target": str(config["inference"]["target"]),
        "truth": float(truth),
        **inference,
        "error": estimate - float(truth),
        "naive_coverage_95": bool(
            float(inference["naive_ci_lower"]) <= float(truth)
            <= float(inference["naive_ci_upper"])
        ),
        "refit_coverage_95": bool(
            float(inference["refit_ci_lower"]) <= float(truth)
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
        **nuisance_summary,
    }
    source_rows = [
        {**common, **source_decision}
    ]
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


def summarize_estimates(estimates: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    iterator = estimates.groupby(groups, sort=True) if groups else [((), estimates)]
    for keys, frame in iterator:
        if groups and not isinstance(keys, tuple):
            keys = (keys,)
        prefix = dict(zip(groups, keys)) if groups else {}
        empirical_sd = float(frame["estimate"].std(ddof=1)) if len(frame) > 1 else np.nan
        mean_refit_se = float(frame["refit_se"].mean())
        mean_naive_se = float(frame["naive_se"].mean())
        rows.append(
            {
                **prefix,
                "truth": float(frame["truth"].iloc[0]) if frame["truth"].nunique() == 1 else np.nan,
                "mean_estimate": float(frame["estimate"].mean()),
                "bias": float(frame["error"].mean()),
                "empirical_sd": empirical_sd,
                "rmse": float(np.sqrt(np.mean(np.square(frame["error"])))),
                "mean_naive_se": mean_naive_se,
                "mean_refit_se": mean_refit_se,
                "empirical_sd_to_mean_refit_se": empirical_sd / mean_refit_se
                if mean_refit_se > 0 and np.isfinite(empirical_sd)
                else np.nan,
                "refit_to_naive_se_ratio": mean_refit_se / mean_naive_se
                if mean_naive_se > 0
                else np.nan,
                "naive_coverage_95": float(frame["naive_coverage_95"].mean()),
                "refit_coverage_95": float(frame["refit_coverage_95"].mean()),
                "coverage_gain": float(
                    frame["refit_coverage_95"].mean()
                    - frame["naive_coverage_95"].mean()
                ),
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


def _history_violations(components: pd.DataFrame) -> tuple[int, int]:
    temporal = 0
    outcome = 0
    for row in components.itertuples(index=False):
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
        temporal += int(bool(features.intersection(forbidden)))
        outcome += int(bool(features.intersection({"Y", "outcome_probability"})))
    return temporal, outcome


def build_integrity(
    frames: dict[str, pd.DataFrame],
    task_count: int,
    delete_groups: int,
    design_checks: dict[str, bool],
) -> dict[str, Any]:
    estimates = frames["estimates"]
    selection = frames["selection"]
    components = frames["source_components"]
    temporal, source_outcome = _history_violations(components)
    expected_refits = int(
        (delete_groups * (1 + selection["final_source_borrowing"].astype(int))).sum()
    )
    estimate_numeric = estimates[
        [
            "estimate",
            "truth",
            "error",
            "naive_se",
            "refit_se",
            "target_delete_group_variance",
            "source_delete_group_variance",
        ]
    ].to_numpy(dtype=float)
    component_numeric = components[
        [
            "estimate",
            "standard_error",
            "max_adjusted_p_value",
            "target_history_overlap_fraction",
            "source_weight_ess_fraction",
            "maximum_weighted_absolute_smd",
        ]
    ].to_numpy(dtype=float)
    keys = ["cell_id", "source_scenario", "replication"]
    integrity: dict[str, Any] = {
        "design_checks": design_checks,
        "design_checks_all": bool(all(design_checks.values())),
        "expected_tasks": int(task_count),
        "observed_estimate_rows": int(len(estimates)),
        "observed_selection_rows": int(len(selection)),
        "expected_source_component_rows": int(task_count * 6),
        "observed_source_component_rows": int(len(components)),
        "expected_role_assignment_rows": int(task_count * 21),
        "observed_role_assignment_rows": int(len(frames["role_assignments"])),
        "expected_nuisance_diagnostic_rows": int(task_count * 6),
        "observed_nuisance_diagnostic_rows": int(len(frames["nuisance_diagnostics"])),
        "expected_full_fit_rows": int(task_count * 3),
        "observed_full_fit_rows": int(len(frames["fit_diagnostics"])),
        "expected_refit_rows": expected_refits,
        "observed_refit_rows": int(len(frames["refits"])),
        "duplicate_estimate_keys": int(estimates.duplicated(keys).sum()),
        "duplicate_selection_keys": int(selection.duplicated(keys).sum()),
        "duplicate_component_keys": int(
            components.duplicated(keys + ["component"]).sum()
        ),
        "duplicate_role_keys": int(
            frames["role_assignments"].duplicated(
                keys + ["decision_time", "variable"]
            ).sum()
        ),
        "nonfinite_estimate_values": int((~np.isfinite(estimate_numeric)).sum()),
        "nonfinite_source_values": int((~np.isfinite(component_numeric)).sum()),
        "source_history_only_violations": int(temporal),
        "source_outcome_access_violations": int(source_outcome),
        "role_history_only_violations": int(
            selection["role_history_only_violations"].sum()
        ),
        "estimation_outcome_access_violations": int(
            frames["integrity"]["estimation_outcome_access_violations"].sum()
        ),
        "source_model_nonconvergence": int(
            (~frames["integrity"]["source_models_converged"].astype(bool)).sum()
            + (~frames["integrity"]["source_response_models_converged"].astype(bool)).sum()
        ),
        "role_integrity_failures": int(
            (~frames["integrity"]["role_integrity_pass"].astype(bool)).sum()
        ),
        "effect_model_nonconvergence": int(
            (~frames["integrity"]["effect_models_converged"].astype(bool)).sum()
        ),
        "incomplete_pipeline_flags": int(
            (~selection["complete_pipeline_rerun"].astype(bool)).sum()
        ),
        "source_borrowing_rule_violations": int(
            np.not_equal(
                selection["final_source_borrowing"].astype(bool).to_numpy(),
                (
                    selection["source_gate_state"].eq("PASS")
                    & selection["role_core_complete"].astype(bool)
                ).to_numpy(),
            ).sum()
        ),
        "selection_estimation_seed_collisions": int(
            (
                selection["selection_source_seed"].eq(selection["estimation_source_seed"])
                | selection["selection_source_seed"].eq(selection["estimation_target_seed"])
                | selection["selection_target_seed"].eq(selection["estimation_source_seed"])
                | selection["selection_target_seed"].eq(selection["estimation_target_seed"])
            ).sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    integrity["integrity_pass"] = bool(
        integrity["design_checks_all"]
        and integrity["observed_estimate_rows"] == task_count
        and integrity["observed_selection_rows"] == task_count
        and integrity["observed_source_component_rows"]
        == integrity["expected_source_component_rows"]
        and integrity["observed_role_assignment_rows"]
        == integrity["expected_role_assignment_rows"]
        and integrity["observed_nuisance_diagnostic_rows"]
        == integrity["expected_nuisance_diagnostic_rows"]
        and integrity["observed_full_fit_rows"] == integrity["expected_full_fit_rows"]
        and integrity["observed_refit_rows"] == integrity["expected_refit_rows"]
        and all(
            integrity[name] == 0
            for name in [
                "duplicate_estimate_keys",
                "duplicate_selection_keys",
                "duplicate_component_keys",
                "duplicate_role_keys",
                "nonfinite_estimate_values",
                "nonfinite_source_values",
                "source_history_only_violations",
                "source_outcome_access_violations",
                "role_history_only_violations",
                "estimation_outcome_access_violations",
                "source_model_nonconvergence",
                "role_integrity_failures",
                "effect_model_nonconvergence",
                "incomplete_pipeline_flags",
                "source_borrowing_rule_violations",
                "selection_estimation_seed_collisions",
            ]
        )
        and not integrity["patient_level_trajectories_persisted"]
    )
    return integrity


def build_gate(
    mode: str,
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    by_effect: pd.DataFrame,
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    pooled_refit = float(estimates["refit_coverage_95"].mean())
    pooled_naive = float(estimates["naive_coverage_95"].mean())
    metrics = {
        "pooled_refit_coverage": pooled_refit,
        "pooled_naive_coverage": pooled_naive,
        "pooled_coverage_gain": pooled_refit - pooled_naive,
        "role_core_complete_rate": float(selection["role_core_complete"].mean()),
        "stable_pass_rate": float(
            selection.loc[
                selection["source_scenario"].eq("s0_stable"), "source_gate_state"
            ].eq("PASS").mean()
        ),
        "rate_moderate_fail_rate": float(
            selection.loc[
                selection["source_scenario"].eq("s3_rate_moderate"),
                "source_gate_state",
            ].eq("FAIL").mean()
        ),
        "rate_moderate_unsafe_pass_rate": float(
            selection.loc[
                selection["source_scenario"].eq("s3_rate_moderate"),
                "source_gate_state",
            ].eq("PASS").mean()
        ),
        "minimum_effect_cell_coverage": float(by_effect["refit_coverage_95"].min()),
        "minimum_effect_cell_sd_se_ratio": float(
            by_effect["empirical_sd_to_mean_refit_se"].min()
        ),
        "maximum_effect_cell_sd_se_ratio": float(
            by_effect["empirical_sd_to_mean_refit_se"].max()
        ),
        "mean_refit_to_naive_se_ratio": float(
            estimates["refit_se"].mean() / estimates["naive_se"].mean()
        ),
    }
    if mode == "smoke":
        return {
            "stage": "V3_Stage_5A_Honest_Refit_Inference",
            "mode": mode,
            "scientific_interpretation_allowed": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "architecture_execution_open": bool(integrity["integrity_pass"]),
            "architecture_reachability_pass": False,
            "v3_d7_pass": False,
            "clinical_effect_open": False,
            "external_validation_open": False,
            "policy_open": False,
            "metrics": metrics,
        }
    gate = config["architecture_gates"]
    checks = {
        "integrity": bool(integrity["integrity_pass"]),
        "role_core": metrics["role_core_complete_rate"]
        >= float(gate["minimum_role_core_complete_rate"]),
        "stable_source_pass": metrics["stable_pass_rate"]
        >= float(gate["minimum_stable_pass_rate"]),
        "rate_source_fail": metrics["rate_moderate_fail_rate"]
        >= float(gate["minimum_rate_moderate_fail_rate"]),
        "unsafe_source_pass": metrics["rate_moderate_unsafe_pass_rate"]
        <= float(gate["maximum_rate_moderate_unsafe_pass_rate"]),
        "pooled_coverage": metrics["pooled_refit_coverage"]
        >= float(gate["minimum_pooled_coverage"]),
        "coverage_gain": metrics["pooled_coverage_gain"]
        >= float(gate["minimum_pooled_coverage_gain_vs_naive"]),
        "cell_coverage": metrics["minimum_effect_cell_coverage"]
        >= float(gate["minimum_each_effect_cell_coverage"]),
        "sd_se_lower": metrics["minimum_effect_cell_sd_se_ratio"]
        >= float(gate["minimum_empirical_sd_to_mean_se_ratio"]),
        "sd_se_upper": metrics["maximum_effect_cell_sd_se_ratio"]
        <= float(gate["maximum_empirical_sd_to_mean_se_ratio"]),
        "se_inflation_mechanism": metrics["mean_refit_to_naive_se_ratio"]
        >= float(gate["minimum_mean_se_ratio_vs_naive"]),
    }
    passed = bool(all(checks.values()))
    return {
        "stage": "V3_Stage_5A_Honest_Refit_Inference",
        "mode": mode,
        "scientific_interpretation_allowed": True,
        "checks": checks,
        "metrics": metrics,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "architecture_reachability_pass": passed,
        "stage5b_independent_development_open": passed,
        "v3_d7_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage5a_honest_refit_inference_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "architecture"], default="smoke")
    args = parser.parse_args()
    started = time.time()
    config = load_unique_json(args.config)
    stage2 = load_unique_json(config["stage2_config"])
    stage1 = load_unique_json(config["stage1_config"])
    role_config = load_unique_json(config["role_threshold_config"])
    base_dgp = load_unique_json(config["base_dgp_config"])
    stage4 = load_unique_json(config["stage4_config"])
    stage4b = load_unique_json(config["stage4b_config"])
    parent_source = load_unique_json(stage4["parent_v2_1_config"])
    observation_parent = load_unique_json(parent_source["parent_observation_config"])
    block = config["blocks"][args.mode]
    design_checks = validate_design(config, args.mode, stage2, stage4, stage4b)
    oracle_roles = pd.read_csv(project_path(config["oracle_roles_path"]))
    truth_frame = pd.read_csv(project_path(config["truth_path"]))
    truth_frame = truth_frame.loc[
        truth_frame["target"].eq(config["inference"]["target"])
    ].set_index("cell_id")
    if set(truth_frame.index) != {str(cell["cell_id"]) for cell in stage2["cells"]}:
        raise AssertionError("Stage-5A truth does not cover exactly four effect cells")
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
            float(truth_frame.loc[str(cell["cell_id"]), "truth"]),
        )
        for cell_index, cell in enumerate(stage2["cells"])
        for scenario_index, scenario in enumerate(scenarios)
        for replication in range(int(block["replications"]))
    ]
    print(
        f"stage5a mode={args.mode} tasks={len(tasks)} n={block['estimation_n_per_source']} "
        f"groups={block['delete_groups']} workers={config['execution']['workers']}",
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
            if completed % max(1, len(tasks) // 8) == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    keys = ["cell_id", "source_scenario", "replication"]
    sort_map = {
        "estimates": keys,
        "selection": keys,
        "source_decisions": keys,
        "source_components": keys + ["component"],
        "role_assignments": keys + ["decision_time", "variable"],
        "nonlinear_diagnostics": keys + ["channel", "decision_time"],
        "nuisance_diagnostics": keys + ["method", "fold"],
        "refits": keys + ["deleted_source", "deleted_group"],
        "fit_diagnostics": keys + ["fold"],
        "integrity": keys,
    }
    for name, columns in sort_map.items():
        frames[name] = frames[name].sort_values(columns).reset_index(drop=True)
    by_cell_source = summarize_estimates(
        frames["estimates"], ["cell_id", "source_scenario"]
    )
    by_effect = summarize_estimates(frames["estimates"], ["cell_id"])
    selection_summary = (
        frames["selection"]
        .groupby("source_scenario", as_index=False)
        .agg(
            pass_rate=("source_gate_state", lambda x: float(x.eq("PASS").mean())),
            uncertain_rate=(
                "source_gate_state", lambda x: float(x.eq("UNCERTAIN").mean())
            ),
            fail_rate=("source_gate_state", lambda x: float(x.eq("FAIL").mean())),
            borrowing_rate=("final_source_borrowing", "mean"),
            role_core_complete_rate=("role_core_complete", "mean"),
            shared_nuisance_rate=(
                "selected_nuisance",
                lambda x: float(x.eq("factorized_shared_action").mean()),
            ),
            mean_role_macro_f1=("role_macro_f1", "mean"),
            replications=("replication", "size"),
        )
    )
    integrity = build_integrity(
        frames, len(tasks), int(block["delete_groups"]), design_checks
    )
    gate = build_gate(
        args.mode,
        frames["estimates"],
        frames["selection"],
        by_effect,
        integrity,
        config,
    )

    output = project_path(config["output_directory"]) / args.mode
    output.mkdir(parents=True, exist_ok=True)
    filenames = {
        "estimates": "v3_stage5a_estimates.csv",
        "selection": "v3_stage5a_selection.csv",
        "source_decisions": "v3_stage5a_source_decisions.csv",
        "source_components": "v3_stage5a_source_components.csv",
        "role_assignments": "v3_stage5a_role_assignments.csv",
        "nonlinear_diagnostics": "v3_stage5a_nonlinear_diagnostics.csv",
        "nuisance_diagnostics": "v3_stage5a_nuisance_diagnostics.csv",
        "refits": "v3_stage5a_refits.csv",
        "fit_diagnostics": "v3_stage5a_fit_diagnostics.csv",
        "integrity": "v3_stage5a_integrity_by_replication.csv",
    }
    for name, filename in filenames.items():
        frames[name].to_csv(output / filename, index=False)
    by_cell_source.to_csv(output / "v3_stage5a_performance_by_cell_source.csv", index=False)
    by_effect.to_csv(output / "v3_stage5a_performance_by_effect_cell.csv", index=False)
    selection_summary.to_csv(output / "v3_stage5a_selection_summary.csv", index=False)
    (output / "v3_stage5a_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "v3_stage5a_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        project_path(args.config),
        project_path(config["contract"]),
        project_path(config["literature_audit"]),
        project_path(config["stage2_config"]),
        project_path(config["stage2l_config"]),
        project_path(config["stage1_config"]),
        project_path(config["stage4_config"]),
        project_path(config["stage4b_config"]),
        project_path(config["truth_path"]),
        project_path(config["oracle_roles_path"]),
        PROJECT_ROOT / "scripts/run_v3_stage5a_honest_refit_inference.py",
        PROJECT_ROOT / "src/estimation/v3_honest_refit_inference.py",
        PROJECT_ROOT / "src/simulation/v3_whole_pipeline_dgp.py",
        PROJECT_ROOT / "src/estimation/v3_factorized_gformula.py",
        PROJECT_ROOT / "src/qualification/v3_history_standardized_gate.py",
        PROJECT_ROOT / "src/qualification/v3_iut_equivalence_gate.py",
        PROJECT_ROOT / "src/roles/v3_protected_role_learner.py",
        PROJECT_ROOT / "src/roles/v3_maxcal_role_learner.py",
    ]
    output_paths = sorted(
        path
        for path in output.iterdir()
        if path.is_file() and path.name != "run_manifest.json"
    )
    packages = {}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    manifest = {
        "stage": "V3_Stage_5A_Honest_Refit_Inference",
        "mode": args.mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "tasks": len(tasks),
        "workers": int(config["execution"]["workers"]),
        "thread_environment": {
            variable: os.environ.get(variable)
            for variable in config["execution"]["thread_environment"]
        },
        "patient_level_trajectories_persisted": False,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in output_paths
        },
        "gate": gate,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)
    print(f"elapsed_seconds={time.time() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()

