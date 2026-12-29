#!/usr/bin/env python3
"""Run the frozen Stage-5D.5 outer-honest HN-TEG inference reachability."""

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
from scipy.stats import t
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from scripts import run_v3_stage5d4_hnteg_dual_sentinel as parent  # noqa: E402
from src.estimation.v3_history_necessity_target_equivalence import (  # noqa: E402
    ANCHOR,
    HISTORY,
    practical_non_equivalence_evidence,
    select_history_endpoint,
)
from src.estimation.v3_history_retentive_sequential_score import (  # noqa: E402
    crossfit_behavior_matrix,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import (  # noqa: E402
    crossfit_q_architecture_components,
    plugin_contrast,
)
from src.estimation.v3_hnteg_selected_refit_inference import (  # noqa: E402
    selected_q_delete_group_refit,
)
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    balanced_group_assignments,
)


ENDPOINTS = parent.ENDPOINTS
SHARED_ENDPOINT = parent.SHARED_ENDPOINT
LATENT_ENDPOINT = parent.LATENT_ENDPOINT
TARGET = parent.TARGET
ARCHITECTURES = [ANCHOR, HISTORY]
ORACLE_COLUMNS = parent.ORACLE_COLUMNS


def seed_envelope(config: dict[str, Any], block: dict[str, Any]) -> tuple[int, int]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    stride = config["seed_stride"]
    offsets = config["seed_offsets"]
    internal_refit = (
        int(offsets["estimation_q_fit"])
        + 100000
        + 1000 * (int(block["delete_groups"]) - 1)
    )
    return (
        int(block["random_seed"]),
        int(block["random_seed"])
        + (len(ENDPOINTS) - 1) * int(stride["endpoint"])
        + (cells - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(max(map(int, offsets.values())), internal_refit),
    )


def _manifest_hashes_match(manifest: dict[str, Any], field: str) -> bool:
    return all(
        util.resolved(relative).is_file()
        and util.sha256(util.resolved(relative)) == expected
        for relative, expected in manifest[field].items()
    )


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_config: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    parent_manifest: dict[str, Any],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    truth_shared: pd.DataFrame,
    truth_latent: pd.DataFrame,
) -> dict[str, bool]:
    block = config["blocks"][mode]
    envelopes = {
        name: seed_envelope(config, value)
        for name, value in config["blocks"].items()
    }
    parent_envelopes = {
        name: parent.seed_envelope(parent_config, value)
        for name, value in parent_config["blocks"].items()
    }
    shared_truth = truth_shared.loc[
        truth_shared["structure"].eq(SHARED_ENDPOINT)
        & truth_shared["target"].eq(TARGET)
    ]
    latent_truth = truth_latent.loc[
        truth_latent["source_scenario"].eq(LATENT_ENDPOINT)
        & truth_latent["target"].eq(TARGET)
    ]
    false_gates = (
        "formal_coverage_contract_open",
        "stage5d_inference_open",
        "v3_d10_full_pass",
        "integrated_confirmation_open",
        "clinical_effect_open",
        "external_validation_open",
        "policy_open",
    )
    checks = {
        "parent_point_pass": bool(parent_gate["hnteg_dual_sentinel_pass"]),
        "parent_integrity_pass": bool(parent_gate["integrity_pass"]),
        "parent_audit_pass": bool(parent_audit["audit_pass"]),
        "parent_gate_agreement": bool(parent_audit["gate_agreement"]),
        "parent_source_hashes": _manifest_hashes_match(
            parent_manifest, "source_sha256"
        ),
        "parent_output_hashes": _manifest_hashes_match(
            parent_manifest, "output_sha256"
        ),
        "endpoints_exact": config["endpoints"] == ENDPOINTS,
        "architectures_exact": config["architectures"] == ARCHITECTURES,
        "target_exact": config["target"] == TARGET,
        "factorized_frozen": config["factorized"] == parent_config["factorized"],
        "target_shift_frozen": config["target_shift"]
        == parent_config["target_shift"],
        "three_fold_crossfit": int(config["crossfit_folds"]) == 3,
        "four_cells": len(stage2["cells"]) == 4,
        "shared_structure_exists": sum(
            row["name"] == SHARED_ENDPOINT for row in stage3["structures"]
        )
        == 1,
        "truth_complete": len(shared_truth) == 4
        and len(latent_truth) == 4
        and not shared_truth.duplicated("base_cell_id").any()
        and not latent_truth.duplicated("cell_id").any(),
        "smoke_budget": int(config["blocks"]["smoke"]["selection_n"]) == 600
        and int(config["blocks"]["smoke"]["estimation_n"]) == 600
        and int(config["blocks"]["smoke"]["replications"]) == 1
        and int(config["blocks"]["smoke"]["delete_groups"]) == 4
        and bool(config["blocks"]["smoke"]["anchor_cell_only"]),
        "reachability_budget": int(
            config["blocks"]["reachability"]["selection_n"]
        )
        == 2000
        and int(config["blocks"]["reachability"]["estimation_n"]) == 2000
        and int(config["blocks"]["reachability"]["replications"]) == 2
        and int(config["blocks"]["reachability"]["delete_groups"]) == 6
        and not bool(config["blocks"]["reachability"]["anchor_cell_only"]),
        "new_blocks_disjoint": util.disjoint(
            envelopes["smoke"], envelopes["reachability"]
        ),
        "new_seeds_after_parent": all(
            util.disjoint(new, old) and new[0] > old[1]
            for new in envelopes.values()
            for old in parent_envelopes.values()
        ),
        "seeds_uint32": max(value[1] for value in envelopes.values())
        <= 2**32 - 1,
        "outer_honest_rule": config["inference"]["selection_conditioning"]
        == "independent_outer_selection_fixed_in_estimation_refits",
        "target_only_finite_v": config["inference"]["finite_v_rule"]
        == "student_t_target_groups_minus_one",
        "all_downstream_closed": not any(bool(config[name]) for name in false_gates),
        "reachability_only": bool(config["reachability_only"]),
        "resource_wall_limit": int(
            config["execution"]["maximum_reachability_wall_minutes"]
        )
        == 20,
        "workers": int(config["execution"]["workers"]) == 4,
        "output_inside_project": util.resolved(
            config["output_directory"]
        ).is_relative_to(ROOT),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.5 design validation failed: {failed}")
    return checks


def leave_group_selection_stability(
    anchor_plugin: np.ndarray,
    history_plugin: np.ndarray,
    assignments: np.ndarray,
    delete_groups: np.ndarray,
    selector: dict[str, Any],
    target_shift_config: dict[str, Any],
) -> pd.DataFrame:
    """Recompute the target-shift decision without refitting; diagnostic only."""
    rows: list[dict[str, Any]] = []
    full_alpha = float(selector["selected_alpha"])
    for group_value in sorted(np.unique(delete_groups)):
        group = int(group_value)
        keep = delete_groups != group
        evidence, _ = practical_non_equivalence_evidence(
            np.asarray(anchor_plugin)[keep],
            np.asarray(history_plugin)[keep],
            np.asarray(assignments)[keep],
            float(target_shift_config["practical_margin"]),
            float(target_shift_config["one_sided_z"]),
        )
        departure = bool(
            evidence["history_non_equivalence_pass"]
            and selector["weight_brake_pass"]
            and selector["convergence_brake_pass"]
        )
        rows.append(
            {
                "deleted_selection_group": group,
                "remaining_selection_rows": int(keep.sum()),
                "mean_target_shift": float(evidence["mean_target_shift"]),
                "target_shift_standard_error": float(
                    evidence["target_shift_standard_error"]
                ),
                "target_shift_lower_bound": float(
                    evidence["target_shift_lower_bound"]
                ),
                "history_non_equivalence_pass": bool(
                    evidence["history_non_equivalence_pass"]
                ),
                "leave_group_selected_alpha": float(departure),
                "leave_group_selected_architecture": HISTORY if departure else ANCHOR,
                "matches_full_selection": bool(float(departure) == full_alpha),
                "used_as_variance_component": False,
                "selection_uses_truth": False,
                "selection_uses_oracle_u": False,
            }
        )
    return pd.DataFrame(rows)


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
        name: base_seed + int(value)
        for name, value in config["seed_offsets"].items()
    }
    selection = parent._simulate(
        endpoint,
        int(block["selection_n"]),
        seeds["selection_data"],
        base_dgp,
        cell,
        shared_structure,
        latent_scenario,
        treatment_policy_shift,
    )
    estimation = parent._simulate(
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
    selection_groups = balanced_group_assignments(
        len(selection), int(block["delete_groups"]), seeds["selection_delete_group"]
    )
    estimation_groups = balanced_group_assignments(
        len(estimation), int(block["delete_groups"]), seeds["estimation_delete_group"]
    )

    selection_endpoints, selection_q = crossfit_q_architecture_components(
        selection,
        selection_assignments,
        stage2["fixed_policy"],
        config["target_shift"]["deltas"],
        config["factorized"],
        seeds["selection_q_fit"],
    )
    behavior, behavior_rows = crossfit_behavior_matrix(
        selection,
        selection_assignments,
        config["target_shift"],
        seeds["behavior_fit"],
    )
    selection_converged = bool(
        selection_q["outcome_converged"].astype(bool).all()
        and behavior_rows["converged"].astype(bool).all()
    )
    selector, shift_rows = select_history_endpoint(
        selection,
        selection_assignments,
        selection_endpoints,
        behavior,
        stage2["fixed_policy"],
        config["target_shift"],
        selection_converged,
    )
    selected_architecture = (
        HISTORY if float(selector["selected_alpha"]) == 1.0 else ANCHOR
    )
    stability = leave_group_selection_stability(
        plugin_contrast(selection_endpoints[ANCHOR], config["target_shift"]["deltas"]),
        plugin_contrast(selection_endpoints[HISTORY], config["target_shift"]["deltas"]),
        selection_assignments,
        selection_groups,
        selector,
        config["target_shift"],
    )
    inference, refits, full_q, full_values = selected_q_delete_group_refit(
        estimation,
        estimation_assignments,
        estimation_groups,
        selected_architecture,
        stage2["fixed_policy"],
        config["target_shift"]["deltas"],
        config["factorized"],
        seeds["estimation_q_fit"],
        float(config["inference"]["alpha"]),
        float(config["inference"]["normal_critical_value"]),
    )
    common = {
        "endpoint": endpoint,
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "selection_n": int(block["selection_n"]),
        "estimation_n": int(block["estimation_n"]),
        "delete_groups": int(block["delete_groups"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        **{f"{name}_seed": int(value) for name, value in seeds.items()},
        "target": TARGET,
    }
    estimate = float(inference["estimate"])
    inference_row = {
        **common,
        "truth": float(truth),
        "error": estimate - float(truth),
        "selected_alpha": float(selector["selected_alpha"]),
        "selection_reason": str(selector["selection_reason"]),
        "mean_target_shift": float(selector["mean_target_shift"]),
        "target_shift_lower_bound": float(selector["target_shift_lower_bound"]),
        **inference,
        "naive_covered": bool(
            float(inference["naive_ci_lower"])
            <= float(truth)
            <= float(inference["naive_ci_upper"])
        ),
        "refit_normal_covered": bool(
            float(inference["refit_ci_lower"])
            <= float(truth)
            <= float(inference["refit_ci_upper"])
        ),
        "finite_v_covered": bool(
            float(inference["finite_v_ci_lower"])
            <= float(truth)
            <= float(inference["finite_v_ci_upper"])
        ),
        "finite_v_width": float(
            inference["finite_v_ci_upper"] - inference["finite_v_ci_lower"]
        ),
        "refit_normal_width": float(
            inference["refit_ci_upper"] - inference["refit_ci_lower"]
        ),
        "coverage_interpretation": "descriptive_only",
    }
    delete_values = refits.sort_values("deleted_group")["estimate"].to_numpy()
    manual_variance = float(
        (len(delete_values) - 1.0)
        / len(delete_values)
        * np.sum(np.square(delete_values - np.mean(delete_values)))
    )
    manual_df = float(len(delete_values) - 1)
    manual_critical = float(
        t.ppf(1.0 - float(config["inference"]["alpha"]) / 2.0, manual_df)
    )
    manual_se = float(np.sqrt(manual_variance))
    finite_fields = [
        "estimate",
        "naive_se",
        "naive_ci_lower",
        "naive_ci_upper",
        "refit_se",
        "refit_ci_lower",
        "refit_ci_upper",
        "finite_v_ci_lower",
        "finite_v_ci_upper",
        "finite_v_critical_value",
    ]
    task_integrity = {
        **common,
        "selected_architecture": selected_architecture,
        "selection_q_rows": int(len(selection_q)),
        "behavior_rows": int(len(behavior_rows)),
        "shift_rows": int(len(shift_rows)),
        "stability_rows": int(len(stability)),
        "full_q_rows": int(len(full_q)),
        "refit_rows": int(len(refits)),
        "selection_estimation_seed_overlap": int(
            len(seeds.values()) != len(set(seeds.values()))
        ),
        "oracle_columns_after_drop": int(
            len(set(ORACLE_COLUMNS).intersection(selection.columns))
            + len(set(ORACLE_COLUMNS).intersection(estimation.columns))
        ),
        "selection_q_nonconvergence": int(
            (~selection_q["outcome_converged"].astype(bool)).sum()
        ),
        "behavior_nonconvergence": int(
            (~behavior_rows["converged"].astype(bool)).sum()
        ),
        "full_q_nonconvergence": int(
            (~full_q["outcome_converged"].astype(bool)).sum()
        ),
        "refit_q_nonconvergence": int(refits["nonconverged_outcome_fits"].sum()),
        "history_or_future_violations": int(
            (~behavior_rows["history_only"].astype(bool)).sum()
            + behavior_rows["contains_treatment_induced_k"].astype(bool).sum()
            + selection_q.loc[
                selection_q["architecture"].eq(HISTORY), "observed_history_retained"
            ].astype(bool).eq(False).sum()
            + (
                0
                if selected_architecture == ANCHOR
                else (~full_q["observed_history_retained"].astype(bool)).sum()
            )
            + int(refits["history_retention_violations"].sum())
        ),
        "oracle_u_use": int(selection_q["oracle_u_used"].astype(bool).sum())
        + int(full_q["oracle_u_used"].astype(bool).sum())
        + int(refits["oracle_u_use_violations"].sum())
        + int(bool(selector["selection_uses_oracle_u"])),
        "truth_or_architecture_selection": int(
            bool(selector["selection_uses_truth"])
            or bool(selector["selection_uses_dgp_structure_label"])
            or stability["selection_uses_truth"].astype(bool).any()
            or stability["selection_uses_oracle_u"].astype(bool).any()
        ),
        "effect_evaluation_outcome_access": int(
            selection_q["effect_evaluation_outcome_columns_read"].sum()
            + full_q["evaluation_outcome_columns_read"].sum()
            + refits["effect_evaluation_outcome_columns_read"].sum()
        ),
        "support_failure": int(not bool(selector["weight_brake_pass"])),
        "nonbinary_alpha": int(float(selector["selected_alpha"]) not in (0.0, 1.0)),
        "refit_architecture_mismatch": int(
            (~refits["selected_architecture"].eq(selected_architecture)).sum()
        ),
        "refit_selection_reruns": int(
            refits["selection_rerun_on_estimation"].astype(bool).sum()
        ),
        "refit_architecture_not_fixed": int(
            (~refits["architecture_fixed_from_independent_selection"].astype(bool)).sum()
        ),
        "nonunique_refit_seeds": int(
            refits["refit_seed"].nunique() != int(block["delete_groups"])
        ),
        "incomplete_refit_folds": int(
            (~refits["q_fold_fits"].eq(int(config["crossfit_folds"]))).sum()
        ),
        "point_endpoint_identity_error": float(
            abs(estimate - float(np.mean(full_values)))
        ),
        "delete_variance_formula_error": float(
            abs(float(inference["target_delete_group_variance"]) - manual_variance)
        ),
        "refit_se_formula_error": float(
            abs(float(inference["refit_se"]) - manual_se)
        ),
        "finite_v_df_formula_error": float(
            abs(float(inference["finite_v_effective_df"]) - manual_df)
        ),
        "finite_v_critical_formula_error": float(
            abs(float(inference["finite_v_critical_value"]) - manual_critical)
        ),
        "finite_v_lower_formula_error": float(
            abs(
                float(inference["finite_v_ci_lower"])
                - (estimate - manual_critical * manual_se)
            )
        ),
        "finite_v_upper_formula_error": float(
            abs(
                float(inference["finite_v_ci_upper"])
                - (estimate + manual_critical * manual_se)
            )
        ),
        "nonfinite_inference_values": int(
            np.sum(~np.isfinite([float(inference[name]) for name in finite_fields]))
        ),
        "nonpositive_refit_se": int(float(inference["refit_se"]) <= 0.0),
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    selector_row = {
        **common,
        **selector,
        "selected_architecture": selected_architecture,
    }
    return {
        "inference": [inference_row],
        "selectors": [selector_row],
        "selection_q_diagnostics": [
            {**common, **row} for row in selection_q.to_dict(orient="records")
        ],
        "behavior_diagnostics": [
            {**common, **row} for row in behavior_rows.to_dict(orient="records")
        ],
        "shift_diagnostics": [
            {**common, **row} for row in shift_rows.to_dict(orient="records")
        ],
        "selection_stability": [
            {**common, **row} for row in stability.to_dict(orient="records")
        ],
        "full_q_diagnostics": [
            {**common, **row} for row in full_q.to_dict(orient="records")
        ],
        "estimation_refits": [
            {**common, **row} for row in refits.to_dict(orient="records")
        ],
        "task_integrity": [task_integrity],
    }


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def summarize_inference(inference: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (endpoint, cell_id), frame in inference.groupby(
        ["endpoint", "cell_id"], sort=True
    ):
        rows.append(
            {
                "endpoint": endpoint,
                "cell_id": cell_id,
                "tasks": int(len(frame)),
                "history_selection_rate": float(
                    frame["selected_architecture"].eq(HISTORY).mean()
                ),
                "mean_estimate": float(frame["estimate"].mean()),
                "truth": float(frame["truth"].iloc[0]),
                "bias": float(frame["error"].mean()),
                "empirical_sd": float(frame["estimate"].std(ddof=1))
                if len(frame) > 1
                else np.nan,
                "mean_refit_se": float(frame["refit_se"].mean()),
                "naive_coverage": float(frame["naive_covered"].astype(bool).mean()),
                "refit_normal_coverage": float(
                    frame["refit_normal_covered"].astype(bool).mean()
                ),
                "finite_v_coverage": float(
                    frame["finite_v_covered"].astype(bool).mean()
                ),
                "mean_refit_normal_width": float(frame["refit_normal_width"].mean()),
                "mean_finite_v_width": float(frame["finite_v_width"].mean()),
                "interpretation": "descriptive_only_insufficient_replications",
            }
        )
    return pd.DataFrame(rows)


def summarize_stability(stability: pd.DataFrame) -> pd.DataFrame:
    return (
        stability.groupby("endpoint", sort=True)
        .agg(
            leave_group_decisions=("matches_full_selection", "size"),
            match_rate=("matches_full_selection", "mean"),
            history_selection_rate=("leave_group_selected_alpha", "mean"),
            minimum_lower_bound=("target_shift_lower_bound", "min"),
            maximum_lower_bound=("target_shift_lower_bound", "max"),
        )
        .reset_index()
    )


def build_integrity(
    config: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    elapsed: float,
) -> dict[str, Any]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    tasks = len(ENDPOINTS) * cells * int(block["replications"])
    groups = int(block["delete_groups"])
    task_keys = ["endpoint", "cell_id", "replication"]
    integrity = frames["task_integrity"]
    duplicate_specs = {
        "inference": task_keys,
        "selectors": task_keys,
        "selection_q_diagnostics": task_keys + ["architecture", "fold"],
        "behavior_diagnostics": task_keys + ["stage", "fold"],
        "shift_diagnostics": task_keys + ["row_type", "fold"],
        "selection_stability": task_keys + ["deleted_selection_group"],
        "full_q_diagnostics": task_keys + ["fold"],
        "estimation_refits": task_keys + ["deleted_group"],
        "task_integrity": task_keys,
    }
    duplicate_rows = {
        name: int(frames[name].duplicated(keys).sum())
        for name, keys in duplicate_specs.items()
    }
    formula_columns = [
        "delete_variance_formula_error",
        "refit_se_formula_error",
        "finite_v_df_formula_error",
        "finite_v_critical_formula_error",
        "finite_v_lower_formula_error",
        "finite_v_upper_formula_error",
    ]
    facts = {
        "expected_tasks": tasks,
        "observed_tasks": int(len(integrity)),
        "observed_inference_rows": int(len(frames["inference"])),
        "observed_selector_rows": int(len(frames["selectors"])),
        "observed_selection_q_rows": int(len(frames["selection_q_diagnostics"])),
        "observed_behavior_rows": int(len(frames["behavior_diagnostics"])),
        "observed_shift_rows": int(len(frames["shift_diagnostics"])),
        "observed_stability_rows": int(len(frames["selection_stability"])),
        "observed_full_q_rows": int(len(frames["full_q_diagnostics"])),
        "observed_refit_rows": int(len(frames["estimation_refits"])),
        "duplicate_rows": duplicate_rows,
        "nonconvergence": int(
            integrity[
                [
                    "selection_q_nonconvergence",
                    "behavior_nonconvergence",
                    "full_q_nonconvergence",
                    "refit_q_nonconvergence",
                ]
            ].sum().sum()
        ),
        "history_or_future_violations": int(
            integrity["history_or_future_violations"].sum()
        ),
        "oracle_u_use": int(integrity["oracle_u_use"].sum()),
        "truth_or_architecture_selection": int(
            integrity["truth_or_architecture_selection"].sum()
        ),
        "effect_evaluation_outcome_access": int(
            integrity["effect_evaluation_outcome_access"].sum()
        ),
        "selection_estimation_seed_overlap": int(
            integrity["selection_estimation_seed_overlap"].sum()
        ),
        "oracle_columns_after_drop": int(integrity["oracle_columns_after_drop"].sum()),
        "support_failures": int(integrity["support_failure"].sum()),
        "nonbinary_alpha": int(integrity["nonbinary_alpha"].sum()),
        "refit_architecture_mismatches": int(
            integrity["refit_architecture_mismatch"].sum()
        ),
        "refit_selection_reruns": int(integrity["refit_selection_reruns"].sum()),
        "refit_architecture_not_fixed": int(
            integrity["refit_architecture_not_fixed"].sum()
        ),
        "nonunique_refit_seeds": int(integrity["nonunique_refit_seeds"].sum()),
        "incomplete_refit_folds": int(integrity["incomplete_refit_folds"].sum()),
        "nonfinite_inference_values": int(
            integrity["nonfinite_inference_values"].sum()
        ),
        "nonpositive_refit_se": int(integrity["nonpositive_refit_se"].sum()),
        "maximum_endpoint_identity_error": float(
            integrity["point_endpoint_identity_error"].max()
        ),
        "maximum_formula_error": float(
            integrity[formula_columns].to_numpy(dtype=float).max()
        ),
        "patient_or_hidden_output": int(
            integrity[["patient_trajectory_written", "hidden_u_written"]]
            .astype(bool)
            .sum()
            .sum()
        ),
        "elapsed_seconds": float(elapsed),
    }
    threshold = config["integrity_thresholds"]
    checks = {
        "design": all(design_checks.values()),
        "task_count": facts["observed_tasks"] == tasks,
        "one_inference_and_selector_per_task": facts["observed_inference_rows"]
        == tasks
        and facts["observed_selector_rows"] == tasks,
        "selection_fit_counts": facts["observed_selection_q_rows"] == tasks * 6
        and facts["observed_behavior_rows"] == tasks * 9
        and facts["observed_shift_rows"] == tasks * 4,
        "refit_counts": facts["observed_stability_rows"] == tasks * groups
        and facts["observed_full_q_rows"] == tasks * 3
        and facts["observed_refit_rows"] == tasks * groups,
        "unique_keys": sum(duplicate_rows.values())
        <= int(threshold["maximum_duplicate_keys"]),
        "convergence": facts["nonconvergence"]
        <= int(threshold["maximum_nonconvergence"]),
        "history_only": facts["history_or_future_violations"]
        <= int(threshold["maximum_history_or_future_violations"]),
        "no_oracle": facts["oracle_u_use"]
        <= int(threshold["maximum_oracle_u_use"])
        and facts["oracle_columns_after_drop"] == 0,
        "truth_free_selection": facts["truth_or_architecture_selection"]
        <= int(threshold["maximum_truth_or_architecture_selection"]),
        "effect_outcome_blind": facts["effect_evaluation_outcome_access"]
        <= int(threshold["maximum_effect_evaluation_outcome_access"]),
        "cohorts_disjoint": facts["selection_estimation_seed_overlap"]
        <= int(threshold["maximum_selection_estimation_seed_overlap"]),
        "support": facts["support_failures"] == 0,
        "binary_selection": facts["nonbinary_alpha"] == 0,
        "architecture_fixed": facts["refit_architecture_mismatches"] == 0
        and facts["refit_selection_reruns"] == 0
        and facts["refit_architecture_not_fixed"] == 0,
        "fresh_refits": facts["nonunique_refit_seeds"] == 0
        and facts["incomplete_refit_folds"] == 0,
        "finite_positive_inference": facts["nonfinite_inference_values"]
        <= int(threshold["maximum_nonfinite"])
        and facts["nonpositive_refit_se"] == 0,
        "endpoint_identity": facts["maximum_endpoint_identity_error"]
        <= float(threshold["maximum_endpoint_identity_error"]),
        "formula_recalculation": facts["maximum_formula_error"]
        <= float(threshold["maximum_formula_error"]),
        "no_patient_or_hidden": facts["patient_or_hidden_output"] == 0,
        "wall_time": bool(block["anchor_cell_only"])
        or elapsed
        <= 60.0 * float(config["execution"]["maximum_reachability_wall_minutes"]),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "design_checks": design_checks,
        "facts": facts,
        "checks": checks,
        "integrity_pass": bool(all(checks.values())),
    }


def build_gate(
    config: dict[str, Any], mode: str, integrity: dict[str, Any]
) -> dict[str, Any]:
    implementation_pass = bool(integrity["integrity_pass"])
    return {
        "stage": "V3_Stage_5D5_HNTEG_Inference_Reachability",
        "mode": mode,
        "descriptive_coverage_only": True,
        "implementation_gate_pass": implementation_pass,
        "smoke_pass": bool(mode == "smoke" and implementation_pass),
        "reachability_pass": bool(mode == "reachability" and implementation_pass),
        "formal_coverage_contract_open": bool(
            mode == "reachability" and implementation_pass
        ),
        "stage5d_inference_open": False,
        "v3_d10_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "integrity_pass": implementation_pass,
        "checks": integrity["checks"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/v3_stage5d5_hnteg_inference_reachability_v1.json",
    )
    parser.add_argument("--mode", choices=["smoke", "reachability"], default="smoke")
    args = parser.parse_args()
    config_path = util.resolved(args.config)
    config = util.load_json(config_path)
    parent_config = util.load_json(config["parent_stage5d4_config"])
    parent_gate = util.load_json(config["parent_stage5d4_gate"])
    parent_audit = util.load_json(config["parent_stage5d4_audit"])
    parent_manifest = util.load_json(config["parent_stage5d4_manifest"])
    stage2 = util.load_json(config["stage2_config"])
    stage3 = util.load_json(config["stage3_config"])
    stage4 = util.load_json(config["stage4_config"])
    base_dgp = util.load_json(config["base_dgp_config"])
    source_parent = util.load_json(stage4["parent_v2_1_config"])
    truth_shared = pd.read_csv(util.resolved(config["stage3_truth"]))
    truth_latent = pd.read_csv(util.resolved(config["stage5c_truth"]))
    design_checks = validate_design(
        config,
        args.mode,
        parent_config,
        parent_gate,
        parent_audit,
        parent_manifest,
        stage2,
        stage3,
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
        "inference",
        "selectors",
        "selection_q_diagnostics",
        "behavior_diagnostics",
        "shift_diagnostics",
        "selection_stability",
        "full_q_diagnostics",
        "estimation_refits",
        "task_integrity",
    )
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.5 {args.mode}: {len(payloads)} outer-honest tasks, "
        f"G={block['delete_groups']}, workers={workers}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_replication, payload) for payload in payloads]
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            for name in names:
                outputs[name].extend(result[name])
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
        "architecture",
        "stage",
        "row_type",
        "fold",
        "deleted_selection_group",
        "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_stage5d5_{name}.csv", index=False)
    inference_summary = summarize_inference(frames["inference"])
    stability_summary = summarize_stability(frames["selection_stability"])
    integrity = build_integrity(config, block, frames, design_checks, elapsed)
    gate = build_gate(config, args.mode, integrity)
    inference_summary.to_csv(
        output_dir / "v3_stage5d5_inference_summary_descriptive.csv", index=False
    )
    stability_summary.to_csv(
        output_dir / "v3_stage5d5_selection_stability_summary.csv", index=False
    )
    (output_dir / "v3_stage5d5_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d5_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    source_paths = [
        config_path,
        util.resolved(config["contract"]),
        util.resolved(config["feasibility_audit"]),
        util.resolved(config["parent_stage5d4_config"]),
        Path(__file__).resolve(),
        ROOT / "src/estimation/v3_hnteg_selected_refit_inference.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
        util.resolved(config["stage3_truth"]),
        util.resolved(config["stage5c_truth"]),
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    manifest = {
        "stage": "V3_Stage_5D5_HNTEG_Inference_Reachability",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "workers": workers,
        "tasks": int(len(payloads)),
        "estimation_refits": int(len(frames["estimation_refits"])),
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
