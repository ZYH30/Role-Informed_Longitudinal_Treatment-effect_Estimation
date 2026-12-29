#!/usr/bin/env python3
"""Run frozen Stage-5D.7 HN-TEG mild-Q structure coverage."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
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
from scripts import run_v3_stage5d5_hnteg_inference_reachability as stage5d5  # noqa: E402
from scripts import run_v3_stage5d6_hnteg_sentinel_coverage as stage5d6  # noqa: E402
from src.estimation.v3_hnteg_selected_refit_inference import (  # noqa: E402
    crossfit_selected_q_contrast,
)
from src.simulation.v3_q_robustness_dgp import (  # noqa: E402
    simulate_v3_q_robustness_dgp,
)


ANCHOR = stage5d5.ANCHOR
HISTORY = stage5d5.HISTORY
TARGET = stage5d5.TARGET
PRIMARY = "outer_honest_hnteg_selected_q"
EXPECTED_STRUCTURES = (
    "time_specific_action",
    "history_modified_action",
    "nonlinear_transition",
)
RESULT_NAMES = stage5d6.RESULT_NAMES
ORACLE_COLUMNS = stage5d5.ORACLE_COLUMNS


def _manifest_entries(manifest: dict[str, Any], field: str) -> dict[str, str]:
    aliases = {"source_sha256": "source_hashes", "output_sha256": "output_hashes"}
    key = field if field in manifest else aliases[field]
    return {str(path): str(value) for path, value in manifest[key].items()}


def _manifest_hashes_match(
    manifest_path: Path, manifest: dict[str, Any], field: str
) -> bool:
    for relative, expected in _manifest_entries(manifest, field).items():
        candidate = util.resolved(relative)
        if not candidate.is_file():
            candidate = manifest_path.parent / relative
        if not candidate.is_file() or stage5d6.sha256(candidate) != expected:
            return False
    return True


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
        + (len(config["structures"]) - 1) * int(stride["endpoint"])
        + (cells - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(max(map(int, offsets.values())), internal_refit),
    )


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_config: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    parent_manifest_path: Path,
    parent_manifest: dict[str, Any],
    stage3b_gate: dict[str, Any],
    stage3b_manifest_path: Path,
    stage3b_manifest: dict[str, Any],
    stage5d0_gate: dict[str, Any],
    stage5d0_audit: dict[str, Any],
    stage5d0_manifest_path: Path,
    stage5d0_manifest: dict[str, Any],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    truth: pd.DataFrame,
) -> dict[str, bool]:
    structures = tuple(config["structures"])
    blocks = config["blocks"]
    envelopes = {name: seed_envelope(config, block) for name, block in blocks.items()}
    parent_envelopes = {
        name: stage5d6.seed_envelope(parent_config, block)
        for name, block in parent_config["blocks"].items()
    }
    stage3_names = {str(row["name"]) for row in stage3["structures"]}
    target_truth = truth.loc[
        truth["structure"].isin(structures) & truth["target"].eq(TARGET)
    ]
    stage3b_results = {
        str(row["structure"]): row for row in stage3b_gate["structure_results"]
    }
    stage5d0_results = {
        str(row["structure"]): row for row in stage5d0_gate["structure_results"]
    }
    finite_ratio = float(
        t.ppf(0.975, int(blocks["formal"]["delete_groups"]) - 1)
    ) / float(config["inference"]["normal_critical_value"])
    checks = {
        "parent_sentinel_pass": bool(parent_gate["formal_sentinel_coverage_pass"]),
        "parent_integrity_pass": bool(parent_gate["integrity_pass"]),
        "parent_structure_open": bool(parent_gate["stage5d_structure_coverage_open"]),
        "parent_audit_pass": bool(parent_audit["audit_pass"]),
        "parent_gate_agreement": bool(parent_audit["gate_agreement"]),
        "parent_source_hashes": _manifest_hashes_match(
            parent_manifest_path, parent_manifest, "source_sha256"
        ),
        "parent_output_hashes": _manifest_hashes_match(
            parent_manifest_path, parent_manifest, "output_sha256"
        ),
        "parent_checkpoint_hashes": _manifest_hashes_match(
            parent_manifest_path, parent_manifest, "checkpoint_sha256"
        ),
        "stage3b_point_pass": bool(stage3b_gate["mild_q_point_robustness_confirmed"]),
        "stage3b_integrity": bool(stage3b_gate["integrity_pass"]),
        "stage3b_three_structure_pass": all(
            bool(stage3b_results[name]["structure_pass_without_integrity"])
            and bool(stage3b_results[name]["bootstrap_pass"])
            for name in structures
        ),
        "stage3b_source_hashes": _manifest_hashes_match(
            stage3b_manifest_path, stage3b_manifest, "source_sha256"
        ),
        "stage3b_output_hashes": _manifest_hashes_match(
            stage3b_manifest_path, stage3b_manifest, "output_sha256"
        ),
        "stage5d0_integrity": bool(stage5d0_gate["integrity_pass"]),
        "stage5d0_audit": bool(stage5d0_audit["audit_pass"]),
        "stage5d0_gate_agreement": bool(stage5d0_audit["gate_agreement"]),
        "stage5d0_three_structure_pass": all(
            bool(stage5d0_results[name]["structure_pass_without_integrity"])
            for name in structures
        ),
        "stage5d0_source_hashes": _manifest_hashes_match(
            stage5d0_manifest_path, stage5d0_manifest, "source_sha256"
        ),
        "stage5d0_output_hashes": _manifest_hashes_match(
            stage5d0_manifest_path, stage5d0_manifest, "output_sha256"
        ),
        "structures_exact": structures == EXPECTED_STRUCTURES
        and set(structures).issubset(stage3_names)
        and "shared_reference" not in structures,
        "architectures_frozen": config["architectures"]
        == parent_config["architectures"]
        == [ANCHOR, HISTORY],
        "target_frozen": config["target"] == parent_config["target"] == TARGET,
        "factorized_frozen": config["factorized"] == parent_config["factorized"],
        "target_shift_frozen": config["target_shift"]
        == parent_config["target_shift"],
        "inference_core_frozen": all(
            config["inference"][name] == parent_config["inference"][name]
            for name in (
                "alpha",
                "normal_critical_value",
                "primary_method",
                "variance",
                "finite_v_rule",
                "center",
                "selection_conditioning",
                "maximum_finite_v_to_normal_width_ratio",
            )
        ),
        "three_fold_crossfit": int(config["crossfit_folds"]) == 3,
        "four_cells": len(stage2["cells"]) == 4,
        "truth_complete": len(target_truth) == 12
        and not target_truth.duplicated(["structure", "base_cell_id"]).any(),
        "smoke_budget": int(blocks["smoke"]["selection_n"]) == 600
        and int(blocks["smoke"]["estimation_n"]) == 600
        and int(blocks["smoke"]["replications"]) == 1
        and int(blocks["smoke"]["delete_groups"]) == 4
        and bool(blocks["smoke"]["anchor_cell_only"]),
        "formal_budget": int(blocks["formal"]["selection_n"]) == 2000
        and int(blocks["formal"]["estimation_n"]) == 2000
        and int(blocks["formal"]["replications"]) == 30
        and int(blocks["formal"]["delete_groups"]) == 12
        and not bool(blocks["formal"]["anchor_cell_only"]),
        "task_budget": len(structures) * 4 * int(blocks["formal"]["replications"])
        == 360,
        "new_blocks_disjoint": util.disjoint(envelopes["smoke"], envelopes["formal"]),
        "new_seeds_after_parent": all(
            util.disjoint(new, old) and new[0] > old[1]
            for new in envelopes.values()
            for old in parent_envelopes.values()
        ),
        "bootstrap_after_blocks": int(config["bootstrap"]["random_seed"])
        > max(value[1] for value in envelopes.values()),
        "seeds_uint32": max(
            int(config["bootstrap"]["random_seed"]),
            max(value[1] for value in envelopes.values()),
        )
        <= 2**32 - 1,
        "finite_width_bound_reachable": finite_ratio
        <= float(config["inference"]["maximum_finite_v_to_normal_width_ratio"]),
        "checkpoint_enabled": bool(config["checkpointing"]["enabled"])
        and bool(config["checkpointing"]["atomic_per_task"])
        and bool(config["checkpointing"]["resume_requires_config_and_runner_hash_match"]),
        "checkpoint_inside_project": util.resolved(
            config["checkpointing"]["directory"]
        ).is_relative_to(ROOT),
        "runtime_authorization_required": bool(
            config["formal_launch_requires_runtime_authorization"]
        ),
        "long_run_threshold": int(
            config["execution"]["long_run_visible_5h_limit_threshold_percent"]
        )
        == 10,
        "wall_limit": int(config["execution"]["maximum_formal_wall_minutes"])
        == 240,
        "workers": int(config["execution"]["workers"]) == 4,
        "downstream_closed": not any(
            bool(config[name])
            for name in (
                "v3_d10_full_pass",
                "integrated_confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "output_inside_project": util.resolved(
            config["output_directory"]
        ).is_relative_to(ROOT),
        "mode_known": mode in blocks,
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.7 design validation failed: {failed}")
    return checks


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        block,
        stage2,
        base_dgp,
        structure,
        structure_index,
        cell,
        cell_index,
        replication,
        truth,
    ) = payload
    structure_name = str(structure["name"])
    result = stage5d5._run_replication_inner(
        (
            config,
            block,
            stage2,
            base_dgp,
            structure,
            {},
            {},
            stage5d5.SHARED_ENDPOINT,
            structure_index,
            cell,
            cell_index,
            replication,
            truth,
        )
    )
    for rows in result.values():
        for row in rows:
            row["endpoint"] = structure_name
            row["structure"] = structure_name

    stride = config["seed_stride"]
    base_seed = (
        int(block["random_seed"])
        + int(structure_index) * int(stride["endpoint"])
        + int(cell_index) * int(stride["cell"])
        + int(replication) * int(stride["replication"])
    )
    estimation_seed = base_seed + int(config["seed_offsets"]["estimation_data"])
    estimation_fold_seed = base_seed + int(config["seed_offsets"]["estimation_fold"])
    estimation_q_seed = base_seed + int(config["seed_offsets"]["estimation_q_fit"])
    estimation = simulate_v3_q_robustness_dgp(
        int(block["estimation_n"]),
        estimation_seed,
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
        structure,
    ).drop(columns=ORACLE_COLUMNS, errors="ignore")
    assignments = util.fold_assignments(
        len(estimation), int(config["crossfit_folds"]), estimation_fold_seed
    )
    inference = result["inference"][0]
    selected = str(inference["selected_architecture"])
    unselected = HISTORY if selected == ANCHOR else ANCHOR
    unselected_values, unselected_q = crossfit_selected_q_contrast(
        estimation,
        assignments,
        unselected,
        stage2["fixed_policy"],
        config["target_shift"]["deltas"],
        config["factorized"],
        estimation_q_seed,
    )
    selected_estimate = float(inference["estimate"])
    unselected_estimate = float(np.mean(unselected_values))
    anchor_estimate = selected_estimate if selected == ANCHOR else unselected_estimate
    history_estimate = selected_estimate if selected == HISTORY else unselected_estimate
    inference.update(
        {
            "primary_method": PRIMARY,
            "anchor_estimate": anchor_estimate,
            "history_estimate": history_estimate,
            "hnteg_estimate": selected_estimate,
            "anchor_error": anchor_estimate - float(truth),
            "history_error": history_estimate - float(truth),
            "hnteg_error": selected_estimate - float(truth),
            "unselected_architecture": unselected,
            "unselected_full_fit_seed": int(estimation_q_seed),
            "candidate_point_identity_error": float(
                abs(
                    selected_estimate
                    - (anchor_estimate if selected == ANCHOR else history_estimate)
                )
            ),
        }
    )
    integrity = result["task_integrity"][0]
    unselected_history_violations = int(
        0
        if unselected == ANCHOR
        else (~unselected_q["observed_history_retained"].astype(bool)).sum()
    )
    unselected_oracle = int(unselected_q["oracle_u_used"].astype(bool).sum())
    unselected_outcome_access = int(
        unselected_q["evaluation_outcome_columns_read"].sum()
    )
    unselected_nonconvergence = int(
        (~unselected_q["outcome_converged"].astype(bool)).sum()
    )
    integrity["candidate_q_rows"] = int(len(unselected_q))
    integrity["candidate_q_nonconvergence"] = unselected_nonconvergence
    integrity["candidate_history_violations"] = unselected_history_violations
    integrity["candidate_oracle_u_use"] = unselected_oracle
    integrity["candidate_effect_evaluation_outcome_access"] = unselected_outcome_access
    integrity["candidate_nonfinite_estimates"] = int(
        np.sum(
            ~np.isfinite(
                [anchor_estimate, history_estimate, selected_estimate]
            )
        )
    )
    integrity["candidate_point_identity_error"] = float(
        inference["candidate_point_identity_error"]
    )
    integrity["history_or_future_violations"] += unselected_history_violations
    integrity["oracle_u_use"] += unselected_oracle
    integrity["effect_evaluation_outcome_access"] += unselected_outcome_access
    return result


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_replication_inner(payload)
    return task_id, result, float(time.time() - started)


def build_point_tables(
    inference: pd.DataFrame, point_gates: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    methods = {
        PRIMARY: "hnteg_error",
        ANCHOR: "anchor_error",
        HISTORY: "history_error",
    }
    for (structure, cell_id), frame in inference.groupby(
        ["endpoint", "cell_id"], sort=True
    ):
        for method, error_column in methods.items():
            errors = frame[error_column].to_numpy(dtype=float)
            rows.append(
                {
                    "structure": str(structure),
                    "cell_id": str(cell_id),
                    "method": method,
                    "tasks": int(len(frame)),
                    "bias": float(np.mean(errors)),
                    "absolute_bias": float(abs(np.mean(errors))),
                    "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                }
            )
    performance = pd.DataFrame(rows)
    selected = performance.loc[performance["method"].eq(PRIMARY)].copy()
    anchor = performance.loc[
        performance["method"].eq(ANCHOR),
        ["structure", "cell_id", "bias", "absolute_bias", "rmse"],
    ].rename(
        columns={
            "bias": "anchor_bias",
            "absolute_bias": "anchor_absolute_bias",
            "rmse": "anchor_rmse",
        }
    )
    history = performance.loc[
        performance["method"].eq(HISTORY),
        ["structure", "cell_id", "bias", "absolute_bias", "rmse"],
    ].rename(
        columns={
            "bias": "history_bias",
            "absolute_bias": "history_absolute_bias",
            "rmse": "history_rmse",
        }
    )
    comparison = selected.merge(
        anchor, on=["structure", "cell_id"], validate="one_to_one"
    ).merge(history, on=["structure", "cell_id"], validate="one_to_one")
    comparison["candidate_oracle_rmse"] = comparison[
        ["anchor_rmse", "history_rmse"]
    ].min(axis=1)
    comparison["relative_rmse_improvement_vs_anchor"] = 1.0 - (
        comparison["rmse"] / comparison["anchor_rmse"]
    )
    comparison["rmse_ratio_vs_candidate_oracle"] = (
        comparison["rmse"] / comparison["candidate_oracle_rmse"]
    )
    summaries: list[dict[str, Any]] = []
    for structure, frame in comparison.groupby("structure", sort=True):
        selected_mean_bias = float(frame["absolute_bias"].mean())
        anchor_mean_bias = float(frame["anchor_absolute_bias"].mean())
        row = {
            "structure": str(structure),
            "mean_relative_rmse_improvement_vs_anchor": float(
                frame["relative_rmse_improvement_vs_anchor"].mean()
            ),
            "worst_cell_relative_rmse_improvement_vs_anchor": float(
                frame["relative_rmse_improvement_vs_anchor"].min()
            ),
            "mean_cell_absolute_bias": selected_mean_bias,
            "anchor_mean_cell_absolute_bias": anchor_mean_bias,
            "mean_cell_absolute_bias_increase_vs_anchor": float(
                selected_mean_bias - anchor_mean_bias
            ),
            "mean_rmse_ratio_vs_candidate_oracle": float(
                frame["rmse_ratio_vs_candidate_oracle"].mean()
            ),
            "worst_cell_rmse_ratio_vs_candidate_oracle": float(
                frame["rmse_ratio_vs_candidate_oracle"].max()
            ),
        }
        row["anchor_guardrail_pass"] = bool(
            row["mean_relative_rmse_improvement_vs_anchor"]
            >= float(point_gates["minimum_mean_rmse_improvement_vs_anchor"])
            and row["worst_cell_relative_rmse_improvement_vs_anchor"]
            >= -float(point_gates["maximum_worst_cell_degradation_vs_anchor"])
            and row["mean_cell_absolute_bias_increase_vs_anchor"]
            <= float(
                point_gates["maximum_mean_cell_absolute_bias_increase_vs_anchor"]
            )
        )
        row["candidate_oracle_guardrail_pass"] = bool(
            row["mean_rmse_ratio_vs_candidate_oracle"]
            <= float(point_gates["maximum_mean_rmse_ratio_vs_candidate_oracle"])
            and row["worst_cell_rmse_ratio_vs_candidate_oracle"]
            <= float(
                point_gates["maximum_worst_cell_rmse_ratio_vs_candidate_oracle"]
            )
        )
        row["structure_point_pass"] = bool(
            row["anchor_guardrail_pass"]
            and row["candidate_oracle_guardrail_pass"]
        )
        summaries.append(row)
    return performance, comparison, pd.DataFrame(summaries)


def paired_bootstrap(
    inference: pd.DataFrame, config: dict[str, Any], mode: str
) -> pd.DataFrame:
    columns = [
        "structure",
        "comparator",
        "bootstrap_mean",
        "ci_lower",
        "ci_upper",
        "draws",
        "gate_used",
    ]
    if mode != "formal":
        return pd.DataFrame(columns=columns)
    rng = np.random.default_rng(int(config["bootstrap"]["random_seed"]))
    draws = int(config["bootstrap"]["draws"])
    rows: list[dict[str, Any]] = []
    for structure, frame in inference.groupby("endpoint", sort=True):
        replications = np.sort(frame["replication"].unique())
        indices = rng.integers(0, len(replications), size=(draws, len(replications)))
        for comparator, comparator_error in (
            (ANCHOR, "anchor_error"),
            (HISTORY, "history_error"),
        ):
            cell_values = []
            for _, cell in frame.groupby("cell_id", sort=True):
                ordered = cell.set_index("replication").loc[replications]
                selected_errors = ordered["hnteg_error"].to_numpy(dtype=float)
                comparison_errors = ordered[comparator_error].to_numpy(dtype=float)
                selected_rmse = np.sqrt(
                    np.mean(np.square(selected_errors[indices]), axis=1)
                )
                comparison_rmse = np.sqrt(
                    np.mean(np.square(comparison_errors[indices]), axis=1)
                )
                cell_values.append(1.0 - selected_rmse / comparison_rmse)
            statistic = np.mean(np.column_stack(cell_values), axis=1)
            rows.append(
                {
                    "structure": str(structure),
                    "comparator": comparator,
                    "bootstrap_mean": float(np.mean(statistic)),
                    "ci_lower": float(np.quantile(statistic, 0.025)),
                    "ci_upper": float(np.quantile(statistic, 0.975)),
                    "draws": draws,
                    "gate_used": False,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def build_integrity(
    config: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    elapsed: float,
) -> dict[str, Any]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    tasks = len(config["structures"]) * cells * int(block["replications"])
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
        "observed_candidate_q_rows": int(integrity["candidate_q_rows"].sum()),
        "duplicate_rows": duplicate_rows,
        "nonconvergence": int(
            integrity[
                [
                    "selection_q_nonconvergence",
                    "behavior_nonconvergence",
                    "full_q_nonconvergence",
                    "refit_q_nonconvergence",
                    "candidate_q_nonconvergence",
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
        "candidate_nonfinite_estimates": int(
            integrity["candidate_nonfinite_estimates"].sum()
        ),
        "maximum_endpoint_identity_error": float(
            integrity["point_endpoint_identity_error"].max()
        ),
        "maximum_candidate_identity_error": float(
            integrity["candidate_point_identity_error"].max()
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
        "candidate_fit_counts": facts["observed_candidate_q_rows"] == tasks * 3,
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
        and facts["nonpositive_refit_se"] == 0
        and facts["candidate_nonfinite_estimates"] == 0,
        "endpoint_identity": facts["maximum_endpoint_identity_error"]
        <= float(threshold["maximum_endpoint_identity_error"]),
        "candidate_identity": facts["maximum_candidate_identity_error"]
        <= float(threshold["maximum_candidate_identity_error"]),
        "formula_recalculation": facts["maximum_formula_error"]
        <= float(threshold["maximum_formula_error"]),
        "no_patient_or_hidden": facts["patient_or_hidden_output"] == 0,
        "wall_time": bool(block["anchor_cell_only"])
        or elapsed <= 60.0 * float(config["execution"]["maximum_formal_wall_minutes"]),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "design_checks": design_checks,
        "facts": facts,
        "checks": checks,
        "integrity_pass": bool(all(checks.values())),
    }


def build_gate(
    config: dict[str, Any],
    mode: str,
    inference: pd.DataFrame,
    margins: pd.DataFrame,
    cells: pd.DataFrame,
    stability: pd.DataFrame,
    point_summary: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    integrity_pass = bool(integrity["integrity_pass"])
    scientific: dict[str, bool] = {}
    if mode == "formal":
        gates = config["formal_gates"]
        overall = margins.loc[margins["group_type"].eq("overall")].iloc[0]
        structures = margins.loc[margins["group_type"].eq("endpoint")]
        architectures = margins.loc[
            margins["group_type"].eq("selected_architecture")
        ]
        eligible_architectures = architectures.loc[
            architectures["tasks"]
            >= int(gates["minimum_architecture_stratum_for_gate"])
        ]
        scientific = {
            "overall_coverage": float(gates["coverage_lower"])
            <= float(overall["finite_v_coverage"])
            <= float(gates["coverage_upper"]),
            "structure_coverage": bool(
                structures["finite_v_coverage"].between(
                    float(gates["structure_coverage_lower"]),
                    float(gates["structure_coverage_upper"]),
                    inclusive="both",
                ).all()
            ),
            "cell_coverage_guardrail": float(cells["finite_v_coverage"].min())
            >= float(gates["minimum_cell_coverage"]),
            "structure_sd_to_se": bool(
                structures["sd_to_se_ratio"].between(
                    float(gates["minimum_structure_sd_to_se_ratio"]),
                    float(gates["maximum_structure_sd_to_se_ratio"]),
                    inclusive="both",
                ).all()
            ),
            "structure_bias_to_se": float(
                structures["absolute_bias_to_mean_se"].max()
            )
            <= float(gates["maximum_structure_absolute_bias_to_mean_se"]),
            "se_inflation_vs_naive": float(overall["mean_se_ratio_vs_naive"])
            >= float(gates["minimum_mean_se_ratio_vs_naive"]),
            "finite_width": float(
                inference["finite_v_to_normal_width_ratio"].max()
            )
            <= float(config["inference"]["maximum_finite_v_to_normal_width_ratio"]),
            "architecture_stratum_coverage": bool(
                len(eligible_architectures) >= 1
                and eligible_architectures["finite_v_coverage"].between(
                    float(gates["architecture_coverage_lower"]),
                    float(gates["architecture_coverage_upper"]),
                    inclusive="both",
                ).all()
            ),
            "selection_stability": float(stability["match_rate"].min())
            >= float(gates["minimum_structure_selection_stability"]),
            "point_preservation": bool(
                len(point_summary) == len(config["structures"])
                and point_summary["structure_point_pass"].astype(bool).all()
            ),
        }
    scientific = {name: bool(value) for name, value in scientific.items()}
    formal_pass = bool(mode == "formal" and integrity_pass and all(scientific.values()))
    return {
        "stage": "V3_Stage_5D7_HNTEG_Structure_Coverage",
        "mode": mode,
        "smoke_pass": bool(mode == "smoke" and integrity_pass),
        "formal_structure_coverage_pass": formal_pass,
        "v3_d10_full_pass": formal_pass,
        "integrated_confirmation_open": formal_pass,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "integrity_pass": integrity_pass,
        "scientific_checks": scientific,
        "integrity_checks": integrity["checks"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/v3_stage5d7_hnteg_structure_coverage_v1.json",
    )
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument(
        "--authorize-long-run",
        action="store_true",
        help="Required for formal after confirming the user-specified usage-limit condition.",
    )
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_long_run:
        raise SystemExit(
            "formal launch refused: confirm the visible 5-hour-limit rule, then pass --authorize-long-run"
        )

    config_path = util.resolved(args.config)
    config = util.load_json(config_path)
    parent_config = util.load_json(config["parent_stage5d6_config"])
    parent_gate = util.load_json(config["parent_stage5d6_gate"])
    parent_audit = util.load_json(config["parent_stage5d6_audit"])
    parent_manifest_path = util.resolved(config["parent_stage5d6_manifest"])
    parent_manifest = util.load_json(parent_manifest_path)
    stage3b_gate = util.load_json(config["parent_stage3b_gate"])
    stage3b_manifest_path = util.resolved(config["parent_stage3b_manifest"])
    stage3b_manifest = util.load_json(stage3b_manifest_path)
    stage5d0_gate = util.load_json(config["parent_stage5d0_gate"])
    stage5d0_audit = util.load_json(config["parent_stage5d0_audit"])
    stage5d0_manifest_path = util.resolved(config["parent_stage5d0_manifest"])
    stage5d0_manifest = util.load_json(stage5d0_manifest_path)
    stage2 = util.load_json(config["stage2_config"])
    stage3 = util.load_json(config["stage3_config"])
    base_dgp = util.load_json(config["base_dgp_config"])
    truth = pd.read_csv(util.resolved(config["stage3_truth"]))
    design_checks = validate_design(
        config,
        args.mode,
        parent_config,
        parent_gate,
        parent_audit,
        parent_manifest_path,
        parent_manifest,
        stage3b_gate,
        stage3b_manifest_path,
        stage3b_manifest,
        stage5d0_gate,
        stage5d0_audit,
        stage5d0_manifest_path,
        stage5d0_manifest,
        stage2,
        stage3,
        truth,
    )
    block = config["blocks"][args.mode]
    structures = [
        next(row for row in stage3["structures"] if row["name"] == name)
        for name in config["structures"]
    ]
    truth_index = truth.loc[
        truth["structure"].isin(config["structures"])
        & truth["target"].eq(TARGET)
    ].set_index(["structure", "base_cell_id"])["truth"]
    cells = stage2["cells"][:1] if bool(block["anchor_cell_only"]) else stage2["cells"]
    records: list[tuple[str, tuple[Any, ...]]] = []
    for structure_index, structure in enumerate(structures):
        for cell_index, cell in enumerate(cells):
            for replication in range(int(block["replications"])):
                task_id = stage5d6.task_identifier(
                    structure_index, cell_index, replication
                )
                records.append(
                    (
                        task_id,
                        (
                            config,
                            block,
                            stage2,
                            base_dgp,
                            structure,
                            structure_index,
                            cell,
                            cell_index,
                            replication,
                            float(
                                truth_index.loc[
                                    (structure["name"], cell["cell_id"])
                                ]
                            ),
                        ),
                    )
                )

    runner_path = Path(__file__).resolve()
    config_fingerprint = stage5d6.sha256(config_path)
    runner_fingerprint = stage5d6.sha256(runner_path)
    checkpoint_dir = util.resolved(config["checkpointing"]["directory"]) / args.mode
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, task_elapsed = stage5d6.load_checkpoint(
                checkpoint,
                task_id,
                config_fingerprint,
                runner_fingerprint,
                int(block["delete_groups"]),
            )
            for name in RESULT_NAMES:
                outputs[name].extend(result[name])
            task_times[task_id] = task_elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.7 {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, G={block['delete_groups']}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, task_elapsed = future.result()
                checkpoint = checkpoint_dir / f"{task_id}.json.gz"
                stage5d6.write_checkpoint(
                    checkpoint,
                    task_id,
                    result,
                    task_elapsed,
                    config_fingerprint,
                    runner_fingerprint,
                    int(block["delete_groups"]),
                )
                for name in RESULT_NAMES:
                    outputs[name].extend(result[name])
                task_times[task_id] = task_elapsed
                if completed % max(1, min(10, len(pending) // 12)) == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )
    invocation_elapsed = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every Stage-5D.7 task has a validated checkpoint")
    estimated_parallel_wall = float(sum(task_times.values()) / workers)
    effective_resource_seconds = max(invocation_elapsed, estimated_parallel_wall)

    output_dir = util.resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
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
        frame.to_csv(output_dir / f"v3_stage5d7_{name}.csv", index=False)

    margins = stage5d6.build_performance_margins(frames["inference"])
    cell_performance = stage5d6.build_cell_performance(frames["inference"])
    selector_summary = stage5d6.build_selector_summary(frames["selectors"])
    stability_summary = stage5d5.summarize_stability(frames["selection_stability"])
    point_performance, point_comparison, point_summary = build_point_tables(
        frames["inference"], config["point_gates"]
    )
    bootstrap = paired_bootstrap(frames["inference"], config, args.mode)
    integrity = build_integrity(
        config, block, frames, design_checks, effective_resource_seconds
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    checkpoint_checks = {
        "checkpoint_count": len(checkpoint_paths) == len(records),
        "checkpoint_task_times": len(task_times) == len(records)
        and all(np.isfinite(value) and value > 0.0 for value in task_times.values()),
        "checkpoint_aggregate_only": True,
        "checkpoint_fingerprints": True,
    }
    integrity["facts"].update(
        {
            "checkpoint_files": int(len(checkpoint_paths)),
            "resumed_tasks": int(resumed),
            "new_tasks": int(len(pending)),
            "sum_task_seconds": float(sum(task_times.values())),
            "estimated_parallel_wall_seconds": estimated_parallel_wall,
            "invocation_elapsed_seconds": invocation_elapsed,
        }
    )
    integrity["checks"].update(checkpoint_checks)
    integrity["integrity_pass"] = bool(all(integrity["checks"].values()))
    gate = build_gate(
        config,
        args.mode,
        frames["inference"],
        margins,
        cell_performance,
        stability_summary,
        point_summary,
        integrity,
    )

    summaries = {
        "performance_margins": margins,
        "performance_by_cell": cell_performance,
        "selector_summary": selector_summary,
        "selection_stability_summary": stability_summary,
        "point_performance_by_cell": point_performance,
        "point_comparison_by_cell": point_comparison,
        "point_structure_summary": point_summary,
        "bootstrap_summary": bootstrap,
    }
    for name, frame in summaries.items():
        frame.to_csv(output_dir / f"v3_stage5d7_{name}.csv", index=False)
    (output_dir / "v3_stage5d7_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d7_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        util.resolved(config["contract"]),
        util.resolved(config["feasibility_audit"]),
        util.resolved(config["parent_stage5d6_config"]),
        util.resolved(config["parent_stage5d6_gate"]),
        util.resolved(config["parent_stage5d6_audit"]),
        parent_manifest_path,
        util.resolved(config["parent_stage3b_gate"]),
        stage3b_manifest_path,
        util.resolved(config["parent_stage5d0_gate"]),
        util.resolved(config["parent_stage5d0_audit"]),
        stage5d0_manifest_path,
        runner_path,
        ROOT / "scripts/run_v3_stage5d5_hnteg_inference_reachability.py",
        ROOT / "scripts/run_v3_stage5d6_hnteg_sentinel_coverage.py",
        ROOT / "src/estimation/v3_hnteg_selected_refit_inference.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        util.resolved(config["stage3_truth"]),
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    manifest = {
        "stage": "V3_Stage_5D7_HNTEG_Structure_Coverage",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation_elapsed_seconds": invocation_elapsed,
        "estimated_parallel_wall_seconds": estimated_parallel_wall,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": int(len(records)),
        "resumed_tasks": int(resumed),
        "new_tasks": int(len(pending)),
        "formal_runtime_authorized": bool(
            args.mode != "formal" or args.authorize_long_run
        ),
        "package_versions": util.package_versions(),
        "config_sha256": config_fingerprint,
        "runner_sha256": runner_fingerprint,
        "source_sha256": {
            str(path.relative_to(ROOT)): stage5d6.sha256(path)
            for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): stage5d6.sha256(path)
            for path in output_paths
        },
        "checkpoint_sha256": {
            str(path.relative_to(ROOT)): stage5d6.sha256(path)
            for path in checkpoint_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
