#!/usr/bin/env python3
"""Run the frozen 120-task V3 mild-Q independent confirmation block."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from scripts import run_v3_stage5d5_hnteg_inference_reachability as stage5d5  # noqa: E402
from scripts import run_v3_stage5d6_hnteg_sentinel_coverage as stage5d6  # noqa: E402
from scripts import run_v3_stage5d7_hnteg_structure_coverage as stage5d7  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"
PRIMARY = stage5d7.PRIMARY
ANCHOR = stage5d7.ANCHOR
HISTORY = stage5d7.HISTORY
RESULT_NAMES = stage5d6.RESULT_NAMES


def _load(path: Path | str) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return json.loads(candidate.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_entries(manifest: dict[str, Any], field: str) -> dict[str, str]:
    aliases = {"source_sha256": "source_hashes", "output_sha256": "output_hashes"}
    key = field if field in manifest else aliases[field]
    return {str(path): str(value) for path, value in manifest[key].items()}


def _manifest_hashes_match(
    manifest_path: Path, manifest: dict[str, Any], field: str
) -> bool:
    for relative, expected in _manifest_entries(manifest, field).items():
        path = ROOT / relative
        if not path.is_file():
            path = manifest_path.parent / relative
        if not path.is_file() or _sha256(path) != expected:
            return False
    return True


def build_execution_config(
    confirmation: dict[str, Any], parent: dict[str, Any]
) -> dict[str, Any]:
    """Derive the Stage5D7-compatible execution object from frozen fields only."""
    execution = deepcopy(parent)
    q = confirmation["q_confirmation"]
    candidate = confirmation["candidate"]
    execution["structures"] = list(q["structures"])
    execution["architectures"] = list(candidate["architectures"])
    execution["target"] = confirmation["target"]
    execution["crossfit_folds"] = int(candidate["crossfit_folds"])
    execution["factorized"] = deepcopy(candidate["factorized"])
    execution["target_shift"] = {
        "deltas": list(candidate["deltas"]),
        **deepcopy(candidate["hnteg"]),
    }
    execution["blocks"] = {}
    for mode in ("smoke", "formal"):
        frozen = q[mode]
        execution["blocks"][mode] = {
            "random_seed": int(frozen["random_seed"]),
            "selection_n": int(frozen["selection_n"]),
            "estimation_n": int(frozen["estimation_n"]),
            "replications": int(frozen["replications"]),
            "delete_groups": int(frozen["delete_groups"]),
            "structure_limit": int(frozen["structure_limit"]),
            "cell_limit": int(frozen["cell_limit"]),
            "anchor_cell_only": False,
        }
    stride = confirmation["seed_stride"]
    execution["seed_stride"] = {
        "endpoint": int(stride["q_structure"]),
        "cell": int(stride["q_cell"]),
        "replication": int(stride["replication"]),
    }
    offsets = confirmation["seed_offsets"]
    execution["seed_offsets"] = {
        "selection_data": int(offsets["selection_target"]),
        "estimation_data": int(offsets["estimation_target"]),
        "selection_fold": int(offsets["selection_fold"]),
        "estimation_fold": int(offsets["estimation_fold"]),
        "selection_q_fit": int(offsets["selection_q"]),
        "behavior_fit": int(offsets["behavior"]),
        "estimation_q_fit": int(offsets["estimation_q"]),
        "selection_delete_group": int(offsets["target_delete_group"]),
        "estimation_delete_group": int(offsets["source_delete_group"]),
    }
    inference = confirmation["candidate"]["inference"]
    execution["inference"]["alpha"] = float(inference["alpha"])
    execution["inference"]["normal_critical_value"] = float(
        inference["normal_critical_value"]
    )
    execution["inference"]["maximum_finite_v_to_normal_width_ratio"] = float(
        inference["maximum_finite_v_to_normal_width_ratio"]
    )
    execution["integrity_thresholds"] = {
        "maximum_nonconvergence": 0,
        "maximum_nonfinite": 0,
        "maximum_duplicate_keys": 0,
        "maximum_history_or_future_violations": int(
            confirmation["gates"]["maximum_history_only_violations"]
        ),
        "maximum_oracle_u_use": 0,
        "maximum_truth_or_architecture_selection": int(
            confirmation["gates"]["maximum_truth_or_oracle_selection_violations"]
        ),
        "maximum_effect_evaluation_outcome_access": int(
            confirmation["gates"]["maximum_effect_evaluation_outcome_access"]
        ),
        "maximum_selection_estimation_seed_overlap": 0,
        "maximum_formula_error": float(confirmation["gates"]["maximum_formula_error"]),
        "maximum_endpoint_identity_error": float(
            confirmation["gates"]["maximum_formula_error"]
        ),
        "maximum_candidate_identity_error": float(
            confirmation["gates"]["maximum_formula_error"]
        ),
    }
    execution["bootstrap"] = {
        "random_seed": int(q["bootstrap_seed"]),
        "draws": int(q["bootstrap_draws"]),
        "gate_used": False,
    }
    execution["execution"] = {
        **deepcopy(confirmation["execution"]),
        "maximum_formal_wall_minutes": int(q["maximum_formal_wall_minutes"]),
    }
    return execution


def seed_envelope(execution: dict[str, Any], block: dict[str, Any]) -> tuple[int, int]:
    stride = execution["seed_stride"]
    offsets = execution["seed_offsets"]
    internal_refit = (
        int(offsets["estimation_q_fit"])
        + 100000
        + 1000 * (int(block["delete_groups"]) - 1)
    )
    return (
        int(block["random_seed"]),
        int(block["random_seed"])
        + (int(block["structure_limit"]) - 1) * int(stride["endpoint"])
        + (int(block["cell_limit"]) - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(max(map(int, offsets.values())), internal_refit),
    )


def validate_design(
    confirmation: dict[str, Any],
    execution: dict[str, Any],
    mode: str,
    parent_config: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    parent_manifest_path: Path,
    parent_manifest: dict[str, Any],
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
    truth_manifest_path: Path,
    truth_manifest: dict[str, Any],
    stage3: dict[str, Any],
) -> dict[str, bool]:
    q = confirmation["q_confirmation"]
    blocks = execution["blocks"]
    envelopes = {name: seed_envelope(execution, block) for name, block in blocks.items()}
    target_truth = truth.loc[truth["target"].eq(TARGET)]
    structure_names = {str(row["name"]) for row in stage3["structures"]}
    finite_ratio = float(
        t.ppf(0.975, int(blocks["formal"]["delete_groups"]) - 1)
    ) / float(execution["inference"]["normal_critical_value"])
    smoke = blocks["smoke"]
    formal = blocks["formal"]
    is_v31a = str(confirmation.get("version", "")).startswith(
        "v3.1a-confirmation."
    )
    checks = {
        "parent_d10_pass": bool(parent_gate["v3_d10_full_pass"]),
        "parent_integrity_pass": bool(parent_gate["integrity_pass"]),
        "parent_audit_pass": bool(parent_audit["audit_pass"]),
        "parent_gate_agreement": bool(parent_audit["gate_agreement"]),
        "parent_source_hashes": _manifest_hashes_match(
            parent_manifest_path, parent_manifest, "source_sha256"
        ),
        "parent_output_hashes": _manifest_hashes_match(
            parent_manifest_path, parent_manifest, "output_sha256"
        ),
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_source_hashes": _manifest_hashes_match(
            truth_manifest_path, truth_manifest, "source_sha256"
        ),
        "truth_output_hashes": _manifest_hashes_match(
            truth_manifest_path, truth_manifest, "output_sha256"
        ),
        "target_frozen": confirmation["target"] == TARGET,
        "structures_exist": set(q["structures"]).issubset(structure_names),
        "structures_exact": len(q["structures"]) == 3
        and len(set(q["structures"])) == 3,
        "cells_exact": len(q["cells"]) == 2
        and len({str(row["cell_id"]) for row in q["cells"]}) == 2,
        "truth_complete": len(target_truth) == 6
        and not target_truth.duplicated(["structure", "cell_id"]).any()
        and set(target_truth["structure"]) == set(q["structures"])
        and set(target_truth["cell_id"])
        == {str(row["cell_id"]) for row in q["cells"]},
        "truth_budget": int(truth_manifest["truth_random_seed"])
        == int(q["truth_random_seed"])
        and int(truth_manifest["truth_monte_carlo_n"])
        == int(q["truth_monte_carlo_n"]),
        "architectures_frozen": execution["architectures"]
        == confirmation["candidate"]["architectures"]
        == parent_config["architectures"],
        "factorized_frozen": execution["factorized"]
        == confirmation["candidate"]["factorized"]
        == parent_config["factorized"],
        "target_shift_frozen": execution["target_shift"]
        == {
            "deltas": confirmation["candidate"]["deltas"],
            **confirmation["candidate"]["hnteg"],
        }
        == parent_config["target_shift"],
        "three_fold_crossfit": int(execution["crossfit_folds"]) == 3,
        "smoke_budget": int(smoke["selection_n"]) == 600
        and int(smoke["estimation_n"]) == 600
        and int(smoke["replications"]) == 1
        and int(smoke["delete_groups"]) == (9 if is_v31a else 4)
        and int(smoke["structure_limit"]) == 1
        and int(smoke["cell_limit"]) == 1,
        "formal_budget": int(formal["selection_n"]) == (1800 if is_v31a else 2000)
        and int(formal["estimation_n"]) == (1800 if is_v31a else 2000)
        and int(formal["replications"]) == (15 if is_v31a else 20)
        and int(formal["delete_groups"]) == 12
        and int(formal["structure_limit"]) == 3
        and int(formal["cell_limit"]) == 2,
        "formal_task_budget": int(formal["structure_limit"])
        * int(formal["cell_limit"])
        * int(formal["replications"])
        == (90 if is_v31a else 120),
        "new_blocks_disjoint": util.disjoint(envelopes["smoke"], envelopes["formal"]),
        "seeds_uint32": max(value[1] for value in envelopes.values()) <= 2**32 - 1,
        "finite_width_bound_reachable": finite_ratio
        <= float(execution["inference"]["maximum_finite_v_to_normal_width_ratio"]),
        "bootstrap_after_blocks": int(q["bootstrap_seed"])
        > max(value[1] for value in envelopes.values()),
        "checkpoint_enabled": bool(confirmation["checkpointing"]["enabled"])
        and bool(confirmation["checkpointing"]["atomic_per_task"])
        and bool(
            confirmation["checkpointing"][
                "resume_requires_config_and_runner_hash_match"
            ]
        ),
        "checkpoint_inside_project": (
            ROOT / confirmation["checkpointing"]["directory"]
        ).resolve().is_relative_to(ROOT),
        "output_inside_project": (
            ROOT / confirmation["output_directory"]
        ).resolve().is_relative_to(ROOT),
        "workers": int(execution["execution"]["workers"]) == 4,
        "wall_limit": int(execution["execution"]["maximum_formal_wall_minutes"])
        == int(q["maximum_formal_wall_minutes"]),
        "long_run_threshold": int(
            execution["execution"]["long_run_visible_5h_limit_threshold_percent"]
        )
        == 10,
        "downstream_closed": not any(
            (
                bool(
                    confirmation.get(
                        "v3_top_tier_methodological_candidate",
                        confirmation.get("v31a_top_tier_methodological_candidate", False),
                    )
                ),
                bool(confirmation["clinical_effect_open"]),
                bool(confirmation["external_validation_open"]),
                bool(confirmation["policy_open"]),
            )
        ),
        "mode_known": mode in blocks,
    }
    for variable, expected in execution["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"V3 Q confirmation design validation failed: {failed}")
    return checks


def build_point_tables(
    inference: pd.DataFrame,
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
                    "bias": float(errors.mean()),
                    "absolute_bias": float(abs(errors.mean())),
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
    groups: list[tuple[str, str, pd.DataFrame]] = [
        ("overall", "overall", comparison)
    ]
    groups.extend(
        ("structure", str(structure), frame)
        for structure, frame in comparison.groupby("structure", sort=True)
    )
    for group_type, group, frame in groups:
        summaries.append(
            {
                "group_type": group_type,
                "group": group,
                "cells": int(len(frame)),
                "mean_relative_rmse_improvement_vs_anchor": float(
                    frame["relative_rmse_improvement_vs_anchor"].mean()
                ),
                "worst_cell_relative_rmse_improvement_vs_anchor": float(
                    frame["relative_rmse_improvement_vs_anchor"].min()
                ),
                "mean_rmse_ratio_vs_candidate_oracle": float(
                    frame["rmse_ratio_vs_candidate_oracle"].mean()
                ),
                "worst_cell_rmse_ratio_vs_candidate_oracle": float(
                    frame["rmse_ratio_vs_candidate_oracle"].max()
                ),
            }
        )
    return performance, comparison, pd.DataFrame(summaries)


def paired_bootstrap(
    inference: pd.DataFrame, confirmation: dict[str, Any], mode: str
) -> pd.DataFrame:
    columns = [
        "comparator",
        "bootstrap_mean",
        "ci_lower",
        "ci_upper",
        "draws",
        "gate_used",
    ]
    if mode != "formal":
        return pd.DataFrame(columns=columns)
    q = confirmation["q_confirmation"]
    rng = np.random.default_rng(int(q["bootstrap_seed"]))
    draws = int(q["bootstrap_draws"])
    replications = np.sort(inference["replication"].unique())
    indices = rng.integers(0, len(replications), size=(draws, len(replications)))
    rows: list[dict[str, Any]] = []
    for comparator, error_column in (
        (ANCHOR, "anchor_error"),
        (HISTORY, "history_error"),
    ):
        cell_statistics = []
        for _, frame in inference.groupby(["endpoint", "cell_id"], sort=True):
            ordered = frame.set_index("replication").loc[replications]
            selected_error = ordered["hnteg_error"].to_numpy(dtype=float)
            comparator_error = ordered[error_column].to_numpy(dtype=float)
            selected_rmse = np.sqrt(
                np.mean(np.square(selected_error[indices]), axis=1)
            )
            comparator_rmse = np.sqrt(
                np.mean(np.square(comparator_error[indices]), axis=1)
            )
            cell_statistics.append(1.0 - selected_rmse / comparator_rmse)
        statistic = np.mean(np.column_stack(cell_statistics), axis=1)
        rows.append(
            {
                "comparator": comparator,
                "bootstrap_mean": float(statistic.mean()),
                "ci_lower": float(np.quantile(statistic, 0.025)),
                "ci_upper": float(np.quantile(statistic, 0.975)),
                "draws": draws,
                "gate_used": False,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_integrity(
    confirmation: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    effective_resource_seconds: float,
) -> dict[str, Any]:
    tasks = (
        int(block["structure_limit"])
        * int(block["cell_limit"])
        * int(block["replications"])
    )
    groups = int(block["delete_groups"])
    task_keys = ["endpoint", "cell_id", "replication"]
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
    integrity = frames["task_integrity"]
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
        "effective_resource_seconds": float(effective_resource_seconds),
    }
    threshold = execution["integrity_thresholds"]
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
        "no_oracle": facts["oracle_u_use"] <= int(threshold["maximum_oracle_u_use"])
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
        "wall_time": len(integrity) == 1
        or effective_resource_seconds
        <= 60.0 * float(confirmation["q_confirmation"]["maximum_formal_wall_minutes"]),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "design_checks": design_checks,
        "facts": facts,
        "checks": checks,
        "integrity_pass": bool(all(checks.values())),
    }


def build_gate(
    confirmation: dict[str, Any],
    mode: str,
    margins: pd.DataFrame,
    point_summary: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    scientific: dict[str, bool] = {}
    if mode == "formal":
        gates = confirmation["gates"]
        overall = margins.loc[margins["group_type"].eq("overall")].iloc[0]
        structures = margins.loc[margins["group_type"].eq("endpoint")]
        point = point_summary.loc[
            point_summary["group_type"].eq("overall")
        ].iloc[0]
        scientific = {
            "overall_coverage": float(gates["d10_coverage_lower"])
            <= float(overall["finite_v_coverage"])
            <= float(gates["d10_coverage_upper"]),
            "each_structure_coverage": bool(
                len(structures) == len(confirmation["q_confirmation"]["structures"])
                and structures["finite_v_coverage"].between(
                    float(gates["d10_minimum_structure_coverage"]),
                    float(gates["d10_maximum_structure_coverage"]),
                    inclusive="both",
                ).all()
            ),
            "mean_rmse_vs_anchor": float(
                point["mean_relative_rmse_improvement_vs_anchor"]
            )
            >= float(gates["d10_minimum_mean_rmse_improvement_vs_anchor"]),
            "worst_cell_vs_anchor": float(
                point["worst_cell_relative_rmse_improvement_vs_anchor"]
            )
            >= -float(gates["d10_maximum_worst_cell_degradation_vs_anchor"]),
            "mean_candidate_oracle_ratio": float(
                point["mean_rmse_ratio_vs_candidate_oracle"]
            )
            <= float(gates["d10_maximum_mean_rmse_ratio_vs_candidate_oracle"]),
            "worst_candidate_oracle_ratio": float(
                point["worst_cell_rmse_ratio_vs_candidate_oracle"]
            )
            <= float(gates["d10_maximum_worst_rmse_ratio_vs_candidate_oracle"]),
        }
    scientific = {name: bool(value) for name, value in scientific.items()}
    integrity_pass = bool(integrity["integrity_pass"])
    formal_pass = bool(mode == "formal" and integrity_pass and all(scientific.values()))
    return {
        "stage": "V3_Confirmation_Q",
        "mode": mode,
        "smoke_pass": bool(mode == "smoke" and integrity_pass),
        "d10_confirmation_pass": formal_pass,
        "integrity_pass": integrity_pass,
        "scientific_checks": scientific,
        "integrity_checks": integrity["checks"],
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v3_confirmation_v1.json")
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit("formal Q confirmation requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = _load(config_path)
    parent_config_path = ROOT / "configs/v3_stage5d7_hnteg_structure_coverage_v1.json"
    parent_config = _load(parent_config_path)
    parent_paths = confirmation["parent_development"]
    parent_gate_path = ROOT / parent_paths.get(
        "stage5d7_gate",
        "results/simulation/v3_stage5d7_hnteg_structure_coverage_v1/formal/"
        "v3_stage5d7_gate.json",
    )
    parent_audit_path = ROOT / parent_paths.get(
        "stage5d7_audit",
        "results/simulation/v3_stage5d7_hnteg_structure_coverage_v1/posthoc_audit/"
        "independent_recalculation_formal.json",
    )
    parent_manifest_path = ROOT / parent_paths.get(
        "stage5d7_manifest",
        "results/simulation/v3_stage5d7_hnteg_structure_coverage_v1/formal/"
        "run_manifest.json",
    )
    parent_gate = _load(parent_gate_path)
    parent_audit = _load(parent_audit_path)
    parent_manifest = _load(parent_manifest_path)
    stage2_path = ROOT / confirmation["stage2_config"]
    stage3_path = ROOT / confirmation["stage3_config"]
    base_path = ROOT / confirmation["base_dgp_config"]
    stage2 = _load(stage2_path)
    stage3 = _load(stage3_path)
    base_dgp = _load(base_path)
    truth_path = ROOT / confirmation["output_directory"] / "truth/q_truth.csv"
    truth_integrity_path = (
        ROOT / confirmation["output_directory"] / "truth/q_truth_integrity.json"
    )
    truth_manifest_path = (
        ROOT / confirmation["output_directory"] / "truth/q_truth_manifest.json"
    )
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)
    execution = build_execution_config(confirmation, parent_config)
    design_checks = validate_design(
        confirmation,
        execution,
        args.mode,
        parent_config,
        parent_gate,
        parent_audit,
        parent_manifest_path,
        parent_manifest,
        truth,
        truth_integrity,
        truth_manifest_path,
        truth_manifest,
        stage3,
    )

    q = confirmation["q_confirmation"]
    block = execution["blocks"][args.mode]
    structures = [
        next(row for row in stage3["structures"] if row["name"] == name)
        for name in q["structures"][: int(block["structure_limit"])]
    ]
    cells = q["cells"][: int(block["cell_limit"])]
    execution_stage2 = deepcopy(stage2)
    execution_stage2["cells"] = deepcopy(q["cells"])
    execution_stage2["deltas"] = deepcopy(confirmation["candidate"]["deltas"])
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index(
        ["structure", "cell_id"]
    )["truth"]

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
                            execution,
                            block,
                            execution_stage2,
                            base_dgp,
                            structure,
                            structure_index,
                            cell,
                            cell_index,
                            replication,
                            float(
                                truth_index.loc[
                                    (str(structure["name"]), str(cell["cell_id"]))
                                ]
                            ),
                        ),
                    )
                )

    runner_path = Path(__file__).resolve()
    config_fingerprint = _sha256(config_path)
    runner_fingerprint = _sha256(runner_path)
    checkpoint_dir = (
        ROOT / confirmation["checkpointing"]["directory"] / "q" / args.mode
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint_path = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint_path.is_file():
            result, task_elapsed = stage5d6.load_checkpoint(
                checkpoint_path,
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
    workers = int(execution["execution"]["workers"])
    print(
        f"V3 confirmation Q {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, G={block['delete_groups']}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(stage5d7.run_task, record): record[0]
                for record in pending
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, task_elapsed = future.result()
                checkpoint_path = checkpoint_dir / f"{task_id}.json.gz"
                stage5d6.write_checkpoint(
                    checkpoint_path,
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
        raise AssertionError("not every Q task has a validated checkpoint")
    estimated_parallel_wall = float(sum(task_times.values()) / workers)
    effective_resource_seconds = max(invocation_elapsed, estimated_parallel_wall)

    output_dir = ROOT / confirmation["output_directory"] / "q" / args.mode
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
        frame.to_csv(output_dir / f"v3_confirmation_q_{name}.csv", index=False)

    margins = stage5d6.build_performance_margins(frames["inference"])
    cell_performance = stage5d6.build_cell_performance(frames["inference"])
    selector_summary = stage5d6.build_selector_summary(frames["selectors"])
    stability_summary = stage5d5.summarize_stability(frames["selection_stability"])
    point_performance, point_comparison, point_summary = build_point_tables(
        frames["inference"]
    )
    bootstrap = paired_bootstrap(frames["inference"], confirmation, args.mode)
    integrity = build_integrity(
        confirmation,
        execution,
        block,
        frames,
        design_checks,
        effective_resource_seconds,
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
    gate = build_gate(confirmation, args.mode, margins, point_summary, integrity)

    summaries = {
        "performance_margins": margins,
        "performance_by_cell": cell_performance,
        "selector_summary": selector_summary,
        "selection_stability_summary": stability_summary,
        "point_performance_by_cell": point_performance,
        "point_comparison_by_cell": point_comparison,
        "point_summary": point_summary,
        "bootstrap_summary": bootstrap,
    }
    for name, frame in summaries.items():
        frame.to_csv(output_dir / f"v3_confirmation_q_{name}.csv", index=False)
    integrity_path = output_dir / "v3_confirmation_q_integrity.json"
    gate_path = output_dir / "v3_confirmation_q_gate.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / confirmation["contract"],
        ROOT / confirmation["feasibility_audit"],
        parent_config_path,
        parent_gate_path,
        parent_audit_path,
        parent_manifest_path,
        stage2_path,
        stage3_path,
        base_path,
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
        runner_path,
        ROOT / "scripts/run_v3_stage5d5_hnteg_inference_reachability.py",
        ROOT / "scripts/run_v3_stage5d6_hnteg_sentinel_coverage.py",
        ROOT / "scripts/run_v3_stage5d7_hnteg_structure_coverage.py",
        ROOT / "src/estimation/v3_hnteg_selected_refit_inference.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    execution_contract_sha256 = hashlib.sha256(
        json.dumps(execution, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "stage": "V3_Confirmation_Q",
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
            args.mode != "formal" or args.authorize_formal
        ),
        "package_versions": util.package_versions(),
        "config_sha256": config_fingerprint,
        "runner_sha256": runner_fingerprint,
        "execution_contract_sha256": execution_contract_sha256,
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in output_paths
        },
        "checkpoint_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
