#!/usr/bin/env python3
"""Run frozen whole-pipeline V3 integrated confirmation (Block I)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, t
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v3_finite_v_refit_inference import finite_v_refit_interval  # noqa: E402
from src.estimation.v3_hnteg_auxiliary import (  # noqa: E402
    crossfit_selected_q_contrast_with_auxiliary,
)
from src.estimation.v3_history_necessity_target_equivalence import (  # noqa: E402
    ANCHOR,
    HISTORY,
    select_history_endpoint,
)
from src.estimation.v3_history_retentive_sequential_score import (  # noqa: E402
    crossfit_behavior_matrix,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import (  # noqa: E402
    crossfit_q_architecture_components,
)
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    apply_precision_role,
    balanced_group_assignments,
)
from src.estimation.v3_history_retentive_refit_inference import (  # noqa: E402
    _delete_group_variance,
)
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    environment_profile,
    simulate_v3_stage5b_factorial_source_dgp,
)


TARGET = "fixed_delta_2_minus_delta_0.5"
PRIMARY = "dr_sq_hnteg_fv_v1"
FORBIDDEN_COLUMNS = ("U_hidden", "g0", "g1", "g2", "outcome_probability")
FRAME_NAMES = (
    "inference",
    "selection",
    "source_components",
    "role_assignments",
    "selection_q_diagnostics",
    "behavior_diagnostics",
    "shift_diagnostics",
    "full_q_diagnostics",
    "refits",
    "task_integrity",
)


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


def _sanitize(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop(columns=list(FORBIDDEN_COLUMNS), errors="ignore").copy()


def _frame_signature(frame: pd.DataFrame, sort_columns: list[str]) -> str:
    ordered = frame.sort_values(sort_columns).reset_index(drop=True)
    payload = ordered.to_csv(index=False, float_format="%.17g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_execution_config(
    confirmation: dict[str, Any], parent: dict[str, Any]
) -> dict[str, Any]:
    execution = deepcopy(parent)
    candidate = confirmation["candidate"]
    integrated = confirmation["integrated_confirmation"]
    execution["crossfit_folds"] = int(candidate["crossfit_folds"])
    execution["factorized"] = deepcopy(candidate["factorized"])
    execution["target_shift"] = {
        "deltas": list(candidate["deltas"]),
        **deepcopy(candidate["hnteg"]),
    }
    execution["blocks"] = {}
    for mode in ("smoke", "formal"):
        frozen = integrated[mode]
        execution["blocks"][mode] = {
            "random_seed": int(frozen["random_seed"]),
            "replications": int(frozen["replications"]),
            "sentinel_limit": int(frozen["sentinel_limit"]),
            "selection_n_per_source": int(frozen["selection_n_per_source"]),
            "estimation_n_per_source": int(frozen["estimation_n_per_source"]),
            "delete_groups": int(frozen["delete_groups"]),
            "multiplier_draws": int(frozen["multiplier_draws"]),
        }
    stride = confirmation["seed_stride"]
    execution["seed_stride"] = {
        "sentinel": int(stride["integrated_sentinel"]),
        "replication": int(stride["replication"]),
    }
    offsets = confirmation["seed_offsets"]
    execution["seed_offsets"] = {
        "selection_source": int(offsets["selection_source"]),
        "selection_target": int(offsets["selection_target"]),
        "estimation_source": int(offsets["estimation_source"]),
        "estimation_target": int(offsets["estimation_target"]),
        "selection_observation_source": int(offsets["selection_observation_source"]),
        "selection_observation_target": int(offsets["selection_observation_target"]),
        "role": int(offsets["role"]),
        "source_multiplier": int(offsets["source_multiplier"]),
        "selection_fold": int(offsets["selection_fold"]),
        "estimation_fold": int(offsets["estimation_fold"]),
        "selection_q_fit": int(offsets["selection_q"]),
        "estimation_q_fit": int(offsets["estimation_q"]),
        "behavior_fit": int(offsets["behavior"]),
        "selection_target_delete_group": int(offsets["target_delete_group"]),
        "selection_source_delete_group": int(offsets["source_delete_group"]),
        "estimation_target_delete_group": int(offsets["target_delete_group"]) + 100000,
        "estimation_source_delete_group": int(offsets["source_delete_group"]) + 100000,
    }
    execution["inference"] = {
        "target": confirmation["target"],
        "deltas": list(candidate["deltas"]),
        "alpha": float(candidate["inference"]["alpha"]),
        "normal_critical_value": float(candidate["inference"]["normal_critical_value"]),
        "primary_method": PRIMARY,
        "variance": candidate["inference"]["variance"],
        "finite_v_rule": candidate["inference"]["finite_v_rule"],
        "center": candidate["inference"]["center"],
        "maximum_finite_v_to_normal_width_ratio": float(
            candidate["inference"]["maximum_finite_v_to_normal_width_ratio"]
        ),
    }
    execution["execution"] = {
        **deepcopy(confirmation["execution"]),
        "maximum_formal_wall_minutes": int(integrated["maximum_formal_wall_minutes"]),
    }
    return execution


def seed_envelope(execution: dict[str, Any], block: dict[str, Any]) -> tuple[int, int]:
    return (
        int(block["random_seed"]),
        int(block["random_seed"])
        + (int(block["sentinel_limit"]) - 1) * int(execution["seed_stride"]["sentinel"])
        + (int(block["replications"]) - 1) * int(execution["seed_stride"]["replication"])
        + max(map(int, execution["seed_offsets"].values())),
    )


def validate_design(
    confirmation: dict[str, Any],
    execution: dict[str, Any],
    parent_config: dict[str, Any],
    mode: str,
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
    truth_manifest_path: Path,
    truth_manifest: dict[str, Any],
    prerequisites: dict[str, Any],
) -> dict[str, bool]:
    integrated = confirmation["integrated_confirmation"]
    blocks = execution["blocks"]
    envelopes = {name: seed_envelope(execution, block) for name, block in blocks.items()}
    formal = blocks["formal"]
    smoke = blocks["smoke"]
    effect_ids = {str(row["cell_id"]) for row in confirmation["effect_confirmation"]["cells"]}
    source_ids = {str(row["name"]) for row in confirmation["source_confirmation"]["scenarios"]}
    target_truth = truth.loc[truth["target"].eq(TARGET)]
    parent_gate = prerequisites["parent_gate"]
    parent_audit = prerequisites["parent_audit"]
    q_gate = prerequisites["q_gate"]
    q_audit = prerequisites["q_audit"]
    checks = {
        "parent_stage5c2d_pass": bool(parent_gate["v3_d7_full_pass"]),
        "parent_stage5c2d_audit": bool(parent_audit["audit_pass"]),
        "hnteg_development_pass": bool(prerequisites["hnteg_gate"]["v3_d10_full_pass"])
        and bool(prerequisites["hnteg_audit"]["audit_pass"]),
        "role_confirmation_pass": bool(prerequisites["role_gate"]["role_confirmation_pass"])
        and bool(prerequisites["role_audit"]["audit_pass"]),
        "effect_confirmation_pass": bool(prerequisites["effect_gate"]["effect_confirmation_pass"])
        and bool(prerequisites["effect_audit"]["audit_pass"]),
        "source_confirmation_pass": bool(prerequisites["source_gate"]["source_confirmation_pass"])
        and bool(prerequisites["source_audit"]["audit_pass"]),
        "q_integrity_complete": bool(q_gate["integrity_pass"]),
        "q_independent_audit": bool(q_audit["audit_pass"]),
        "prerequisite_hashes": all(
            _manifest_hashes_match(path, record, field)
            for path, record, field in prerequisites["manifest_checks"]
        ),
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_source_hashes": _manifest_hashes_match(
            truth_manifest_path, truth_manifest, "source_sha256"
        ),
        "truth_output_hashes": _manifest_hashes_match(
            truth_manifest_path, truth_manifest, "output_sha256"
        ),
        "target_frozen": confirmation["target"] == execution["inference"]["target"] == TARGET,
        "candidate_exact": confirmation["candidate_name"] == PRIMARY
        and confirmation["candidate"]["role_method"] == "v3_protected_maxcal_joint_rescue"
        and confirmation["candidate"]["source_method"] == "hs_iut_omt"
        and confirmation["candidate"]["architectures"] == [ANCHOR, HISTORY],
        "parent_role_interface_frozen": execution["role_interface"] == parent_config["role_interface"],
        "factorized_frozen": execution["factorized"] == confirmation["candidate"]["factorized"],
        "target_shift_frozen": execution["target_shift"]
        == {"deltas": confirmation["candidate"]["deltas"], **confirmation["candidate"]["hnteg"]},
        "sentinels_exact": len(integrated["sentinels"]) == 6
        and len({str(row["sentinel_id"]) for row in integrated["sentinels"]}) == 6
        and all(str(row["effect_cell"]) in effect_ids for row in integrated["sentinels"])
        and all(str(row["source_scenario"]) in source_ids for row in integrated["sentinels"]),
        "mechanism_groups_balanced": sorted(
            next(
                source["expected_state"]
                for source in confirmation["source_confirmation"]["scenarios"]
                if source["name"] == sentinel["source_scenario"]
            )
            for sentinel in integrated["sentinels"]
        )
        == ["FAIL", "FAIL", "PASS", "PASS", "UNCERTAIN", "UNCERTAIN"],
        "truth_complete": len(target_truth) == 6
        and not target_truth.duplicated("sentinel_id").any()
        and set(target_truth["sentinel_id"])
        == {str(row["sentinel_id"]) for row in integrated["sentinels"]},
        "truth_budget": int(truth_manifest["truth_random_seed"])
        == int(integrated["truth_random_seed"])
        and int(truth_manifest["truth_monte_carlo_n"])
        == int(integrated["truth_monte_carlo_n"]),
        "smoke_budget": int(smoke["sentinel_limit"]) == 1
        and int(smoke["replications"]) == 1
        and int(smoke["selection_n_per_source"]) == 600
        and int(smoke["estimation_n_per_source"]) == 600
        and int(smoke["delete_groups"]) == 4
        and int(smoke["multiplier_draws"]) == 499,
        "formal_budget": int(formal["sentinel_limit"]) == 6
        and int(formal["replications"]) == 15
        and int(formal["selection_n_per_source"]) == 2000
        and int(formal["estimation_n_per_source"]) == 2000
        and int(formal["delete_groups"]) == 12
        and int(formal["multiplier_draws"]) == 9999,
        "formal_task_budget": int(formal["sentinel_limit"]) * int(formal["replications"]) == 90,
        "formal_refit_budget": 90 * 2 * int(formal["delete_groups"]) == 2160,
        "new_blocks_disjoint": util.disjoint(envelopes["smoke"], envelopes["formal"]),
        "seeds_uint32": max(value[1] for value in envelopes.values()) <= 2**32 - 1,
        "checkpoint_enabled": bool(confirmation["checkpointing"]["enabled"])
        and bool(confirmation["checkpointing"]["atomic_per_task"])
        and bool(confirmation["checkpointing"]["resume_requires_config_and_runner_hash_match"]),
        "checkpoint_inside_project": (
            ROOT / confirmation["checkpointing"]["directory"]
        ).resolve().is_relative_to(ROOT),
        "output_inside_project": (
            ROOT / confirmation["output_directory"]
        ).resolve().is_relative_to(ROOT),
        "three_fold_crossfit": int(execution["crossfit_folds"]) == 3,
        "workers": int(execution["execution"]["workers"]) == 4,
        "wall_limit": int(execution["execution"]["maximum_formal_wall_minutes"]) == 300,
        "long_run_threshold": int(
            execution["execution"]["long_run_visible_5h_limit_threshold_percent"]
        )
        == 10,
        "downstream_closed": not any(
            bool(confirmation[name])
            for name in (
                "v3_top_tier_methodological_candidate",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "mode_known": mode in blocks,
    }
    for variable, expected in execution["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"integrated confirmation design validation failed: {failed}")
    return checks


def _hnteg_selection(
    target: pd.DataFrame,
    assignments: np.ndarray,
    include_precision_s: bool,
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
    behavior_seed: int,
) -> dict[str, Any]:
    target = apply_precision_role(target, include_precision_s)
    endpoints, q_rows = crossfit_q_architecture_components(
        target,
        assignments,
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )
    behavior, behavior_rows = crossfit_behavior_matrix(
        target, assignments, execution["target_shift"], int(behavior_seed)
    )
    converged = bool(
        q_rows["outcome_converged"].astype(bool).all()
        and behavior_rows["converged"].astype(bool).all()
    )
    selector, shift_rows = select_history_endpoint(
        target,
        assignments,
        endpoints,
        behavior,
        stage2["fixed_policy"],
        execution["target_shift"],
        converged,
    )
    selected_architecture = HISTORY if float(selector["selected_alpha"]) == 1.0 else ANCHOR
    return {
        "selector": selector,
        "selected_architecture": selected_architecture,
        "q_rows": q_rows,
        "behavior_rows": behavior_rows,
        "shift_rows": shift_rows,
    }


def _complete_selection(
    selection_source: pd.DataFrame,
    selection_target: pd.DataFrame,
    observed_source: pd.DataFrame,
    observed_target: pd.DataFrame,
    selection_assignments: np.ndarray,
    scenario: dict[str, Any],
    stage2: dict[str, Any],
    stage1: dict[str, Any],
    role_config: dict[str, Any],
    oracle_roles: pd.DataFrame,
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    source_multiplier_seed: int,
    role_seed: int,
    selection_q_seed: int,
    behavior_seed: int,
) -> dict[str, Any]:
    result = stage5c2d._selection_pipeline(
        selection_source,
        selection_target,
        observed_source,
        observed_target,
        scenario,
        stage2,
        stage1,
        role_config,
        oracle_roles,
        stage4,
        stage4b,
        execution,
        block,
        int(source_multiplier_seed),
        int(role_seed),
    )
    hnteg = _hnteg_selection(
        selection_target,
        selection_assignments,
        bool(result["include_precision_s"]),
        stage2,
        execution,
        int(selection_q_seed),
        int(behavior_seed),
    )
    result.update(hnteg)
    return result


def _effect_fit(
    target: pd.DataFrame,
    source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    target = apply_precision_role(target, bool(selection["include_precision_s"]))
    source = apply_precision_role(source, bool(selection["include_precision_s"]))
    auxiliary = source if bool(selection["final_source_borrowing"]) else None
    return crossfit_selected_q_contrast_with_auxiliary(
        target,
        assignments,
        auxiliary,
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )


def _selection_safety(selection: dict[str, Any]) -> dict[str, int | bool]:
    q_rows = selection["q_rows"]
    behavior = selection["behavior_rows"]
    selector = selection["selector"]
    history_q = q_rows.loc[q_rows["architecture"].eq(HISTORY)]
    return {
        "source_models_converged": bool(
            selection["components"]["source_models_converged"].astype(bool).all()
        ),
        "source_response_models_converged": bool(
            selection["components"]["response_models_converged"].astype(bool).all()
        ),
        "source_history_only_violations": int(selection["source_history_only_violations"]),
        "source_outcome_access_violations": int(selection["source_outcome_access_violations"]),
        "role_integrity_pass": bool(selection["role_integrity"]["integrity_pass"]),
        "role_history_only_violations": int(selection["role_metrics"]["history_only_violations"]),
        "q_selection_nonconvergence": int((~q_rows["outcome_converged"].astype(bool)).sum()),
        "behavior_nonconvergence": int((~behavior["converged"].astype(bool)).sum()),
        "q_selection_history_violations": int((~history_q["observed_history_retained"].astype(bool)).sum()),
        "q_selection_oracle_use": int(q_rows["oracle_u_used"].astype(bool).sum()),
        "q_selection_outcome_access": int(q_rows["effect_evaluation_outcome_columns_read"].sum()),
        "behavior_history_violations": int(
            (~behavior["history_only"].astype(bool)).sum()
            + behavior["contains_treatment_induced_k"].astype(bool).sum()
        ),
        "selection_truth_or_oracle_use": int(
            bool(selector["selection_uses_truth"])
            or bool(selector["selection_uses_oracle_u"])
            or bool(selector["selection_uses_dgp_structure_label"])
        ),
        "borrowing_rule_violation": int(
            bool(selection["final_source_borrowing"])
            != (
                str(selection["decision"]["gate_state"]) == "PASS"
                and bool(selection["role_core_complete"])
            )
        ),
    }


def _refit_row(
    deleted_source: str,
    group: int,
    estimate: float,
    selection: dict[str, Any],
    diagnostics: pd.DataFrame,
    full_selection: dict[str, Any],
    row_counts: dict[str, int],
) -> dict[str, Any]:
    safety = _selection_safety(selection)
    selector = selection["selector"]
    selected = str(selection["selected_architecture"])
    return {
        "deleted_source": deleted_source,
        "deleted_group": int(group),
        "estimate": float(estimate),
        **row_counts,
        "source_gate_rerun": True,
        "dynamic_roles_rerun": True,
        "precision_interface_rerun": True,
        "borrowing_decision_rerun": True,
        "hnteg_selection_rerun": True,
        "selected_q_estimation_rerun": True,
        "source_gate_state": str(selection["decision"]["gate_state"]),
        "source_gate_action": str(selection["decision"]["source_action"]),
        "source_component_rows": int(len(selection["components"])),
        "source_component_signature": str(selection["source_component_signature"]),
        "role_assignment_rows": int(len(selection["role_records"])),
        "role_signature": str(selection["role_signature"]),
        "role_core_complete": bool(selection["role_core_complete"]),
        "include_precision_s": bool(selection["include_precision_s"]),
        "final_source_borrowing": bool(selection["final_source_borrowing"]),
        "selected_architecture": selected,
        "selected_alpha": float(selector["selected_alpha"]),
        "selection_reason": str(selector["selection_reason"]),
        "history_non_equivalence_pass": bool(selector["history_non_equivalence_pass"]),
        "weight_brake_pass": bool(selector["weight_brake_pass"]),
        "convergence_brake_pass": bool(selector["convergence_brake_pass"]),
        "raw_weight_p99": float(selector["raw_weight_p99"]),
        "capped_weight_fraction": float(selector["capped_weight_fraction"]),
        "source_gate_switched_from_full": str(selection["decision"]["gate_state"])
        != str(full_selection["decision"]["gate_state"]),
        "role_switched_from_full": str(selection["role_signature"])
        != str(full_selection["role_signature"]),
        "precision_switched_from_full": bool(selection["include_precision_s"])
        != bool(full_selection["include_precision_s"]),
        "borrowing_switched_from_full": bool(selection["final_source_borrowing"])
        != bool(full_selection["final_source_borrowing"]),
        "architecture_switched_from_full": selected
        != str(full_selection["selected_architecture"]),
        "effect_q_rows": int(len(diagnostics)),
        "effect_q_nonconvergence": int((~diagnostics["outcome_converged"].astype(bool)).sum()),
        "effect_history_violations": int(
            0 if selected == ANCHOR else (~diagnostics["observed_history_retained"].astype(bool)).sum()
        ),
        "effect_oracle_use": int(diagnostics["oracle_u_used"].astype(bool).sum()),
        "effect_outcome_access": int(diagnostics["evaluation_outcome_columns_read"].sum()),
        "effect_source_training_rows": int(diagnostics["source_training_rows"].max()),
        **safety,
    }


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        execution,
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
        sentinel,
        sentinel_index,
        cell,
        scenario,
        replication,
        truth_record,
    ) = payload
    offsets = execution["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(sentinel_index) * int(execution["seed_stride"]["sentinel"])
        + int(replication) * int(execution["seed_stride"]["replication"])
    )
    seeds = {name: base_seed + int(value) for name, value in offsets.items()}
    selection_n = int(block["selection_n_per_source"])
    estimation_n = int(block["estimation_n_per_source"])
    groups = int(block["delete_groups"])

    def simulate(n: int, seed_name: str, environment: str) -> pd.DataFrame:
        return _sanitize(
            simulate_v3_stage5b_factorial_source_dgp(
                n,
                seeds[seed_name],
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                scenario,
                environment,
                parent_source["treatment_policy_shift"],
            )
        )

    selection_source = simulate(selection_n, "selection_source", "discovery")
    selection_target = simulate(selection_n, "selection_target", "test")
    estimation_source = simulate(estimation_n, "estimation_source", "discovery")
    estimation_target = simulate(estimation_n, "estimation_target", "test")
    observed_source = _sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_source,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "discovery"
            ),
            seeds["selection_observation_source"],
        )
    )
    observed_target = _sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_target,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "test"
            ),
            seeds["selection_observation_target"],
        )
    )
    oracle_roles = pd.DataFrame(oracle_role_records)
    selection_assignments = stage5c2d.fold_assignments(
        len(selection_target), int(execution["crossfit_folds"]), seeds["selection_fold"]
    )
    estimation_assignments = stage5c2d.fold_assignments(
        len(estimation_target), int(execution["crossfit_folds"]), seeds["estimation_fold"]
    )
    full_selection = _complete_selection(
        selection_source,
        selection_target,
        observed_source,
        observed_target,
        selection_assignments,
        scenario,
        stage2,
        stage1,
        role_config,
        oracle_roles,
        stage4,
        stage4b,
        execution,
        block,
        seeds["source_multiplier"],
        seeds["role"],
        seeds["selection_q_fit"],
        seeds["behavior_fit"],
    )
    full_values, full_q = _effect_fit(
        estimation_target,
        estimation_source,
        estimation_assignments,
        full_selection,
        stage2,
        execution,
        seeds["estimation_q_fit"],
    )

    selection_target_groups = balanced_group_assignments(
        len(selection_target), groups, seeds["selection_target_delete_group"]
    )
    selection_source_groups = balanced_group_assignments(
        len(selection_source), groups, seeds["selection_source_delete_group"]
    )
    estimation_target_groups = balanced_group_assignments(
        len(estimation_target), groups, seeds["estimation_target_delete_group"]
    )
    estimation_source_groups = balanced_group_assignments(
        len(estimation_source), groups, seeds["estimation_source_delete_group"]
    )

    refit_rows: list[dict[str, Any]] = []
    target_estimates: list[float] = []
    source_estimates: list[float] = []
    for deleted_source in ("target", "source"):
        for group in range(groups):
            if deleted_source == "target":
                keep_selection_target = selection_target_groups != group
                keep_selection_source = np.ones(len(selection_source), dtype=bool)
                keep_estimation_target = estimation_target_groups != group
                keep_estimation_source = np.ones(len(estimation_source), dtype=bool)
            else:
                keep_selection_target = np.ones(len(selection_target), dtype=bool)
                keep_selection_source = selection_source_groups != group
                keep_estimation_target = np.ones(len(estimation_target), dtype=bool)
                keep_estimation_source = estimation_source_groups != group
            selected = _complete_selection(
                selection_source.loc[keep_selection_source].reset_index(drop=True),
                selection_target.loc[keep_selection_target].reset_index(drop=True),
                observed_source.loc[keep_selection_source].reset_index(drop=True),
                observed_target.loc[keep_selection_target].reset_index(drop=True),
                selection_assignments[keep_selection_target],
                scenario,
                stage2,
                stage1,
                role_config,
                oracle_roles,
                stage4,
                stage4b,
                execution,
                block,
                seeds["source_multiplier"],
                seeds["role"],
                seeds["selection_q_fit"],
                seeds["behavior_fit"],
            )
            refit_target = estimation_target.loc[keep_estimation_target].reset_index(drop=True)
            refit_source = estimation_source.loc[keep_estimation_source].reset_index(drop=True)
            values, diagnostics = _effect_fit(
                refit_target,
                refit_source,
                estimation_assignments[keep_estimation_target],
                selected,
                stage2,
                execution,
                seeds["estimation_q_fit"],
            )
            value = float(values.mean())
            (target_estimates if deleted_source == "target" else source_estimates).append(value)
            refit_rows.append(
                _refit_row(
                    deleted_source,
                    group,
                    value,
                    selected,
                    diagnostics,
                    full_selection,
                    {
                        "selection_source_rows": int(keep_selection_source.sum()),
                        "selection_target_rows": int(keep_selection_target.sum()),
                        "estimation_source_rows": int(keep_estimation_source.sum()),
                        "estimation_target_rows": int(keep_estimation_target.sum()),
                    },
                )
            )

    target_variance = _delete_group_variance(np.asarray(target_estimates))
    source_variance = _delete_group_variance(np.asarray(source_estimates))
    variance = float(target_variance + source_variance)
    refit_se = float(np.sqrt(max(variance, 0.0)))
    estimate = float(full_values.mean())
    naive_se = float(full_values.std(ddof=1) / np.sqrt(len(full_values)))
    normal = float(execution["inference"]["normal_critical_value"])
    inference = {
        "estimate": estimate,
        "naive_se": naive_se,
        "naive_ci_lower": estimate - normal * naive_se,
        "naive_ci_upper": estimate + normal * naive_se,
        "target_delete_group_variance": target_variance,
        "source_delete_group_variance": source_variance,
        "refit_variance": variance,
        "refit_se": refit_se,
        "refit_ci_lower": estimate - normal * refit_se,
        "refit_ci_upper": estimate + normal * refit_se,
        "target_delete_groups": groups,
        "source_delete_groups": groups,
    }
    finite = finite_v_refit_interval(inference, float(execution["inference"]["alpha"]))
    manual_df = float(
        variance**2
        / (
            target_variance**2 / float(groups - 1)
            + source_variance**2 / float(groups - 1)
        )
    )
    manual_critical = float(
        t.ppf(1.0 - float(execution["inference"]["alpha"]) / 2.0, manual_df)
    )
    truth = float(truth_record["truth"])
    common = {
        "sentinel_id": str(sentinel["sentinel_id"]),
        "effect_cell": str(cell["cell_id"]),
        "source_scenario": str(scenario["name"]),
        "source_expected_state": str(scenario["expected_state"]),
        "mechanism_group": str(scenario["expected_state"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "target": TARGET,
    }
    inference_row = {
        **common,
        "truth": truth,
        "truth_mc_se": float(truth_record["mc_se"]),
        **inference,
        **finite,
        "error": estimate - truth,
        "naive_covered": bool(inference["naive_ci_lower"] <= truth <= inference["naive_ci_upper"]),
        "refit_normal_covered": bool(inference["refit_ci_lower"] <= truth <= inference["refit_ci_upper"]),
        "finite_v_covered": bool(finite["finite_v_ci_lower"] <= truth <= finite["finite_v_ci_upper"]),
        "finite_v_width": float(finite["finite_v_ci_upper"] - finite["finite_v_ci_lower"]),
        "refit_normal_width": float(inference["refit_ci_upper"] - inference["refit_ci_lower"]),
        "selected_architecture": str(full_selection["selected_architecture"]),
        "source_gate_state": str(full_selection["decision"]["gate_state"]),
        "final_source_borrowing": bool(full_selection["final_source_borrowing"]),
    }
    selector = full_selection["selector"]
    source_profile = environment_profile(scenario, "discovery")
    target_profile = environment_profile(scenario, "test")
    selection_row = {
        **common,
        "source_gate_state": str(full_selection["decision"]["gate_state"]),
        "source_gate_action": str(full_selection["decision"]["source_action"]),
        "source_gate_reason": str(full_selection["decision"]["gate_reason"]),
        "role_core_complete": bool(full_selection["role_core_complete"]),
        "missing_role_core": str(full_selection["missing_role_core"]),
        "include_precision_s": bool(full_selection["include_precision_s"]),
        "precision_s_role": str(full_selection["precision_s_role"]),
        "final_source_borrowing": bool(full_selection["final_source_borrowing"]),
        "selected_architecture": str(full_selection["selected_architecture"]),
        "selected_alpha": float(selector["selected_alpha"]),
        "selection_reason": str(selector["selection_reason"]),
        "history_non_equivalence_pass": bool(selector["history_non_equivalence_pass"]),
        "mean_target_shift": float(selector["mean_target_shift"]),
        "target_shift_standard_error": float(selector["target_shift_standard_error"]),
        "target_shift_lower_bound": float(selector["target_shift_lower_bound"]),
        "weight_brake_pass": bool(selector["weight_brake_pass"]),
        "convergence_brake_pass": bool(selector["convergence_brake_pass"]),
        "raw_weight_p99": float(selector["raw_weight_p99"]),
        "capped_weight_fraction": float(selector["capped_weight_fraction"]),
        "selection_uses_truth": bool(selector["selection_uses_truth"]),
        "selection_uses_oracle_u": bool(selector["selection_uses_oracle_u"]),
        "selection_uses_dgp_structure_label": bool(selector["selection_uses_dgp_structure_label"]),
        "role_history_only_violations": int(full_selection["role_metrics"]["history_only_violations"]),
        "role_confounder_recall": float(full_selection["role_metrics"]["confounder_recall"]),
        "role_harmful_exclusion_rate": float(full_selection["role_metrics"]["harmful_exclusion_rate"]),
        "role_macro_f1": float(full_selection["role_metrics"]["macro_f1"]),
        "source_component_signature": str(full_selection["source_component_signature"]),
        "role_signature": str(full_selection["role_signature"]),
        "source_c_mean_parameter": float(source_profile["c_mean"]),
        "target_c_mean_parameter": float(target_profile["c_mean"]),
        "target_u_mean_parameter": float(target_profile["u_mean"]),
        "target_treatment_policy_fraction": float(target_profile["treatment_policy_fraction"]),
        "latent_state_loading": float(target_profile["latent_state_loading"]),
    }
    source_components = [
        {**common, **row} for row in full_selection["components"].to_dict("records")
    ]
    role_assignments = [
        {**common, **row} for row in full_selection["role_records"].to_dict("records")
    ]
    selection_q_rows = [
        {**common, **row} for row in full_selection["q_rows"].to_dict("records")
    ]
    behavior_rows = [
        {**common, **row} for row in full_selection["behavior_rows"].to_dict("records")
    ]
    shift_rows = [
        {**common, **row} for row in full_selection["shift_rows"].to_dict("records")
    ]
    full_q_rows = [{**common, **row} for row in full_q.to_dict("records")]
    refit_frame = pd.DataFrame(refit_rows)
    refit_output = [{**common, **row} for row in refit_rows]
    full_safety = _selection_safety(full_selection)
    formula_errors = {
        "variance_component_identity_error": abs(variance - target_variance - source_variance),
        "se_variance_identity_error": abs(refit_se**2 - variance),
        "finite_point_identity_error": abs(float(finite["finite_v_estimate"]) - estimate),
        "finite_se_identity_error": abs(float(finite["finite_v_refit_se"]) - refit_se),
        "finite_df_formula_error": abs(float(finite["finite_v_effective_df"]) - manual_df),
        "finite_critical_formula_error": abs(float(finite["finite_v_critical_value"]) - manual_critical),
        "finite_lower_formula_error": abs(
            float(finite["finite_v_ci_lower"]) - (estimate - manual_critical * refit_se)
        ),
        "finite_upper_formula_error": abs(
            float(finite["finite_v_ci_upper"]) - (estimate + manual_critical * refit_se)
        ),
    }
    task_integrity = {
        **common,
        "source_component_rows": int(len(source_components)),
        "role_assignment_rows": int(len(role_assignments)),
        "selection_q_rows": int(len(selection_q_rows)),
        "behavior_rows": int(len(behavior_rows)),
        "shift_rows": int(len(shift_rows)),
        "full_q_rows": int(len(full_q_rows)),
        "refit_rows": int(len(refit_rows)),
        "target_refit_rows": int(refit_frame["deleted_source"].eq("target").sum()),
        "source_refit_rows": int(refit_frame["deleted_source"].eq("source").sum()),
        "source_gate_refit_reruns": int(refit_frame["source_gate_rerun"].sum()),
        "role_refit_reruns": int(refit_frame["dynamic_roles_rerun"].sum()),
        "hnteg_refit_reruns": int(refit_frame["hnteg_selection_rerun"].sum()),
        "estimation_refit_reruns": int(refit_frame["selected_q_estimation_rerun"].sum()),
        "source_model_failures": int(not full_safety["source_models_converged"])
        + int((~refit_frame["source_models_converged"].astype(bool)).sum()),
        "source_response_model_failures": int(not full_safety["source_response_models_converged"])
        + int((~refit_frame["source_response_models_converged"].astype(bool)).sum()),
        "role_integrity_failures": int(not full_safety["role_integrity_pass"])
        + int((~refit_frame["role_integrity_pass"].astype(bool)).sum()),
        "selection_q_nonconvergence": int(full_safety["q_selection_nonconvergence"])
        + int(refit_frame["q_selection_nonconvergence"].sum()),
        "behavior_nonconvergence": int(full_safety["behavior_nonconvergence"])
        + int(refit_frame["behavior_nonconvergence"].sum()),
        "effect_q_nonconvergence": int((~full_q["outcome_converged"].astype(bool)).sum())
        + int(refit_frame["effect_q_nonconvergence"].sum()),
        "history_only_violations": int(full_safety["source_history_only_violations"])
        + int(full_safety["role_history_only_violations"])
        + int(full_safety["q_selection_history_violations"])
        + int(full_safety["behavior_history_violations"])
        + int(0 if full_selection["selected_architecture"] == ANCHOR else (~full_q["observed_history_retained"].astype(bool)).sum())
        + int(refit_frame[["source_history_only_violations", "role_history_only_violations", "q_selection_history_violations", "behavior_history_violations", "effect_history_violations"]].sum().sum()),
        "truth_or_oracle_selection_violations": int(full_safety["selection_truth_or_oracle_use"])
        + int(refit_frame["selection_truth_or_oracle_use"].sum()),
        "oracle_u_use": int(full_safety["q_selection_oracle_use"])
        + int(full_q["oracle_u_used"].astype(bool).sum())
        + int(refit_frame[["q_selection_oracle_use", "effect_oracle_use"]].sum().sum()),
        "effect_evaluation_outcome_access": int(full_safety["q_selection_outcome_access"])
        + int(full_q["evaluation_outcome_columns_read"].sum())
        + int(refit_frame[["q_selection_outcome_access", "effect_outcome_access"]].sum().sum()),
        "source_outcome_access": int(full_safety["source_outcome_access_violations"])
        + int(refit_frame["source_outcome_access_violations"].sum()),
        "borrowing_rule_violations": int(full_safety["borrowing_rule_violation"])
        + int(refit_frame["borrowing_rule_violation"].sum()),
        "forbidden_columns_after_drop": int(
            sum(len(set(FORBIDDEN_COLUMNS).intersection(frame.columns)) for frame in (selection_source, selection_target, estimation_source, estimation_target))
        ),
        "nonfinite_inference": int(
            not np.isfinite(
                [estimate, naive_se, refit_se, target_variance, source_variance, finite["finite_v_effective_df"], finite["finite_v_critical_value"], finite["finite_v_ci_lower"], finite["finite_v_ci_upper"]]
            ).all()
        ),
        "nonpositive_refit_se": int(refit_se <= 0.0),
        "patient_trajectory_written": False,
        "hidden_u_written": False,
        **formula_errors,
    }
    return {
        "inference": [inference_row],
        "selection": [selection_row],
        "source_components": source_components,
        "role_assignments": role_assignments,
        "selection_q_diagnostics": selection_q_rows,
        "behavior_diagnostics": behavior_rows,
        "shift_diagnostics": shift_rows,
        "full_q_diagnostics": full_q_rows,
        "refits": refit_output,
        "task_integrity": [task_integrity],
    }


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_replication_inner(payload)
    return task_id, result, float(time.time() - started)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _validate_checkpoint_result(result: dict[str, Any], groups: int) -> None:
    if set(result) != set(FRAME_NAMES):
        raise AssertionError("integrated checkpoint frame schema mismatch")
    expected = {
        "inference": 1,
        "selection": 1,
        "selection_q_diagnostics": 6,
        "behavior_diagnostics": 9,
        "shift_diagnostics": 4,
        "full_q_diagnostics": 3,
        "refits": 2 * int(groups),
        "task_integrity": 1,
    }
    if any(len(result[name]) != count for name, count in expected.items()):
        raise AssertionError("integrated checkpoint aggregate row counts mismatch")
    if len(result["source_components"]) <= 0 or len(result["role_assignments"]) <= 0:
        raise AssertionError("integrated checkpoint missing source/role aggregates")
    integrity = result["task_integrity"][0]
    if bool(integrity["patient_trajectory_written"]) or bool(integrity["hidden_u_written"]):
        raise AssertionError("integrated checkpoint contains patient/oracle output")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_sha256: str,
    runner_sha256: str,
    groups: int,
) -> None:
    _validate_checkpoint_result(result, groups)
    envelope = {
        "schema": "v3_confirmation_integrated_aggregate_v1",
        "task_id": task_id,
        "config_sha256": config_sha256,
        "runner_sha256": runner_sha256,
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "task_elapsed_seconds": float(elapsed),
        "result": result,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(envelope, handle, sort_keys=True, default=_json_default)
    os.replace(temporary, path)


def _read_checkpoint(
    path: Path,
    task_id: str,
    config_sha256: str,
    runner_sha256: str,
    groups: int,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "schema": envelope.get("schema") == "v3_confirmation_integrated_aggregate_v1",
        "task_id": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_sha256,
        "runner": envelope.get("runner_sha256") == runner_sha256,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid integrated checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_checkpoint_result(result, groups)
    return result, float(envelope["task_elapsed_seconds"])


def _clopper_pearson(successes: int, trials: int) -> tuple[float, float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return lower, upper


def _performance_row(group_type: str, group: str, frame: pd.DataFrame) -> dict[str, Any]:
    errors = frame["error"].to_numpy(dtype=float)
    successes = int(frame["finite_v_covered"].astype(bool).sum())
    lower, upper = _clopper_pearson(successes, len(frame))
    mean_se = float(frame["refit_se"].mean())
    error_sd = float(np.std(errors, ddof=1)) if len(frame) > 1 else np.nan
    return {
        "group_type": group_type,
        "group": group,
        "tasks": int(len(frame)),
        "finite_v_covered": successes,
        "finite_v_coverage": float(successes / len(frame)),
        "coverage_exact_lower": lower,
        "coverage_exact_upper": upper,
        "bias": float(errors.mean()),
        "absolute_bias": float(abs(errors.mean())),
        "error_sd": error_sd,
        "mean_refit_se": mean_se,
        "sd_to_se_ratio": float(error_sd / mean_se),
        "absolute_bias_to_mean_se": float(abs(errors.mean()) / mean_se),
        "mean_naive_se": float(frame["naive_se"].mean()),
        "mean_se_ratio_vs_naive": float(mean_se / frame["naive_se"].mean()),
        "normal_coverage": float(frame["refit_normal_covered"].astype(bool).mean()),
        "naive_coverage": float(frame["naive_covered"].astype(bool).mean()),
        "mean_finite_v_width": float(frame["finite_v_width"].mean()),
        "mean_normal_width": float(frame["refit_normal_width"].mean()),
        "history_selection_rate": float(frame["selected_architecture"].eq(HISTORY).mean()),
        "source_borrowing_rate": float(frame["final_source_borrowing"].astype(bool).mean()),
    }


def build_performance(inference: pd.DataFrame) -> pd.DataFrame:
    rows = [_performance_row("overall", "overall", inference)]
    for column, group_type in (
        ("sentinel_id", "sentinel"),
        ("mechanism_group", "mechanism_group"),
        ("selected_architecture", "selected_architecture"),
    ):
        rows.extend(
            _performance_row(group_type, str(group), frame)
            for group, frame in inference.groupby(column, sort=True)
        )
    return pd.DataFrame(rows)


def build_selection_summary(selection: pd.DataFrame, refits: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sentinel, frame in selection.groupby("sentinel_id", sort=True):
        task_refits = refits.loc[refits["sentinel_id"].eq(sentinel)]
        rows.append(
            {
                "sentinel_id": str(sentinel),
                "tasks": int(len(frame)),
                "expected_state": str(frame["source_expected_state"].iloc[0]),
                "pass_rate": float(frame["source_gate_state"].eq("PASS").mean()),
                "fail_rate": float(frame["source_gate_state"].eq("FAIL").mean()),
                "uncertain_rate": float(frame["source_gate_state"].eq("UNCERTAIN").mean()),
                "borrowing_rate": float(frame["final_source_borrowing"].astype(bool).mean()),
                "history_selection_rate": float(frame["selected_architecture"].eq(HISTORY).mean()),
                "precision_s_rate": float(frame["include_precision_s"].astype(bool).mean()),
                "minimum_confounder_recall": float(frame["role_confounder_recall"].min()),
                "maximum_harmful_exclusion": float(frame["role_harmful_exclusion_rate"].max()),
                "refit_source_gate_switch_rate": float(task_refits["source_gate_switched_from_full"].astype(bool).mean()),
                "refit_role_switch_rate": float(task_refits["role_switched_from_full"].astype(bool).mean()),
                "refit_precision_switch_rate": float(task_refits["precision_switched_from_full"].astype(bool).mean()),
                "refit_borrowing_switch_rate": float(task_refits["borrowing_switched_from_full"].astype(bool).mean()),
                "refit_architecture_switch_rate": float(task_refits["architecture_switched_from_full"].astype(bool).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_integrity(
    confirmation: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
    effective_resource_seconds: float,
) -> dict[str, Any]:
    tasks = int(block["sentinel_limit"]) * int(block["replications"])
    groups = int(block["delete_groups"])
    keys = ["sentinel_id", "replication"]
    duplicate_specs = {
        "inference": keys,
        "selection": keys,
        "source_components": keys + ["component", "channel"],
        "role_assignments": keys + ["decision_time", "variable"],
        "selection_q_diagnostics": keys + ["architecture", "fold"],
        "behavior_diagnostics": keys + ["stage", "fold"],
        "shift_diagnostics": keys + ["row_type", "fold"],
        "full_q_diagnostics": keys + ["fold"],
        "refits": keys + ["deleted_source", "deleted_group"],
        "task_integrity": keys,
    }
    duplicates = {
        name: int(frames[name].duplicated(columns).sum())
        for name, columns in duplicate_specs.items()
    }
    task = frames["task_integrity"]
    inference = frames["inference"]
    safety_columns = [
        "source_model_failures",
        "source_response_model_failures",
        "role_integrity_failures",
        "selection_q_nonconvergence",
        "behavior_nonconvergence",
        "effect_q_nonconvergence",
        "history_only_violations",
        "truth_or_oracle_selection_violations",
        "oracle_u_use",
        "effect_evaluation_outcome_access",
        "source_outcome_access",
        "borrowing_rule_violations",
        "forbidden_columns_after_drop",
        "nonfinite_inference",
        "nonpositive_refit_se",
    ]
    formula_columns = [
        "variance_component_identity_error",
        "se_variance_identity_error",
        "finite_point_identity_error",
        "finite_se_identity_error",
        "finite_df_formula_error",
        "finite_critical_formula_error",
        "finite_lower_formula_error",
        "finite_upper_formula_error",
    ]
    facts = {
        "expected_tasks": tasks,
        "observed_tasks": int(len(task)),
        "observed_inference_rows": int(len(frames["inference"])),
        "observed_selection_rows": int(len(frames["selection"])),
        "observed_selection_q_rows": int(len(frames["selection_q_diagnostics"])),
        "observed_behavior_rows": int(len(frames["behavior_diagnostics"])),
        "observed_shift_rows": int(len(frames["shift_diagnostics"])),
        "observed_full_q_rows": int(len(frames["full_q_diagnostics"])),
        "observed_refit_rows": int(len(frames["refits"])),
        "duplicate_rows": duplicates,
        "safety_violations": {name: int(task[name].sum()) for name in safety_columns},
        "maximum_formula_error": float(task[formula_columns].to_numpy(dtype=float).max()),
        "maximum_finite_v_to_normal_width_ratio": float(
            inference["finite_v_to_normal_width_ratio"].max()
        ),
        "finite_v_coverage_reconstruction_violations": int(
            (
                inference["finite_v_covered"].astype(bool)
                != (
                    (inference["finite_v_ci_lower"] <= inference["truth"])
                    & (inference["truth"] <= inference["finite_v_ci_upper"])
                )
            ).sum()
        ),
        "patient_or_hidden_output": int(
            task[["patient_trajectory_written", "hidden_u_written"]]
            .astype(bool)
            .sum()
            .sum()
        ),
        "effective_resource_seconds": float(effective_resource_seconds),
    }
    checks = {
        "design": all(design_checks.values()),
        "task_count": facts["observed_tasks"] == tasks
        and facts["observed_inference_rows"] == tasks
        and facts["observed_selection_rows"] == tasks,
        "full_fit_counts": facts["observed_selection_q_rows"] == tasks * 6
        and facts["observed_behavior_rows"] == tasks * 9
        and facts["observed_shift_rows"] == tasks * 4
        and facts["observed_full_q_rows"] == tasks * 3,
        "refit_counts": facts["observed_refit_rows"] == tasks * 2 * groups
        and task["refit_rows"].eq(2 * groups).all()
        and task["target_refit_rows"].eq(groups).all()
        and task["source_refit_rows"].eq(groups).all(),
        "whole_pipeline_rerun_counts": task["source_gate_refit_reruns"].eq(2 * groups).all()
        and task["role_refit_reruns"].eq(2 * groups).all()
        and task["hnteg_refit_reruns"].eq(2 * groups).all()
        and task["estimation_refit_reruns"].eq(2 * groups).all(),
        "unique_keys": sum(duplicates.values()) == 0,
        "source_and_role_rows": bool(
            (task["source_component_rows"] > 0).all()
            and (task["role_assignment_rows"] > 0).all()
        ),
        "safety": sum(facts["safety_violations"].values()) == 0,
        "formula_recalculation": facts["maximum_formula_error"]
        <= float(confirmation["gates"]["maximum_formula_error"]),
        "finite_width": tasks == 1
        or facts["maximum_finite_v_to_normal_width_ratio"]
        <= float(execution["inference"]["maximum_finite_v_to_normal_width_ratio"]),
        "coverage_identity": facts["finite_v_coverage_reconstruction_violations"] == 0,
        "no_patient_or_hidden": facts["patient_or_hidden_output"] == 0,
        "wall_time": tasks == 1
        or effective_resource_seconds
        <= 60.0 * float(execution["execution"]["maximum_formal_wall_minutes"]),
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
    performance: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    scientific: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    if mode == "formal":
        gates = confirmation["gates"]
        overall = performance.loc[performance["group_type"].eq("overall")].iloc[0]
        sentinels = performance.loc[performance["group_type"].eq("sentinel")]
        mechanisms = performance.loc[
            performance["group_type"].eq("mechanism_group")
        ]
        metrics = {
            "overall_coverage": float(overall["finite_v_coverage"]),
            "minimum_sentinel_coverage": float(sentinels["finite_v_coverage"].min()),
            "minimum_mechanism_sd_to_se": float(mechanisms["sd_to_se_ratio"].min()),
            "maximum_mechanism_sd_to_se": float(mechanisms["sd_to_se_ratio"].max()),
            "maximum_mechanism_absolute_bias_to_se": float(
                mechanisms["absolute_bias_to_mean_se"].max()
            ),
            "mean_refit_to_naive_se_ratio": float(overall["mean_se_ratio_vs_naive"]),
        }
        scientific = {
            "overall_coverage": float(gates["d7_coverage_lower"])
            <= metrics["overall_coverage"]
            <= float(gates["d7_coverage_upper"]),
            "sentinel_coverage": bool(
                sentinels["finite_v_coverage"].between(
                    float(gates["d7_minimum_sentinel_coverage"]),
                    float(gates["d7_maximum_sentinel_coverage"]),
                    inclusive="both",
                ).all()
            ),
            "mechanism_sd_to_se": bool(
                len(mechanisms) == 3
                and mechanisms["sd_to_se_ratio"].between(
                    float(gates["d7_minimum_sd_to_se"]),
                    float(gates["d7_maximum_sd_to_se"]),
                    inclusive="both",
                ).all()
            ),
            "mechanism_bias_to_se": bool(
                len(mechanisms) == 3
                and mechanisms["absolute_bias_to_mean_se"].le(
                    float(gates["d7_maximum_absolute_bias_to_se"])
                ).all()
            ),
            "se_inflation_vs_naive": metrics["mean_refit_to_naive_se_ratio"]
            >= float(gates["d7_minimum_refit_to_naive_se_ratio"]),
        }
    scientific = {name: bool(value) for name, value in scientific.items()}
    integrity_pass = bool(integrity["integrity_pass"])
    d7_pass = bool(mode == "formal" and integrity_pass and all(scientific.values()))
    return {
        "stage": "V3_Confirmation_Integrated",
        "mode": mode,
        "smoke_pass": bool(mode == "smoke" and integrity_pass),
        "d7_confirmation_pass": d7_pass,
        "integrated_confirmation_pass": d7_pass,
        "integrity_pass": integrity_pass,
        "scientific_checks": scientific,
        "metrics": metrics,
        "integrity_checks": integrity["checks"],
        "top_tier_candidate_open": False,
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
        raise SystemExit("formal integrated confirmation requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = _load(config_path)
    parent_config_path = ROOT / "configs/v3_stage5c2d_full_source_cc_str_inference_v1.json"
    parent_config = _load(parent_config_path)
    execution = build_execution_config(confirmation, parent_config)
    stage2_path = ROOT / confirmation["stage2_config"]
    stage1_path = ROOT / confirmation["stage1_config"]
    role_config_path = ROOT / confirmation["role_threshold_config"]
    stage4_path = ROOT / confirmation["stage4_config"]
    stage4b_path = ROOT / confirmation["stage4b_config"]
    base_path = ROOT / confirmation["base_dgp_config"]
    oracle_path = ROOT / confirmation["oracle_roles_path"]
    stage2 = _load(stage2_path)
    stage1 = _load(stage1_path)
    role_config = _load(role_config_path)
    stage4 = _load(stage4_path)
    stage4b = _load(stage4b_path)
    base_dgp = _load(base_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_parent_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_parent_path)
    oracle_roles = pd.read_csv(oracle_path)

    output_root = ROOT / confirmation["output_directory"]
    truth_path = output_root / "truth/integrated_truth.csv"
    truth_integrity_path = output_root / "truth/integrated_truth_integrity.json"
    truth_manifest_path = output_root / "truth/integrated_truth_manifest.json"
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)

    parent_gate_path = ROOT / confirmation["parent_development"]["stage5c2d_gate"]
    parent_audit_path = ROOT / confirmation["parent_development"]["stage5c2d_audit"]
    parent_manifest_path = ROOT / confirmation["parent_development"]["stage5c2d_manifest"]
    hnteg_gate_path = ROOT / confirmation["parent_development"]["stage5d7_gate"]
    hnteg_audit_path = ROOT / confirmation["parent_development"]["stage5d7_audit"]
    hnteg_manifest_path = ROOT / confirmation["parent_development"]["stage5d7_manifest"]
    role_gate_path = output_root / "role/formal/v3_confirmation_role_gate.json"
    role_audit_path = output_root / "posthoc_audit/role_formal_independent_recalculation.json"
    role_manifest_path = output_root / "role/formal/run_manifest.json"
    effect_gate_path = output_root / "effect/formal/v3_confirmation_effect_gate.json"
    effect_audit_path = output_root / "posthoc_audit/effect_formal_independent_recalculation.json"
    effect_manifest_path = output_root / "effect/formal/run_manifest.json"
    source_gate_path = output_root / "source/formal/v3_confirmation_source_gate.json"
    source_audit_path = output_root / "posthoc_audit/source_formal_independent_recalculation.json"
    source_manifest_path = output_root / "source/formal/run_manifest.json"
    q_gate_path = output_root / "q/formal/v3_confirmation_q_gate.json"
    q_audit_path = output_root / "posthoc_audit/q/independent_recalculation_formal.json"
    q_manifest_path = output_root / "q/formal/run_manifest.json"
    parent_manifest = _load(parent_manifest_path)
    hnteg_manifest = _load(hnteg_manifest_path)
    role_manifest = _load(role_manifest_path)
    effect_manifest = _load(effect_manifest_path)
    source_manifest = _load(source_manifest_path)
    q_manifest = _load(q_manifest_path)
    prerequisites = {
        "parent_gate": _load(parent_gate_path),
        "parent_audit": _load(parent_audit_path),
        "hnteg_gate": _load(hnteg_gate_path),
        "hnteg_audit": _load(hnteg_audit_path),
        "role_gate": _load(role_gate_path),
        "role_audit": _load(role_audit_path),
        "effect_gate": _load(effect_gate_path),
        "effect_audit": _load(effect_audit_path),
        "source_gate": _load(source_gate_path),
        "source_audit": _load(source_audit_path),
        "q_gate": _load(q_gate_path),
        "q_audit": _load(q_audit_path),
        "manifest_checks": [
            (path, manifest, field)
            for path, manifest in (
                (parent_manifest_path, parent_manifest),
                (hnteg_manifest_path, hnteg_manifest),
                (role_manifest_path, role_manifest),
                (effect_manifest_path, effect_manifest),
                (source_manifest_path, source_manifest),
                (q_manifest_path, q_manifest),
            )
            for field in ("source_sha256", "output_sha256")
        ],
    }
    design_checks = validate_design(
        confirmation,
        execution,
        parent_config,
        args.mode,
        truth,
        truth_integrity,
        truth_manifest_path,
        truth_manifest,
        prerequisites,
    )

    integrated = confirmation["integrated_confirmation"]
    block = execution["blocks"][args.mode]
    sentinels = integrated["sentinels"][: int(block["sentinel_limit"])]
    effect_cells = {
        str(row["cell_id"]): row for row in confirmation["effect_confirmation"]["cells"]
    }
    source_scenarios = {
        str(row["name"]): row for row in confirmation["source_confirmation"]["scenarios"]
    }
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
        cell = effect_cells[str(sentinel["effect_cell"])]
        scenario = source_scenarios[str(sentinel["source_scenario"])]
        for replication in range(int(block["replications"])):
            task_id = f"s{sentinel_index:02d}_r{replication:03d}"
            records.append(
                (
                    task_id,
                    (
                        execution,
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
                        sentinel,
                        sentinel_index,
                        cell,
                        scenario,
                        replication,
                        truth_index.loc[str(sentinel["sentinel_id"])].to_dict(),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    config_fingerprint = _sha256(config_path)
    runner_fingerprint = _sha256(runner_path)
    checkpoint_dir = (
        ROOT / confirmation["checkpointing"]["directory"] / "integrated" / args.mode
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in FRAME_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = _read_checkpoint(
                checkpoint,
                task_id,
                config_fingerprint,
                runner_fingerprint,
                int(block["delete_groups"]),
            )
            for name in FRAME_NAMES:
                collected[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(execution["execution"]["workers"])
    print(
        f"V3 confirmation integrated {args.mode}: tasks={len(records)}, "
        f"resumed={resumed}, pending={len(pending)}, G={block['delete_groups']}, "
        f"whole_pipeline_refits/task={2 * int(block['delete_groups'])}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                checkpoint = checkpoint_dir / f"{task_id}.json.gz"
                _write_checkpoint(
                    checkpoint,
                    task_id,
                    result,
                    elapsed,
                    config_fingerprint,
                    runner_fingerprint,
                    int(block["delete_groups"]),
                )
                for name in FRAME_NAMES:
                    collected[name].extend(result[name])
                task_times[task_id] = elapsed
                if completed % max(1, min(5, len(pending) // 18)) == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )
    invocation_elapsed = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every integrated task has a validated checkpoint")
    estimated_parallel_wall = float(sum(task_times.values()) / workers)
    effective_resource_seconds = max(invocation_elapsed, estimated_parallel_wall)

    output_dir = output_root / "integrated" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_preference = [
        "sentinel_id",
        "replication",
        "component",
        "channel",
        "decision_time",
        "variable",
        "architecture",
        "stage",
        "row_type",
        "fold",
        "deleted_source",
        "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_confirmation_integrated_{name}.csv", index=False)

    performance = build_performance(frames["inference"])
    selection_summary = build_selection_summary(frames["selection"], frames["refits"])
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
    gate = build_gate(confirmation, args.mode, performance, integrity)
    performance.to_csv(
        output_dir / "v3_confirmation_integrated_performance.csv", index=False
    )
    selection_summary.to_csv(
        output_dir / "v3_confirmation_integrated_selection_summary.csv", index=False
    )
    integrity_path = output_dir / "v3_confirmation_integrated_integrity.json"
    gate_path = output_dir / "v3_confirmation_integrated_gate.json"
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
        ROOT / "V3_CONFIRMATION_INTEGRATED_IMPLEMENTATION_AUDIT.md",
        parent_config_path,
        parent_gate_path,
        parent_audit_path,
        parent_manifest_path,
        hnteg_gate_path,
        hnteg_audit_path,
        hnteg_manifest_path,
        role_gate_path,
        role_audit_path,
        role_manifest_path,
        effect_gate_path,
        effect_audit_path,
        effect_manifest_path,
        source_gate_path,
        source_audit_path,
        source_manifest_path,
        q_gate_path,
        q_audit_path,
        q_manifest_path,
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
        stage2_path,
        stage1_path,
        role_config_path,
        stage4_path,
        stage4b_path,
        parent_source_path,
        observation_parent_path,
        base_path,
        oracle_path,
        runner_path,
        ROOT / "scripts/run_v3_stage5c2d_full_source_cc_str_inference.py",
        ROOT / "src/estimation/v3_hnteg_auxiliary.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_honest_refit_inference.py",
        ROOT / "src/estimation/v3_history_retentive_refit_inference.py",
        ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    execution_contract_sha256 = hashlib.sha256(
        json.dumps(execution, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "stage": "V3_Confirmation_Integrated",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": invocation_elapsed,
        "estimated_parallel_wall_seconds": estimated_parallel_wall,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": int(len(records)),
        "whole_pipeline_refits_per_task": int(2 * int(block["delete_groups"])),
        "total_whole_pipeline_refits": int(len(records) * 2 * int(block["delete_groups"])),
        "resumed_tasks": int(resumed),
        "new_tasks": int(len(pending)),
        "formal_runtime_authorized": bool(args.mode != "formal" or args.authorize_formal),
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
