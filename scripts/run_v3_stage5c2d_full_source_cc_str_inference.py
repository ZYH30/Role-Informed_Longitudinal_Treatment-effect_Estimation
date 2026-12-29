#!/usr/bin/env python3
"""Run frozen Stage-5C.2D selection-aware full-source CC-STR inference."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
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

from scripts import run_v3_stage5a_honest_refit_inference as stage5a  # noqa: E402
from scripts import run_v3_stage5b_d7_development as stage5b  # noqa: E402
from scripts import run_v3_stage5b1_finite_v_development as stage5b1  # noqa: E402
from scripts import run_v3_stage5c_full_source_inference_stress as stage5c  # noqa: E402
from scripts.run_fixed_target_propensity_benchmark import (  # noqa: E402
    fold_assignments,
)
from scripts.run_v3_stage2_bias_variance import _v3_role_map  # noqa: E402
from src.estimation.v3_calibration_constrained_sequential_risk import (  # noqa: E402
    METHOD_CC_STR,
)
from src.estimation.v3_cc_str_refit_inference import (  # noqa: E402
    crossfit_cc_str_contrast_with_auxiliary,
)
from src.estimation.v3_finite_v_refit_inference import (  # noqa: E402
    NORMAL_975,
    finite_v_refit_interval,
    satterthwaite_degrees_of_freedom,
)
from src.estimation.v3_history_retentive_refit_inference import (  # noqa: E402
    PRIMARY_MODE,
    _delete_group_variance,
)
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    apply_precision_role,
    balanced_group_assignments,
)
from src.roles.v2_competitor_selectors import role_and_safety_metrics  # noqa: E402
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    environment_profile,
    simulate_v3_stage5b_factorial_source_dgp,
)


KEYS = stage5b.KEYS
EXPECTED_SOURCE_SCENARIOS = stage5c.EXPECTED_SOURCE_SCENARIOS
BRAKE_FIELDS = [
    "alpha_brake_pass",
    "uncertainty_brake_pass",
    "fold_brake_pass",
    "bias_brake_pass",
    "weight_brake_pass",
    "convergence_brake_pass",
    "log_loss_brake_pass",
    "brier_brake_pass",
    "value_stability_brake_pass",
]
FORBIDDEN_SIMULATION_COLUMNS = [
    "U_hidden",
    "g0",
    "g1",
    "g2",
    "outcome_probability",
]
UINT32_MAX = 2**32 - 1


def resolved(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def load_json(path: str | Path) -> dict[str, Any]:
    return stage5b.load_unique_json(path)


def _manifest_entries(
    manifest: dict[str, Any], field: str
) -> dict[str, str]:
    aliases = {
        "source_sha256": "source_hashes",
        "output_sha256": "output_hashes",
    }
    key = field if field in manifest else aliases[field]
    return {str(path): str(value) for path, value in manifest[key].items()}


def _manifest_hashes_match(
    manifest: dict[str, Any],
    field: str,
    output_base: Path | None = None,
) -> bool:
    for relative, expected in _manifest_entries(manifest, field).items():
        path = resolved(relative)
        if not path.is_file() and output_base is not None:
            path = output_base / relative
        if not path.is_file() or stage5b.sha256(path) != expected:
            return False
    return True


def _pipeline_seed_envelope(
    block: dict[str, Any], stride: dict[str, Any], offsets: dict[str, Any], scenarios: int
) -> tuple[int, int]:
    lower = int(block["random_seed"])
    upper = (
        lower
        + 3 * int(stride["cell"])
        + (int(scenarios) - 1) * int(stride["source_scenario"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, offsets.values()))
    )
    return lower, upper


def _component_seed_envelope(
    block: dict[str, Any], config: dict[str, Any], scenarios: int
) -> tuple[int, int]:
    cells = len(block.get("cell_ids", [0, 1, 2, 3]))
    lower = int(block["random_seed"])
    upper = (
        lower
        + (cells - 1) * int(config["seed_stride"]["cell"])
        + (int(scenarios) - 1) * int(config["seed_stride"]["source_scenario"])
        + (int(block["replications"]) - 1)
        * int(config["seed_stride"]["replication"])
        + max(map(int, config["seed_offsets"].values()))
    )
    return lower, upper


def _disjoint(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[1] < second[0] or second[1] < first[0]


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _task_label(payload: tuple[Any, ...]) -> str:
    cell = payload[11]
    scenario = payload[13]
    replication = int(payload[15])
    return (
        f"{str(cell['cell_id'])}__{str(scenario['name'])}"
        f"__r{replication:03d}"
    )


def _checkpoint_path(
    checkpoint_root: Path, payload: tuple[Any, ...]
) -> Path:
    return checkpoint_root / f"{_task_label(payload)}.json.gz"


def _write_checkpoint(
    destination: Path,
    task_label: str,
    result: dict[str, list[dict[str, Any]]],
    config_hash: str,
    runner_hash: str,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    wrapper = {
        "schema": "v3_stage5c2d_aggregate_checkpoint_v1",
        "task_label": task_label,
        "config_sha256": config_hash,
        "runner_sha256": runner_hash,
        "patient_level_trajectories_persisted": False,
        "result": result,
    }
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}"
    )
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(
            wrapper,
            handle,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        handle.write("\n")
    os.replace(temporary, destination)


def _read_checkpoint(
    source: Path,
    task_label: str,
    config_hash: str,
    runner_hash: str,
) -> dict[str, list[dict[str, Any]]]:
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        wrapper = json.load(handle)
    checks = {
        "schema": wrapper.get("schema")
        == "v3_stage5c2d_aggregate_checkpoint_v1",
        "task_label": wrapper.get("task_label") == task_label,
        "config_hash": wrapper.get("config_sha256") == config_hash,
        "runner_hash": wrapper.get("runner_sha256") == runner_hash,
        "aggregate_only": not bool(
            wrapper.get("patient_level_trajectories_persisted", True)
        ),
        "result_mapping": isinstance(wrapper.get("result"), dict),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"stale or invalid checkpoint {source}: {failed}")
    return wrapper["result"]


def validate_design(
    config: dict[str, Any],
    mode: str,
    c2a_config: dict[str, Any],
    c2a_gate: dict[str, Any],
    c2a_audit: dict[str, Any],
    c2a_manifest: dict[str, Any],
    c2c_config: dict[str, Any],
    c2c_gate: dict[str, Any],
    c2c_audit: dict[str, Any],
    c2c_manifest: dict[str, Any],
    failed_config: dict[str, Any],
    failed_gate: dict[str, Any],
    failed_audit: dict[str, Any],
    failed_manifest: dict[str, Any],
    truth_gate: dict[str, Any],
    truth_manifest: dict[str, Any],
    parent5b: dict[str, Any],
    stage4: dict[str, Any],
) -> dict[str, bool]:
    block = config["blocks"][mode]
    reference = failed_config["blocks"][mode]
    frozen_block_fields = [
        "selection_n_per_source",
        "estimation_n_per_source",
        "replications",
        "delete_groups",
        "multiplier_draws",
    ]
    stage4_names = [str(row["name"]) for row in stage4["scenarios"]]
    current_envelopes = {
        name: _pipeline_seed_envelope(
            value,
            config["seed_stride"],
            config["seed_offsets"],
            len(config["source_scenarios"]),
        )
        for name, value in config["blocks"].items()
    }
    prior_envelopes = [
        _pipeline_seed_envelope(
            value,
            c2a_config["seed_stride"],
            c2a_config["seed_offsets"],
            len(c2a_config["source_scenarios"]),
        )
        for value in c2a_config["blocks"].values()
    ]
    prior_envelopes.extend(
        _component_seed_envelope(
            value, c2c_config, len(c2c_config["source_scenarios"])
        )
        for value in c2c_config["blocks"].values()
    )
    prior_envelopes.extend(
        _pipeline_seed_envelope(
            value,
            parent5b["seed_stride"],
            parent5b["seed_offsets"],
            len(failed_config["source_scenarios"]),
        )
        for value in failed_config["blocks"].values()
    )
    pipeline_flags = config["whole_pipeline_refit"]
    checkpointing = config["checkpointing"]
    coverage_members = [
        item for group in config["coverage_groups"].values() for item in group
    ]
    checks = {
        "parent_c2a_pass": bool(c2a_gate["stage5c2a_inference_reachability_pass"]),
        "parent_c2a_integrity": bool(c2a_gate["integrity_pass"]),
        "parent_c2a_audit": bool(c2a_audit["audit_pass"]),
        "parent_c2a_source_hashes": _manifest_hashes_match(
            c2a_manifest, "source_sha256"
        ),
        "parent_c2a_output_hashes": _manifest_hashes_match(
            c2a_manifest, "output_sha256"
        ),
        "parent_c2c_component_pass": bool(c2c_gate["cc_str_component_pilot_pass"]),
        "parent_c2c_full_source_open": bool(c2c_gate["stage5c2d_full_source_open"]),
        "parent_c2c_integrity": bool(c2c_gate["integrity_pass"]),
        "parent_c2c_audit": bool(c2c_audit["audit_pass"]),
        "parent_c2c_source_hashes": _manifest_hashes_match(
            c2c_manifest, "source_sha256"
        ),
        "parent_c2c_output_hashes": _manifest_hashes_match(
            c2c_manifest,
            "output_sha256",
            resolved(config["parent_stage5c2c_manifest"]).parent,
        ),
        "failed_stage5c_remains_failed": not bool(
            failed_gate["stage5c_full_source_stress_pass"]
        ),
        "failed_stage5c_integrity": bool(failed_gate["integrity_pass"]),
        "failed_stage5c_audit": bool(failed_audit["audit_pass"]),
        "failed_stage5c_source_hashes": _manifest_hashes_match(
            failed_manifest, "source_sha256"
        ),
        "failed_stage5c_output_hashes": _manifest_hashes_match(
            failed_manifest, "output_sha256"
        ),
        "truth_adequacy": bool(truth_gate["truth_adequacy_pass"]),
        "truth_source_hashes": _manifest_hashes_match(
            truth_manifest, "source_sha256"
        ),
        "truth_output_hashes": _manifest_hashes_match(
            truth_manifest, "output_sha256"
        ),
        "truth_reused": config["truth_path"] == failed_config["truth_path"],
        "full_source_grid_exact": config["source_scenarios"]
        == stage4_names
        == EXPECTED_SOURCE_SCENARIOS,
        "coverage_partition_exact": sorted(coverage_members)
        == sorted(EXPECTED_SOURCE_SCENARIOS)
        and len(coverage_members) == len(set(coverage_members)),
        "coverage_groups_frozen": config["coverage_groups"]
        == failed_config["coverage_groups"],
        "source_action_groups_frozen": config["source_action_groups"]
        == failed_config["source_action_groups"],
        "scientific_gates_frozen": config["stress_gates"]
        == failed_config["stress_gates"],
        "terminal_q_frozen": config["terminal_q"] == c2a_config["terminal_q"],
        "terminal_q_matches_component": config["terminal_q"]["mode"]
        == c2c_config["terminal_q"]["mode"]
        == PRIMARY_MODE,
        "factorized_frozen": config["factorized"]
        == c2a_config["factorized"]
        == c2c_config["factorized"],
        "target_risk_frozen": config["target_risk"] == c2c_config["target_risk"],
        "fixed_target": config["inference"]["target"]
        == config["finite_v_inference"]["target"]
        == failed_config["finite_v_inference"]["target"],
        "fixed_deltas": list(map(float, config["inference"]["deltas"]))
        == list(map(float, c2c_config["target_risk"]["deltas"])),
        "finite_alpha_frozen": np.isclose(
            float(config["finite_v_inference"]["alpha"]),
            float(failed_config["finite_v_inference"]["alpha"]),
        ),
        "finite_normal_critical_frozen": np.isclose(
            float(config["finite_v_inference"]["normal_critical_value"]),
            float(failed_config["finite_v_inference"]["normal_critical_value"]),
        ),
        "finite_width_bound_frozen": np.isclose(
            float(config["finite_v_inference"]["maximum_width_ratio_vs_normal"]),
            float(failed_config["finite_v_inference"]["maximum_width_ratio_vs_normal"]),
        ),
        "two_phase_same_stratum_delete": bool(
            pipeline_flags["selection_and_estimation_same_stratum_deleted"]
        ),
        "observation_realized_once": bool(
            pipeline_flags["observation_realized_once_before_deletion"]
        ),
        "all_selection_components_rerun": all(
            bool(pipeline_flags[name])
            for name in [
                "source_gate_rerun",
                "dynamic_roles_rerun",
                "precision_interface_rerun",
                "borrowing_decision_rerun",
                "cc_str_rerun",
                "transport_and_final_estimation_rerun",
                "source_refits_for_every_task",
            ]
        ),
        "common_random_numbers": config["refit_randomness"]["rule"]
        == "common_algorithm_seeds_across_full_and_delete_group_fits",
        "checkpointing_enabled": bool(checkpointing["enabled"]),
        "checkpoint_aggregate_only": checkpointing["format"]
        == "gzip_json_aggregate_only",
        "checkpoint_atomic": bool(checkpointing["atomic_per_task"]),
        "checkpoint_fingerprint_guard": bool(
            checkpointing["resume_requires_config_and_runner_hash_match"]
        ),
        "checkpoint_inside_project": resolved(
            checkpointing["directory"]
        ).is_relative_to(PROJECT_ROOT),
        "block_fields_frozen": all(
            block[field] == reference[field] for field in frozen_block_fields
        ),
        "smoke_tasks": int(config["blocks"]["smoke"]["replications"]) == 1,
        "stress_tasks": int(config["blocks"]["stress"]["replications"]) == 30,
        "new_blocks_disjoint": _disjoint(
            current_envelopes["smoke"], current_envelopes["stress"]
        ),
        "new_seeds_disjoint_prior": all(
            _disjoint(current, prior)
            for current in current_envelopes.values()
            for prior in prior_envelopes
        ),
        "derived_seed_uint32": max(value[1] for value in current_envelopes.values())
        <= UINT32_MAX,
        "crossfit_folds": int(config["crossfit_folds"]) == 3,
        "workers": int(config["execution"]["workers"]) == 4,
        "output_inside_project": resolved(config["output_directory"]).is_relative_to(
            PROJECT_ROOT
        ),
        "d7_closed_before_results": not bool(config["v3_d7_full_pass"]),
        "stage5d_closed_before_results": not bool(
            config["stage5d_q_inference_stress_open"]
        ),
        "integrated_closed": not bool(config["integrated_confirmation_open"]),
        "clinical_closed": not bool(config["clinical_effect_open"]),
        "external_closed": not bool(config["external_validation_open"]),
        "policy_closed": not bool(config["policy_open"]),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5C.2D design validation failed: {failed}")
    return checks


def _sanitize(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop(columns=FORBIDDEN_SIMULATION_COLUMNS, errors="ignore").copy()


def _frame_signature(frame: pd.DataFrame, sort_columns: list[str]) -> str:
    ordered = frame.sort_values(sort_columns).reset_index(drop=True)
    payload = ordered.to_csv(index=False, float_format="%.17g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_gate_from_observed(
    source_observed: pd.DataFrame,
    target_observed: pd.DataFrame,
    scenario: dict[str, Any],
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
    multiplier_seed: int,
    multiplier_draws: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model = {
        **stage4["model"],
        "crossfit_folds": int(stage4["operating"]["crossfit_folds"]),
    }
    parent = stage5a.evaluate_history_standardized_gate(
        source_observed,
        target_observed,
        model,
        stage5a.HSOMTThresholds(**stage4["qualification"]),
        int(multiplier_draws),
        int(multiplier_seed),
        bool(scenario["history_sufficiency_qualified"]),
    )
    parent_components = parent["component_results"].loc[
        parent["component_results"]["method"].eq(stage5a.PARENT_SOURCE_METHOD)
    ]
    components = stage5a.build_iut_component_results(
        parent_components,
        coverage=float(stage4b["equivalence"]["component_coverage"]),
        parent_method=stage5a.PARENT_SOURCE_METHOD,
        new_method=stage5a.PRIMARY_SOURCE_METHOD,
        expected_critical_value=float(stage4b["equivalence"]["critical_value"]),
    ).merge(parent["diagnostics"], on=["component", "channel"], validate="one_to_one")
    parent_decision = parent["decisions"].set_index("method").loc[
        stage5a.PARENT_SOURCE_METHOD
    ].to_dict()
    parent_decision["method"] = stage5a.PARENT_SOURCE_METHOD
    decision = stage5a.classify_iut_gate(
        parent_decision,
        components,
        qualification=stage4["qualification"],
        coverage=float(stage4b["equivalence"]["component_coverage"]),
        parent_method=stage5a.PARENT_SOURCE_METHOD,
        new_method=stage5a.PRIMARY_SOURCE_METHOD,
    )
    return decision, components


def _selection_pipeline(
    selection_source: pd.DataFrame,
    selection_target: pd.DataFrame,
    observed_source: pd.DataFrame,
    observed_target: pd.DataFrame,
    scenario: dict[str, Any],
    stage2: dict[str, Any],
    stage1: dict[str, Any],
    role_config: dict[str, Any],
    oracle_roles: pd.DataFrame,
    stage4: dict[str, Any],
    stage4b: dict[str, Any],
    config: dict[str, Any],
    block: dict[str, Any],
    source_multiplier_seed: int,
    role_seed: int,
) -> dict[str, Any]:
    decision, components = _source_gate_from_observed(
        observed_source,
        observed_target,
        scenario,
        stage4,
        stage4b,
        source_multiplier_seed,
        int(block["multiplier_draws"]),
    )
    source_pass = str(decision["gate_state"]) == "PASS"
    role_data = (
        stage5a._pool_for_selection(selection_source, selection_target)
        if source_pass
        else selection_target.copy()
    )
    role_data["id"] = np.arange(len(role_data), dtype=int)
    _, safe_map, role_records, nonlinear, role_integrity = _v3_role_map(
        role_data,
        stage2,
        stage1,
        role_config,
        int(role_seed),
    )
    role_metrics, _ = role_and_safety_metrics(role_records, oracle_roles)
    core_complete, missing_core = stage5a._role_core_complete(safe_map, config)
    include_precision_s, precision_role = stage5a._precision_role(
        role_records, str(config["role_interface"]["precision_feature"])
    )
    borrowing = bool(source_pass and core_complete)
    temporal, source_outcome = stage5a._history_violations(components)
    return {
        "decision": decision,
        "components": components,
        "role_records": role_records,
        "nonlinear": nonlinear,
        "role_integrity": role_integrity,
        "role_metrics": role_metrics,
        "role_core_complete": bool(core_complete),
        "missing_role_core": str(missing_core),
        "include_precision_s": bool(include_precision_s),
        "precision_s_role": str(precision_role),
        "final_source_borrowing": borrowing,
        "source_component_signature": _frame_signature(
            components, ["component", "channel"]
        ),
        "role_signature": _frame_signature(
            role_records, ["decision_time", "variable"]
        ),
        "source_history_only_violations": int(temporal),
        "source_outcome_access_violations": int(source_outcome),
    }


def _effect_fit(
    estimation_target: pd.DataFrame,
    estimation_source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    config: dict[str, Any],
    outcome_seed: int,
    behavior_seed: int,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    target = apply_precision_role(
        estimation_target, bool(selection["include_precision_s"])
    )
    source = apply_precision_role(
        estimation_source, bool(selection["include_precision_s"])
    )
    auxiliary = source if bool(selection["final_source_borrowing"]) else None
    return crossfit_cc_str_contrast_with_auxiliary(
        target,
        np.asarray(assignments, dtype=int),
        auxiliary,
        stage2["fixed_policy"],
        config["inference"]["deltas"],
        config["factorized"],
        config["target_risk"],
        int(outcome_seed),
        int(behavior_seed),
    )


def _selector_fields(selector: dict[str, Any]) -> dict[str, Any]:
    fields = {
        "selector_evaluated": bool(selector["selector_evaluated"]),
        "selected_alpha": float(selector["selected_alpha"]),
        "analytic_alpha": float(selector["analytic_alpha"]),
        "departed_from_anchor": bool(selector["departed_from_anchor"]),
        "selection_reason": str(selector["selection_reason"]),
        "full_sequential_score_used": bool(selector["full_sequential_score_used"]),
        "natural_calibration_brake_used": bool(
            selector["natural_calibration_brake_used"]
        ),
        "selection_uses_truth": bool(selector["selection_uses_truth"]),
    }
    fields.update({name: bool(selector[name]) for name in BRAKE_FIELDS})
    return fields


def _refit_record(
    deleted_source: str,
    deleted_group: int,
    value: float,
    selection: dict[str, Any],
    fits: pd.DataFrame,
    behavior: pd.DataFrame,
    risks: pd.DataFrame,
    selector: dict[str, Any],
    full_selection: dict[str, Any],
    selection_source_rows: int,
    selection_target_rows: int,
    estimation_source_rows: int,
    estimation_target_rows: int,
) -> dict[str, Any]:
    decision = selection["decision"]
    selector_fields = _selector_fields(selector)
    return {
        "deleted_source": str(deleted_source),
        "deleted_group": int(deleted_group),
        "estimate": float(value),
        "selection_source_rows": int(selection_source_rows),
        "selection_target_rows": int(selection_target_rows),
        "estimation_source_rows": int(estimation_source_rows),
        "estimation_target_rows": int(estimation_target_rows),
        "q_mode": PRIMARY_MODE,
        "nuisance_selector": "cc_str",
        "source_gate_rerun": True,
        "dynamic_roles_rerun": True,
        "precision_interface_rerun": True,
        "borrowing_decision_rerun": True,
        "nuisance_selection_rerun": True,
        "transport_refit_rerun": True,
        "final_estimation_rerun": True,
        "source_gate_state": str(decision["gate_state"]),
        "source_gate_action": str(decision["source_action"]),
        "source_gate_reason": str(decision["gate_reason"]),
        "source_component_rows": int(len(selection["components"])),
        "source_component_signature": str(selection["source_component_signature"]),
        "source_models_converged": bool(
            selection["components"]["source_models_converged"].astype(bool).all()
        ),
        "source_response_models_converged": bool(
            selection["components"]["response_models_converged"].astype(bool).all()
        ),
        "source_history_only_violations": int(
            selection["source_history_only_violations"]
        ),
        "source_outcome_access_violations": int(
            selection["source_outcome_access_violations"]
        ),
        "role_assignment_rows": int(len(selection["role_records"])),
        "role_signature": str(selection["role_signature"]),
        "role_integrity_pass": bool(selection["role_integrity"]["integrity_pass"]),
        "role_history_only_violations": int(
            selection["role_metrics"]["history_only_violations"]
        ),
        "role_core_complete": bool(selection["role_core_complete"]),
        "missing_role_core": str(selection["missing_role_core"]),
        "include_precision_s": bool(selection["include_precision_s"]),
        "precision_s_role": str(selection["precision_s_role"]),
        "final_source_borrowing": bool(selection["final_source_borrowing"]),
        "source_gate_switched_from_full": str(decision["gate_state"])
        != str(full_selection["decision"]["gate_state"]),
        "role_switched_from_full": str(selection["role_signature"])
        != str(full_selection["role_signature"]),
        "precision_switched_from_full": bool(selection["include_precision_s"])
        != bool(full_selection["include_precision_s"]),
        "borrowing_switched_from_full": bool(selection["final_source_borrowing"])
        != bool(full_selection["final_source_borrowing"]),
        **selector_fields,
        "alpha_switched_from_full": not np.isclose(
            float(selector["selected_alpha"]),
            float(full_selection["selector"]["selected_alpha"]),
            rtol=0.0,
            atol=1e-12,
        ),
        "q_fit_rows": int(len(fits)),
        "behavior_fit_rows": int(len(behavior)),
        "risk_rows": int(len(risks)),
        "maximum_source_training_rows": int(
            fits["source_training_rows"].max()
        ),
        "nonconverged_outcome_fits": int(
            (~fits["outcome_converged"].astype(bool)).sum()
        ),
        "nonconverged_behavior_fits": int(
            0 if behavior.empty else (~behavior["converged"].astype(bool)).sum()
        ),
        "history_retention_violations": int(
            (~fits["observed_history_retained"].astype(bool)).sum()
        ),
        "oracle_u_use_violations": int(fits["oracle_u_used"].astype(bool).sum()),
        "evaluation_outcome_columns_read": int(
            fits["effect_evaluation_outcome_columns_read"].sum()
        ),
    }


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
    groups = int(block["delete_groups"])

    def simulate(n: int, offset: str, environment: str) -> pd.DataFrame:
        return _sanitize(
            simulate_v3_stage5b_factorial_source_dgp(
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
        )

    selection_source = simulate(selection_n, "selection_source", "discovery")
    selection_target = simulate(selection_n, "selection_target", "test")
    estimation_source = simulate(estimation_n, "estimation_source", "discovery")
    estimation_target = simulate(estimation_n, "estimation_target", "test")
    observed_source = _sanitize(
        stage5a.attach_observation_process(
            selection_source,
            stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "discovery"
            ),
            base_seed + int(offsets["selection_observation_source"]),
        )
    )
    observed_target = _sanitize(
        stage5a.attach_observation_process(
            selection_target,
            stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "test"
            ),
            base_seed + int(offsets["selection_observation_target"]),
        )
    )
    oracle_roles = pd.DataFrame(oracle_role_records)
    source_multiplier_seed = base_seed + int(offsets["source_multiplier"])
    role_seed = base_seed + int(offsets["role"])
    outcome_seed = base_seed + int(offsets["outcome_fit"])
    behavior_seed = base_seed + int(offsets["behavior_fit"])

    full_selection = _selection_pipeline(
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
        config,
        block,
        source_multiplier_seed,
        role_seed,
    )
    assignments = fold_assignments(
        len(estimation_target),
        int(config["crossfit_folds"]),
        base_seed + int(offsets["estimation_fold"]),
    )
    full_values, full_fits, full_behavior, full_risks, full_selector = _effect_fit(
        estimation_target,
        estimation_source,
        assignments,
        full_selection,
        stage2,
        config,
        outcome_seed,
        behavior_seed,
    )
    full_selection["selector"] = full_selector

    selection_target_groups = balanced_group_assignments(
        len(selection_target),
        groups,
        base_seed + int(offsets["selection_target_delete_group"]),
    )
    selection_source_groups = balanced_group_assignments(
        len(selection_source),
        groups,
        base_seed + int(offsets["selection_source_delete_group"]),
    )
    estimation_target_groups = balanced_group_assignments(
        len(estimation_target),
        groups,
        base_seed + int(offsets["estimation_target_delete_group"]),
    )
    estimation_source_groups = balanced_group_assignments(
        len(estimation_source),
        groups,
        base_seed + int(offsets["estimation_source_delete_group"]),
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

            refit_selection_source = selection_source.loc[
                keep_selection_source
            ].reset_index(drop=True)
            refit_selection_target = selection_target.loc[
                keep_selection_target
            ].reset_index(drop=True)
            refit_observed_source = observed_source.loc[
                keep_selection_source
            ].reset_index(drop=True)
            refit_observed_target = observed_target.loc[
                keep_selection_target
            ].reset_index(drop=True)
            selection_result = _selection_pipeline(
                refit_selection_source,
                refit_selection_target,
                refit_observed_source,
                refit_observed_target,
                scenario,
                stage2,
                stage1,
                role_config,
                oracle_roles,
                stage4,
                stage4b,
                config,
                block,
                source_multiplier_seed,
                role_seed,
            )
            refit_estimation_target = estimation_target.loc[
                keep_estimation_target
            ].reset_index(drop=True)
            refit_estimation_source = estimation_source.loc[
                keep_estimation_source
            ].reset_index(drop=True)
            values, fits, behavior, risks, selector = _effect_fit(
                refit_estimation_target,
                refit_estimation_source,
                assignments[keep_estimation_target],
                selection_result,
                stage2,
                config,
                outcome_seed,
                behavior_seed,
            )
            value = float(np.mean(values))
            if deleted_source == "target":
                target_estimates.append(value)
            else:
                source_estimates.append(value)
            refit_rows.append(
                _refit_record(
                    deleted_source,
                    group,
                    value,
                    selection_result,
                    fits,
                    behavior,
                    risks,
                    selector,
                    full_selection,
                    len(refit_selection_source),
                    len(refit_selection_target),
                    len(refit_estimation_source),
                    len(refit_estimation_target),
                )
            )

    target_variance = _delete_group_variance(np.asarray(target_estimates))
    source_variance = _delete_group_variance(np.asarray(source_estimates))
    variance = float(target_variance + source_variance)
    refit_se = float(np.sqrt(max(variance, 0.0)))
    estimate = float(np.mean(full_values))
    naive_se = float(np.std(full_values, ddof=1) / np.sqrt(len(full_values)))
    normal_critical = float(config["inference"]["normal_critical_value"])
    inference = {
        "estimate": estimate,
        "naive_se": naive_se,
        "naive_ci_lower": estimate - normal_critical * naive_se,
        "naive_ci_upper": estimate + normal_critical * naive_se,
        "target_delete_group_variance": target_variance,
        "source_delete_group_variance": source_variance,
        "refit_variance": variance,
        "refit_se": refit_se,
        "refit_ci_lower": estimate - normal_critical * refit_se,
        "refit_ci_upper": estimate + normal_critical * refit_se,
        "target_delete_groups": groups,
        "source_delete_groups": groups,
        "q_mode": PRIMARY_MODE,
        "q_architecture_selected_within_replication": False,
        "nuisance_selector": "cc_str",
        "nuisance_selection_rerun_in_full_and_all_refits": True,
        "full_pipeline_selection_rerun_in_all_refits": True,
        "full_fit_selector_evaluated": bool(full_selector["selector_evaluated"]),
        "full_fit_selected_alpha": float(full_selector["selected_alpha"]),
        "full_fit_analytic_alpha": float(full_selector["analytic_alpha"]),
        "full_fit_departed_from_anchor": bool(
            full_selector["departed_from_anchor"]
        ),
        "full_fit_selection_reason": str(full_selector["selection_reason"]),
        "full_fit_selection_uses_truth": bool(full_selector["selection_uses_truth"]),
        "full_fit_nonconverged_outcome_fits": int(
            (~full_fits["outcome_converged"].astype(bool)).sum()
        ),
        "full_fit_nonconverged_behavior_fits": int(
            0
            if full_behavior.empty
            else (~full_behavior["converged"].astype(bool)).sum()
        ),
        "full_fit_history_retention_violations": int(
            (~full_fits["observed_history_retained"].astype(bool)).sum()
        ),
        "full_fit_oracle_u_use_violations": int(
            full_fits["oracle_u_used"].astype(bool).sum()
        ),
        "full_fit_evaluation_outcome_columns_read": int(
            full_fits["effect_evaluation_outcome_columns_read"].sum()
        ),
    }
    finite = finite_v_refit_interval(
        inference, float(config["finite_v_inference"]["alpha"])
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
    truth = float(truth_record["truth"])
    decision = full_selection["decision"]
    estimate_row = {
        **common,
        "target": str(config["finite_v_inference"]["target"]),
        "truth_profile": str(truth_record["truth_profile"]),
        "truth": truth,
        "truth_mc_se": float(truth_record["mc_se"]),
        **inference,
        **finite,
        "error": estimate - truth,
        "naive_coverage_95": bool(
            float(inference["naive_ci_lower"])
            <= truth
            <= float(inference["naive_ci_upper"])
        ),
        "refit_coverage_95": bool(
            float(inference["refit_ci_lower"])
            <= truth
            <= float(inference["refit_ci_upper"])
        ),
        "finite_v_coverage_95": bool(
            float(finite["finite_v_ci_lower"])
            <= truth
            <= float(finite["finite_v_ci_upper"])
        ),
    }
    selection_row = {
        **common,
        "source_expected_state": str(scenario["expected_state"]),
        "source_gate_state": str(decision["gate_state"]),
        "source_gate_reason": str(decision["gate_reason"]),
        "source_action": str(decision["source_action"]),
        "source_pass": str(decision["gate_state"]) == "PASS",
        "role_selection_domain": (
            "source_plus_target"
            if str(decision["gate_state"]) == "PASS"
            else "target_only"
        ),
        "nuisance_selection_domain": "target_crossfit_cc_str",
        "final_source_borrowing": bool(full_selection["final_source_borrowing"]),
        "role_core_complete": bool(full_selection["role_core_complete"]),
        "missing_role_core": str(full_selection["missing_role_core"]),
        "include_precision_s": bool(full_selection["include_precision_s"]),
        "precision_s_role": str(full_selection["precision_s_role"]),
        "raw_selected_nuisance": METHOD_CC_STR,
        "selected_nuisance": METHOD_CC_STR,
        "role_forced_fallback": False,
        "selected_method": METHOD_CC_STR,
        "shared_selected": True,
        "selection_outcomes_used": True,
        "q_architecture_selected_within_replication": False,
        "q_architecture_source": str(config["terminal_q"]["architecture_source"]),
        "role_history_only_violations": int(
            full_selection["role_metrics"]["history_only_violations"]
        ),
        "role_confounder_recall": float(
            full_selection["role_metrics"]["confounder_recall"]
        ),
        "role_harmful_exclusion_rate": float(
            full_selection["role_metrics"]["harmful_exclusion_rate"]
        ),
        "role_macro_f1": float(full_selection["role_metrics"]["macro_f1"]),
        "role_integrity_pass": bool(
            full_selection["role_integrity"]["integrity_pass"]
        ),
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
        "source_component_signature": str(
            full_selection["source_component_signature"]
        ),
        "role_signature": str(full_selection["role_signature"]),
        **_selector_fields(full_selector),
    }
    nuisance_row = {
        **common,
        "method": METHOD_CC_STR,
        "fold": -1,
        "architecture_source": str(config["terminal_q"]["architecture_source"]),
        "architecture_selected_within_replication": False,
        "selection_outcomes_used": True,
        "selection_domain": "target_crossfit_cc_str",
        "full_sequential_score_used": bool(
            full_selector["full_sequential_score_used"]
        ),
        "natural_calibration_brake_used": bool(
            full_selector["natural_calibration_brake_used"]
        ),
        "observed_history_retained": True,
        "oracle_u_used": False,
        "selection_uses_truth": False,
    }
    source_rows = [{**common, **decision}]
    source_component_rows = [
        {**common, **row}
        for row in full_selection["components"].to_dict("records")
    ]
    role_rows = [
        {**common, **row}
        for row in full_selection["role_records"].to_dict("records")
    ]
    nonlinear_rows = [
        {**common, **row}
        for row in full_selection["nonlinear"].to_dict("records")
    ]
    refit_frame = pd.DataFrame(refit_rows)
    refit_output = [{**common, **row} for row in refit_rows]
    fit_output = [{**common, **row} for row in full_fits.to_dict("records")]
    behavior_output = [
        {**common, **row} for row in full_behavior.to_dict("records")
    ]
    risk_output = [{**common, **row} for row in full_risks.to_dict("records")]
    selector_output = [{**common, **selection_row}]
    integrity_row = {
        **common,
        "source_component_rows": int(len(full_selection["components"])),
        "role_assignment_rows": int(len(full_selection["role_records"])),
        "nuisance_provenance_rows": 1,
        "full_fit_q_rows": int(len(full_fits)),
        "full_fit_behavior_rows": int(len(full_behavior)),
        "full_fit_risk_rows": int(len(full_risks)),
        "observed_refit_rows": int(len(refit_rows)),
        "expected_refit_rows": int(2 * groups),
        "target_refit_rows": int(refit_frame["deleted_source"].eq("target").sum()),
        "source_refit_rows": int(refit_frame["deleted_source"].eq("source").sum()),
        "source_gate_refit_reruns": int(refit_frame["source_gate_rerun"].sum()),
        "role_refit_reruns": int(refit_frame["dynamic_roles_rerun"].sum()),
        "cc_str_refit_reruns": int(refit_frame["nuisance_selection_rerun"].sum()),
        "final_estimation_refit_reruns": int(
            refit_frame["final_estimation_rerun"].sum()
        ),
        "source_models_converged": bool(
            full_selection["components"]["source_models_converged"].astype(bool).all()
            and refit_frame["source_models_converged"].astype(bool).all()
        ),
        "source_response_models_converged": bool(
            full_selection["components"]["response_models_converged"]
            .astype(bool)
            .all()
            and refit_frame["source_response_models_converged"].astype(bool).all()
        ),
        "role_integrity_pass": bool(
            full_selection["role_integrity"]["integrity_pass"]
            and refit_frame["role_integrity_pass"].astype(bool).all()
        ),
        "effect_models_converged": bool(
            inference["full_fit_nonconverged_outcome_fits"] == 0
            and inference["full_fit_nonconverged_behavior_fits"] == 0
            and refit_frame["nonconverged_outcome_fits"].sum() == 0
            and refit_frame["nonconverged_behavior_fits"].sum() == 0
        ),
        "estimation_outcome_access_violations": int(
            inference["full_fit_evaluation_outcome_columns_read"]
            + refit_frame["evaluation_outcome_columns_read"].sum()
        ),
        "history_retention_violations": int(
            inference["full_fit_history_retention_violations"]
            + refit_frame["history_retention_violations"].sum()
        ),
        "oracle_u_use_violations": int(
            inference["full_fit_oracle_u_use_violations"]
            + refit_frame["oracle_u_use_violations"].sum()
        ),
        "source_history_only_violations": int(
            full_selection["source_history_only_violations"]
            + refit_frame["source_history_only_violations"].sum()
        ),
        "source_outcome_access_violations": int(
            full_selection["source_outcome_access_violations"]
            + refit_frame["source_outcome_access_violations"].sum()
        ),
        "role_history_only_violations": int(
            full_selection["role_metrics"]["history_only_violations"]
            + refit_frame["role_history_only_violations"].sum()
        ),
        "selection_truth_use_violations": int(
            bool(full_selector["selection_uses_truth"])
            + refit_frame["selection_uses_truth"].astype(bool).sum()
        ),
        "finite_inference": bool(
            np.isfinite(
                [
                    inference["estimate"],
                    inference["naive_se"],
                    inference["refit_se"],
                    target_variance,
                    source_variance,
                    finite["finite_v_effective_df"],
                    finite["finite_v_critical_value"],
                    finite["finite_v_ci_lower"],
                    finite["finite_v_ci_upper"],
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
        "nuisance_diagnostics": [nuisance_row],
        "refits": refit_output,
        "fit_diagnostics": fit_output,
        "behavior_diagnostics": behavior_output,
        "risk_diagnostics": risk_output,
        "selectors": selector_output,
        "integrity": [integrity_row],
    }


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def _selector_semantic_violations(frame: pd.DataFrame) -> dict[str, int]:
    eligible = frame["selector_evaluated"].astype(bool)
    departed = frame["departed_from_anchor"].astype(bool)
    joint_brakes = frame[BRAKE_FIELDS].astype(bool).all(axis=1)
    expected_alpha = np.where(
        departed,
        frame["analytic_alpha"].to_numpy(dtype=float),
        1.0,
    )
    selected_alpha = frame["selected_alpha"].to_numpy(dtype=float)
    eligible_alpha_bad = eligible & ~np.isclose(
        selected_alpha, expected_alpha, rtol=0.0, atol=1e-12
    )
    veto_alpha_bad = (~eligible) & ~np.isclose(
        selected_alpha, 0.0, rtol=0.0, atol=1e-12
    )
    reasons = frame["selection_reason"].astype(str)
    reason_bad = (
        eligible
        & departed
        & ~reasons.eq("joint_evidence_departure")
    ) | (
        eligible
        & ~departed
        & ~reasons.str.startswith("anchor_abstention:")
    ) | (
        ~eligible
        & ~reasons.eq("source_veto_target_only")
    )
    provenance_bad = (
        eligible
        & (
            ~frame["full_sequential_score_used"].astype(bool)
            | ~frame["natural_calibration_brake_used"].astype(bool)
        )
    ) | (
        ~eligible
        & (
            frame["full_sequential_score_used"].astype(bool)
            | frame["natural_calibration_brake_used"].astype(bool)
        )
    )
    return {
        "selector_departure_brake_violations": int(
            (eligible & (departed != joint_brakes)).sum()
        ),
        "selector_alpha_semantic_violations": int(
            eligible_alpha_bad.sum() + veto_alpha_bad.sum()
        ),
        "selector_reason_violations": int(reason_bad.sum()),
        "selector_provenance_violations": int(provenance_bad.sum()),
        "selector_truth_use_violations": int(
            frame["selection_uses_truth"].astype(bool).sum()
        ),
    }


def build_integrity(
    frames: dict[str, pd.DataFrame],
    task_count: int,
    block: dict[str, Any],
    design_checks: dict[str, bool],
    scenarios: list[dict[str, Any]],
    truth: pd.DataFrame,
) -> dict[str, Any]:
    estimates = frames["estimates"]
    selection = frames["selection"]
    components = frames["source_components"]
    roles = frames["role_assignments"]
    nuisance = frames["nuisance_diagnostics"]
    fits = frames["fit_diagnostics"]
    behavior = frames["behavior_diagnostics"]
    risks = frames["risk_diagnostics"]
    selectors = frames["selectors"]
    refits = frames["refits"]
    groups = int(block["delete_groups"])
    selection_n = int(block["selection_n_per_source"])
    estimation_n = int(block["estimation_n_per_source"])
    keys = KEYS

    numeric_estimates = estimates[
        [
            "estimate",
            "truth",
            "error",
            "naive_se",
            "refit_se",
            "target_delete_group_variance",
            "source_delete_group_variance",
            "finite_v_effective_df",
            "finite_v_critical_value",
            "finite_v_ci_lower",
            "finite_v_ci_upper",
        ]
    ].to_numpy(dtype=float)
    numeric_components = components[
        [
            "estimate",
            "standard_error",
            "max_adjusted_p_value",
            "target_history_overlap_fraction",
            "source_weight_ess_fraction",
            "maximum_weighted_absolute_smd",
        ]
    ].to_numpy(dtype=float)
    numeric_refits = refits[
        ["estimate", "selected_alpha", "analytic_alpha"]
    ].to_numpy(dtype=float)

    scenario_map = {str(row["name"]): row for row in scenarios}
    profile_violations = 0
    expected_state_violations = 0
    for row in selection.itertuples(index=False):
        scenario = scenario_map[str(row.source_scenario)]
        source_profile = environment_profile(scenario, "discovery")
        target_profile = environment_profile(scenario, "test")
        expected_state_violations += int(
            str(row.source_expected_state) != str(scenario["expected_state"])
        )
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

    borrowed_tasks = int(selection["final_source_borrowing"].astype(bool).sum())
    expected_fit_rows = int(3 * task_count + 3 * borrowed_tasks)
    expected_behavior_rows = int(9 * borrowed_tasks)
    expected_risk_rows = int(borrowed_tasks)
    expected_refit_rows = int(2 * groups * task_count)
    refit_borrowed = refits["final_source_borrowing"].astype(bool)
    expected_refit_q = np.where(refit_borrowed, 6, 3)
    expected_refit_behavior = np.where(refit_borrowed, 9, 0)
    expected_refit_risk = np.where(refit_borrowed, 1, 0)

    full_selector_semantics = _selector_semantic_violations(selectors)
    refit_selector_semantics = _selector_semantic_violations(refits)
    full_selector_borrowing_mismatch = int(
        np.not_equal(
            selectors["selector_evaluated"].astype(bool).to_numpy(),
            selection["final_source_borrowing"].astype(bool).to_numpy(),
        ).sum()
    )
    refit_selector_borrowing_mismatch = int(
        np.not_equal(
            refits["selector_evaluated"].astype(bool).to_numpy(),
            refit_borrowed.to_numpy(),
        ).sum()
    )
    source_training_semantic_violations = int(
        (
            refit_borrowed
            & (refits["maximum_source_training_rows"].to_numpy(dtype=int) <= 0)
        ).sum()
        + (
            (~refit_borrowed)
            & (refits["maximum_source_training_rows"].to_numpy(dtype=int) != 0)
        ).sum()
    )
    refit_borrowing_rule_violations = int(
        np.not_equal(
            refit_borrowed.to_numpy(),
            (
                refits["source_gate_state"].eq("PASS")
                & refits["role_core_complete"].astype(bool)
            ).to_numpy(),
        ).sum()
    )
    full_borrowing_rule_violations = int(
        np.not_equal(
            selection["final_source_borrowing"].astype(bool).to_numpy(),
            (
                selection["source_gate_state"].eq("PASS")
                & selection["role_core_complete"].astype(bool)
            ).to_numpy(),
        ).sum()
    )

    allowed_selection_deletions = {
        selection_n // groups,
        int(np.ceil(selection_n / groups)),
    }
    allowed_estimation_deletions = {
        estimation_n // groups,
        int(np.ceil(estimation_n / groups)),
    }
    target_rows = refits["deleted_source"].eq("target")
    source_rows = refits["deleted_source"].eq("source")
    deletion_size_violations = int(
        (~(selection_n - refits.loc[target_rows, "selection_target_rows"])
         .isin(allowed_selection_deletions)).sum()
        + (~(estimation_n - refits.loc[target_rows, "estimation_target_rows"])
           .isin(allowed_estimation_deletions)).sum()
        + (~(selection_n - refits.loc[source_rows, "selection_source_rows"])
           .isin(allowed_selection_deletions)).sum()
        + (~(estimation_n - refits.loc[source_rows, "estimation_source_rows"])
           .isin(allowed_estimation_deletions)).sum()
        + (refits.loc[target_rows, "selection_source_rows"] != selection_n).sum()
        + (refits.loc[target_rows, "estimation_source_rows"] != estimation_n).sum()
        + (refits.loc[source_rows, "selection_target_rows"] != selection_n).sum()
        + (refits.loc[source_rows, "estimation_target_rows"] != estimation_n).sum()
    )

    patient_or_hidden_columns = {
        str(column)
        for frame in frames.values()
        for column in frame.columns
        if str(column).lower()
        in {"id", "patient_id", "u_hidden", "g0", "g1", "g2", "outcome_probability"}
    }
    latent = selection.loc[
        selection["source_scenario"].eq("s10_latent_residual_case_mix")
    ]
    all_refit_flags = [
        "source_gate_rerun",
        "dynamic_roles_rerun",
        "precision_interface_rerun",
        "borrowing_decision_rerun",
        "nuisance_selection_rerun",
        "transport_refit_rerun",
        "final_estimation_rerun",
    ]
    integrity: dict[str, Any] = {
        "design_checks": design_checks,
        "design_checks_all": bool(all(design_checks.values())),
        "expected_tasks": int(task_count),
        "observed_estimate_rows": int(len(estimates)),
        "observed_selection_rows": int(len(selection)),
        "observed_selector_rows": int(len(selectors)),
        "expected_source_component_rows": int(6 * task_count),
        "observed_source_component_rows": int(len(components)),
        "expected_role_assignment_rows": int(21 * task_count),
        "observed_role_assignment_rows": int(len(roles)),
        "expected_nuisance_provenance_rows": int(task_count),
        "observed_nuisance_provenance_rows": int(len(nuisance)),
        "expected_full_fit_rows": expected_fit_rows,
        "observed_full_fit_rows": int(len(fits)),
        "expected_behavior_fit_rows": expected_behavior_rows,
        "observed_behavior_fit_rows": int(len(behavior)),
        "expected_risk_rows": expected_risk_rows,
        "observed_risk_rows": int(len(risks)),
        "expected_refit_rows": expected_refit_rows,
        "observed_refit_rows": int(len(refits)),
        "expected_target_refits": int(groups * task_count),
        "observed_target_refits": int(target_rows.sum()),
        "expected_source_refits": int(groups * task_count),
        "observed_source_refits": int(source_rows.sum()),
        "duplicate_estimate_keys": int(estimates.duplicated(keys).sum()),
        "duplicate_selection_keys": int(selection.duplicated(keys).sum()),
        "duplicate_selector_keys": int(selectors.duplicated(keys).sum()),
        "duplicate_component_keys": int(
            components.duplicated(keys + ["component"]).sum()
        ),
        "duplicate_role_keys": int(
            roles.duplicated(keys + ["decision_time", "variable"]).sum()
        ),
        "duplicate_nuisance_keys": int(
            nuisance.duplicated(keys + ["method", "fold"]).sum()
        ),
        "duplicate_fit_keys": int(
            fits.duplicated(keys + ["channel", "fold"]).sum()
        ),
        "duplicate_behavior_keys": int(
            behavior.duplicated(keys + ["stage", "fold"]).sum()
        ),
        "duplicate_risk_keys": int(
            risks.duplicated(keys + ["row_type"]).sum()
        ),
        "duplicate_refit_keys": int(
            refits.duplicated(keys + ["deleted_source", "deleted_group"]).sum()
        ),
        "nonfinite_estimate_values": int((~np.isfinite(numeric_estimates)).sum()),
        "nonfinite_source_values": int((~np.isfinite(numeric_components)).sum()),
        "nonfinite_refit_values": int((~np.isfinite(numeric_refits)).sum()),
        "source_history_only_violations": int(
            frames["integrity"]["source_history_only_violations"].sum()
        ),
        "source_outcome_access_violations": int(
            frames["integrity"]["source_outcome_access_violations"].sum()
        ),
        "role_history_only_violations": int(
            frames["integrity"]["role_history_only_violations"].sum()
        ),
        "estimation_outcome_access_violations": int(
            frames["integrity"]["estimation_outcome_access_violations"].sum()
        ),
        "history_retention_violations": int(
            frames["integrity"]["history_retention_violations"].sum()
        ),
        "oracle_u_use_violations": int(
            frames["integrity"]["oracle_u_use_violations"].sum()
        ),
        "selection_truth_use_violations": int(
            frames["integrity"]["selection_truth_use_violations"].sum()
        ),
        "estimate_q_mode_violations": int(
            (~estimates["q_mode"].eq(PRIMARY_MODE)).sum()
        ),
        "fit_q_mode_violations": int((~fits["mode"].eq(PRIMARY_MODE)).sum()),
        "refit_q_mode_violations": int((~refits["q_mode"].eq(PRIMARY_MODE)).sum()),
        "fit_history_retention_violations": int(
            (~fits["observed_history_retained"].astype(bool)).sum()
        ),
        "fit_oracle_u_use_violations": int(fits["oracle_u_used"].astype(bool).sum()),
        "architecture_selection_violations": int(
            selection["q_architecture_selected_within_replication"]
            .astype(bool)
            .sum()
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
        "nonfinite_inference_failures": int(
            (~frames["integrity"]["finite_inference"].astype(bool)).sum()
        ),
        "incomplete_pipeline_flags": int(
            (~selection["complete_pipeline_rerun"].astype(bool)).sum()
        ),
        "full_borrowing_rule_violations": full_borrowing_rule_violations,
        "refit_borrowing_rule_violations": refit_borrowing_rule_violations,
        "full_selector_borrowing_mismatches": full_selector_borrowing_mismatch,
        "refit_selector_borrowing_mismatches": refit_selector_borrowing_mismatch,
        "source_training_semantic_violations": source_training_semantic_violations,
        "refit_q_fit_count_violations": int(
            (refits["q_fit_rows"].to_numpy(dtype=int) != expected_refit_q).sum()
        ),
        "refit_behavior_fit_count_violations": int(
            (
                refits["behavior_fit_rows"].to_numpy(dtype=int)
                != expected_refit_behavior
            ).sum()
        ),
        "refit_risk_count_violations": int(
            (refits["risk_rows"].to_numpy(dtype=int) != expected_refit_risk).sum()
        ),
        "refit_source_component_count_violations": int(
            (refits["source_component_rows"] != 6).sum()
        ),
        "refit_role_count_violations": int(
            (refits["role_assignment_rows"] != 21).sum()
        ),
        "refit_pipeline_flag_violations": int(
            sum((~refits[name].astype(bool)).sum() for name in all_refit_flags)
        ),
        "refit_deletion_size_violations": deletion_size_violations,
        "selection_estimation_seed_collisions": int(
            (
                selection["selection_source_seed"].eq(
                    selection["estimation_source_seed"]
                )
                | selection["selection_source_seed"].eq(
                    selection["estimation_target_seed"]
                )
                | selection["selection_target_seed"].eq(
                    selection["estimation_source_seed"]
                )
                | selection["selection_target_seed"].eq(
                    selection["estimation_target_seed"]
                )
            ).sum()
        ),
        "environment_profile_violations": int(profile_violations),
        "target_truth_assignment_violations": int(truth_violations),
        "source_expected_state_violations": int(expected_state_violations),
        "truth_mc_se_nonfinite": int((~np.isfinite(estimates["truth_mc_se"])).sum()),
        "source_scenario_set_exact": set(selection["source_scenario"])
        == set(EXPECTED_SOURCE_SCENARIOS),
        "latent_history_veto_reason_violations": int(
            (~latent["source_gate_reason"].str.contains(
                "observed_history_sufficiency_not_identified", regex=False
            )).sum()
        ),
        "latent_source_borrowing_violations": int(
            latent["final_source_borrowing"].astype(bool).sum()
        ),
        "patient_or_hidden_output_columns": sorted(patient_or_hidden_columns),
        "patient_level_trajectories_persisted": False,
        "full_fit_source_gate_switches_not_applicable": True,
        "refit_source_gate_switches": int(
            refits["source_gate_switched_from_full"].astype(bool).sum()
        ),
        "refit_role_switches": int(
            refits["role_switched_from_full"].astype(bool).sum()
        ),
        "refit_precision_switches": int(
            refits["precision_switched_from_full"].astype(bool).sum()
        ),
        "refit_borrowing_switches": int(
            refits["borrowing_switched_from_full"].astype(bool).sum()
        ),
        "refit_alpha_switches": int(
            refits["alpha_switched_from_full"].astype(bool).sum()
        ),
        **{f"full_{key}": value for key, value in full_selector_semantics.items()},
        **{f"refit_{key}": value for key, value in refit_selector_semantics.items()},
    }
    zero_fields = [
        name
        for name in integrity
        if name.endswith("violations")
        or name.endswith("mismatches")
        or name
        in {
            "duplicate_estimate_keys",
            "duplicate_selection_keys",
            "duplicate_selector_keys",
            "duplicate_component_keys",
            "duplicate_role_keys",
            "duplicate_nuisance_keys",
            "duplicate_fit_keys",
            "duplicate_behavior_keys",
            "duplicate_risk_keys",
            "duplicate_refit_keys",
            "nonfinite_estimate_values",
            "nonfinite_source_values",
            "nonfinite_refit_values",
            "source_model_nonconvergence",
            "role_integrity_failures",
            "effect_model_nonconvergence",
            "nonfinite_inference_failures",
            "incomplete_pipeline_flags",
        }
    ]
    integrity["selection_aware_refit_integrity_pass"] = bool(
        integrity["observed_refit_rows"] == expected_refit_rows
        and integrity["observed_target_refits"] == groups * task_count
        and integrity["observed_source_refits"] == groups * task_count
        and all(integrity[name] == 0 for name in zero_fields)
    )
    integrity["history_retention_integrity_pass"] = bool(
        integrity["history_retention_violations"] == 0
        and integrity["oracle_u_use_violations"] == 0
        and integrity["estimate_q_mode_violations"] == 0
        and integrity["fit_q_mode_violations"] == 0
        and integrity["refit_q_mode_violations"] == 0
        and integrity["fit_history_retention_violations"] == 0
        and integrity["fit_oracle_u_use_violations"] == 0
        and integrity["architecture_selection_violations"] == 0
    )
    integrity["cc_str_integrity_pass"] = bool(
        full_selector_borrowing_mismatch == 0
        and refit_selector_borrowing_mismatch == 0
        and all(value == 0 for value in full_selector_semantics.values())
        and all(value == 0 for value in refit_selector_semantics.values())
        and integrity["refit_q_fit_count_violations"] == 0
        and integrity["refit_behavior_fit_count_violations"] == 0
        and integrity["refit_risk_count_violations"] == 0
        and source_training_semantic_violations == 0
    )
    integrity["integrity_pass"] = bool(
        integrity["design_checks_all"]
        and integrity["observed_estimate_rows"] == task_count
        and integrity["observed_selection_rows"] == task_count
        and integrity["observed_selector_rows"] == task_count
        and integrity["observed_source_component_rows"]
        == integrity["expected_source_component_rows"]
        and integrity["observed_role_assignment_rows"]
        == integrity["expected_role_assignment_rows"]
        and integrity["observed_nuisance_provenance_rows"]
        == integrity["expected_nuisance_provenance_rows"]
        and integrity["observed_full_fit_rows"] == expected_fit_rows
        and integrity["observed_behavior_fit_rows"] == expected_behavior_rows
        and integrity["observed_risk_rows"] == expected_risk_rows
        and integrity["selection_aware_refit_integrity_pass"]
        and integrity["history_retention_integrity_pass"]
        and integrity["cc_str_integrity_pass"]
        and integrity["source_scenario_set_exact"]
        and not integrity["patient_or_hidden_output_columns"]
        and not integrity["patient_level_trajectories_persisted"]
    )
    return integrity


def augment_finite_v_integrity(
    integrity: dict[str, Any],
    estimates: pd.DataFrame,
    groups: int,
    mode: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    expected_df = np.asarray(
        [
            satterthwaite_degrees_of_freedom(
                row.target_delete_group_variance,
                row.source_delete_group_variance,
                groups,
                groups,
            )
            for row in estimates.itertuples(index=False)
        ],
        dtype=float,
    )
    variance_error = np.abs(
        estimates["refit_variance"]
        - estimates["target_delete_group_variance"]
        - estimates["source_delete_group_variance"]
    )
    se_error = np.abs(
        np.square(estimates["refit_se"]) - estimates["refit_variance"]
    )
    width_ratio = (
        (estimates["finite_v_ci_upper"] - estimates["finite_v_ci_lower"])
        / (estimates["refit_ci_upper"] - estimates["refit_ci_lower"])
    )
    finite_columns = [
        "finite_v_estimate",
        "finite_v_refit_se",
        "finite_v_effective_df",
        "finite_v_critical_value",
        "finite_v_ci_lower",
        "finite_v_ci_upper",
        "finite_v_to_normal_width_ratio",
    ]
    integrity.update(
        {
            "finite_v_nonfinite_values": int(
                (~np.isfinite(estimates[finite_columns].to_numpy(dtype=float))).sum()
            ),
            "finite_v_point_identity_violations": int(
                (~np.isclose(estimates["finite_v_estimate"], estimates["estimate"])).sum()
            ),
            "finite_v_se_identity_violations": int(
                (~np.isclose(estimates["finite_v_refit_se"], estimates["refit_se"])).sum()
            ),
            "maximum_variance_component_identity_error": float(variance_error.max()),
            "maximum_se_variance_identity_error": float(se_error.max()),
            "maximum_effective_df_formula_error": float(
                np.max(np.abs(estimates["finite_v_effective_df"] - expected_df))
            ),
            "target_group_count_violations": int(
                (estimates["target_delete_groups"] != int(groups)).sum()
            ),
            "source_group_count_violations": int(
                (estimates["source_delete_groups"] != int(groups)).sum()
            ),
            "finite_v_component_count_violations": int(
                (estimates["finite_v_variance_components"] != 2).sum()
            ),
            "finite_v_df_bound_violations": int(
                (
                    (estimates["finite_v_effective_df"] < groups - 1 - 1e-10)
                    | (estimates["finite_v_effective_df"] > 2 * (groups - 1) + 1e-10)
                ).sum()
            ),
            "finite_v_critical_below_normal_violations": int(
                (estimates["finite_v_critical_value"] < NORMAL_975).sum()
            ),
            "maximum_finite_v_to_normal_width_ratio": float(width_ratio.max()),
            "maximum_recorded_width_ratio_error": float(
                np.max(
                    np.abs(
                        width_ratio
                        - estimates["finite_v_to_normal_width_ratio"].to_numpy(
                            dtype=float
                        )
                    )
                )
            ),
            "finite_v_coverage_reconstruction_violations": int(
                (
                    estimates["finite_v_coverage_95"].astype(bool)
                    != (
                        (estimates["finite_v_ci_lower"] <= estimates["truth"])
                        & (estimates["truth"] <= estimates["finite_v_ci_upper"])
                    )
                ).sum()
            ),
        }
    )
    width_ok = bool(
        mode != "stress"
        or integrity["maximum_finite_v_to_normal_width_ratio"]
        <= float(config["finite_v_inference"]["maximum_width_ratio_vs_normal"])
        + 1e-12
    )
    integrity["development_width_bound_pass"] = width_ok
    finite_pass = bool(
        integrity["finite_v_nonfinite_values"] == 0
        and integrity["finite_v_point_identity_violations"] == 0
        and integrity["finite_v_se_identity_violations"] == 0
        and integrity["maximum_variance_component_identity_error"] <= 1e-12
        and integrity["maximum_se_variance_identity_error"] <= 1e-12
        and integrity["maximum_effective_df_formula_error"] <= 1e-10
        and integrity["target_group_count_violations"] == 0
        and integrity["source_group_count_violations"] == 0
        and integrity["finite_v_component_count_violations"] == 0
        and integrity["finite_v_df_bound_violations"] == 0
        and integrity["finite_v_critical_below_normal_violations"] == 0
        and integrity["maximum_recorded_width_ratio_error"] <= 1e-10
        and integrity["finite_v_coverage_reconstruction_violations"] == 0
        and width_ok
    )
    integrity["finite_v_integrity_pass"] = finite_pass
    integrity["integrity_pass"] = bool(integrity["integrity_pass"] and finite_pass)
    return integrity


def build_gate(
    mode: str,
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    refits: pd.DataFrame,
    primary: dict[str, pd.DataFrame],
    normal: dict[str, pd.DataFrame],
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    parent = stage5c.build_gate(
        mode,
        estimates,
        selection,
        primary,
        normal,
        integrity,
        config,
    )
    eligible = selection["selector_evaluated"].astype(bool)
    refit_eligible = refits["selector_evaluated"].astype(bool)
    metrics = {
        **parent["metrics"],
        "full_fit_selector_evaluation_rate": float(eligible.mean()),
        "full_fit_departure_rate_among_eligible": float(
            selection.loc[eligible, "departed_from_anchor"].mean()
            if eligible.any()
            else 0.0
        ),
        "refit_selector_evaluation_rate": float(refit_eligible.mean()),
        "refit_departure_rate_among_eligible": float(
            refits.loc[refit_eligible, "departed_from_anchor"].mean()
            if refit_eligible.any()
            else 0.0
        ),
        "refit_source_gate_switch_rate": float(
            refits["source_gate_switched_from_full"].mean()
        ),
        "refit_role_switch_rate": float(refits["role_switched_from_full"].mean()),
        "refit_precision_switch_rate": float(
            refits["precision_switched_from_full"].mean()
        ),
        "refit_borrowing_switch_rate": float(
            refits["borrowing_switched_from_full"].mean()
        ),
        "refit_alpha_switch_rate": float(refits["alpha_switched_from_full"].mean()),
    }
    common = {
        **parent,
        "stage": "V3_Stage_5C2D_Full_Source_Selection_Aware_CC_STR_Inference",
        "primary_interval": "selection_aware_cc_str_hs_2dgr_finite_v",
        "comparator_interval": "selection_aware_cc_str_hs_2dgr_normal",
        "terminal_q": PRIMARY_MODE,
        "nuisance_selector": "cc_str",
        "source_gate_roles_rerun_in_every_refit": True,
        "metrics": metrics,
        "v3_d7_full_pass": False,
        "stage5d_q_inference_stress_open": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    if mode == "smoke":
        return {
            **common,
            "scientific_interpretation_allowed": False,
            "smoke_pass": bool(integrity["integrity_pass"]),
            "stress_execution_open": bool(integrity["integrity_pass"]),
            "stage5c2d_full_source_stress_pass": False,
        }
    checks = {
        **parent["checks"],
        "selection_aware_refit_integrity": bool(
            integrity["selection_aware_refit_integrity_pass"]
        ),
        "history_retention_integrity": bool(
            integrity["history_retention_integrity_pass"]
        ),
        "cc_str_integrity": bool(integrity["cc_str_integrity_pass"]),
        "checkpoint_integrity": bool(integrity["checkpoint_integrity_pass"]),
    }
    passed = bool(all(checks.values()))
    return {
        **common,
        "scientific_interpretation_allowed": True,
        "checks": checks,
        "stage5c2d_full_source_stress_pass": passed,
        "v3_d7_full_pass": passed,
        "stage5d_q_inference_stress_open": passed,
    }


def _export_summary(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    output = frame.copy()
    output.insert(0, "interval_method", interval)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/v3_stage5c2d_full_source_cc_str_inference_v1.json",
    )
    parser.add_argument("--mode", choices=["smoke", "stress"], default="smoke")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    started = time.time()

    config = load_json(args.config)
    c2a_config = load_json(config["parent_stage5c2a_config"])
    c2a_gate = load_json(config["parent_stage5c2a_gate"])
    c2a_audit = load_json(config["parent_stage5c2a_audit"])
    c2a_manifest = load_json(config["parent_stage5c2a_manifest"])
    c2c_config = load_json(config["parent_stage5c2c_config"])
    c2c_gate = load_json(config["parent_stage5c2c_gate"])
    c2c_audit = load_json(config["parent_stage5c2c_audit"])
    c2c_manifest = load_json(config["parent_stage5c2c_manifest"])
    failed_config = load_json(config["failed_stage5c_config"])
    failed_gate = load_json(config["failed_stage5c_gate"])
    failed_audit = load_json(config["failed_stage5c_audit"])
    failed_manifest = load_json(config["failed_stage5c_manifest"])
    truth_gate = load_json(config["truth_gate"])
    truth_manifest = load_json(config["truth_manifest"])

    parent5b1 = load_json(failed_config["parent_stage5b1_config"])
    parent5b = load_json(parent5b1["parent_stage5b_config"])
    stage2 = load_json(parent5b["stage2_config"])
    stage1 = load_json(parent5b["stage1_config"])
    role_config = load_json(parent5b["role_threshold_config"])
    base_dgp = load_json(parent5b["base_dgp_config"])
    stage4 = load_json(parent5b["stage4_config"])
    stage4b = load_json(parent5b["stage4b_config"])
    parent_source = load_json(stage4["parent_v2_1_config"])
    observation_parent = load_json(parent_source["parent_observation_config"])
    design_checks = validate_design(
        config,
        args.mode,
        c2a_config,
        c2a_gate,
        c2a_audit,
        c2a_manifest,
        c2c_config,
        c2c_gate,
        c2c_audit,
        c2c_manifest,
        failed_config,
        failed_gate,
        failed_audit,
        failed_manifest,
        truth_gate,
        truth_manifest,
        parent5b,
        stage4,
    )
    if args.validate_only:
        print(json.dumps(design_checks, indent=2, sort_keys=True), flush=True)
        return

    oracle_roles = pd.read_csv(resolved(parent5b["oracle_roles_path"]))
    truth_all = pd.read_csv(resolved(config["truth_path"]))
    truth = truth_all.loc[
        truth_all["target"].eq(config["finite_v_inference"]["target"])
        & truth_all["source_scenario"].isin(EXPECTED_SOURCE_SCENARIOS)
    ].copy()
    if len(truth) != 44 or truth.duplicated(["cell_id", "source_scenario"]).any():
        raise AssertionError("Stage-5C.2D truth must contain 44 unique contrasts")
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    scenarios = [stage5a._scenario(stage4, name) for name in config["source_scenarios"]]
    block = config["blocks"][args.mode]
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
            truth_index.loc[
                (str(cell["cell_id"]), str(scenario["name"]))
            ].to_dict(),
        )
        for cell_index, cell in enumerate(stage2["cells"])
        for scenario_index, scenario in enumerate(scenarios)
        for replication in range(int(block["replications"]))
    ]
    print(
        f"stage5c2d mode={args.mode} tasks={len(tasks)} "
        f"n={block['estimation_n_per_source']} groups={block['delete_groups']} "
        f"whole_pipeline_refits_per_task={2 * int(block['delete_groups'])} "
        f"workers={config['execution']['workers']}",
        flush=True,
    )

    frame_names = [
        "estimates",
        "selection",
        "source_decisions",
        "source_components",
        "role_assignments",
        "nonlinear_diagnostics",
        "nuisance_diagnostics",
        "refits",
        "fit_diagnostics",
        "behavior_diagnostics",
        "risk_diagnostics",
        "selectors",
        "integrity",
    ]
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in frame_names}
    output_dir = resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root = resolved(config["checkpointing"]["directory"]) / args.mode
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    config_hash = stage5b.sha256(resolved(args.config))
    runner_hash = stage5b.sha256(Path(__file__).resolve())
    pending_tasks = []
    resumed = 0
    for task in tasks:
        checkpoint = _checkpoint_path(checkpoint_root, task)
        if checkpoint.is_file():
            result = _read_checkpoint(
                checkpoint,
                _task_label(task),
                config_hash,
                runner_hash,
            )
            for name in frame_names:
                collected[name].extend(result.get(name, []))
            resumed += 1
        else:
            pending_tasks.append(task)
    completed = resumed
    print(
        f"checkpoint_resume={resumed} pending={len(pending_tasks)} "
        f"directory={checkpoint_root.relative_to(PROJECT_ROOT)}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=int(config["execution"]["workers"])) as executor:
        futures = {
            executor.submit(run_replication, task): task for task in pending_tasks
        }
        for future in as_completed(futures):
            task = futures[future]
            result = future.result()
            _write_checkpoint(
                _checkpoint_path(checkpoint_root, task),
                _task_label(task),
                result,
                config_hash,
                runner_hash,
            )
            for name in frame_names:
                collected[name].extend(result.get(name, []))
            completed += 1
            if completed % max(1, len(tasks) // 40) == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    empty_schemas = {
        "behavior_diagnostics": KEYS + ["stage", "fold", "converged"],
        "risk_diagnostics": KEYS + ["row_type"],
    }
    for name, columns in empty_schemas.items():
        if frames[name].empty:
            frames[name] = pd.DataFrame(columns=columns)
    sort_map = {
        "estimates": KEYS,
        "selection": KEYS,
        "source_decisions": KEYS,
        "source_components": KEYS + ["component"],
        "role_assignments": KEYS + ["decision_time", "variable"],
        "nonlinear_diagnostics": KEYS
        + ["decision_time", "fold", "variable", "channel"],
        "nuisance_diagnostics": KEYS + ["method", "fold"],
        "refits": KEYS + ["deleted_source", "deleted_group"],
        "fit_diagnostics": KEYS + ["channel", "fold"],
        "behavior_diagnostics": KEYS + ["stage", "fold"],
        "risk_diagnostics": KEYS + ["row_type"],
        "selectors": KEYS,
        "integrity": KEYS,
    }
    for name, columns in sort_map.items():
        frames[name] = frames[name].sort_values(columns).reset_index(drop=True)

    primary_estimates = stage5b1.primary_view(frames["estimates"])
    primary_summaries = stage5c.summarize_views(
        primary_estimates, frames["selection"]
    )
    normal_summaries = stage5c.summarize_views(
        frames["estimates"], frames["selection"]
    )
    selection_summary = stage5b.summarize_selection(frames["selection"])
    integrity = build_integrity(
        frames,
        len(tasks),
        block,
        design_checks,
        scenarios,
        truth,
    )
    integrity = augment_finite_v_integrity(
        integrity,
        frames["estimates"],
        int(block["delete_groups"]),
        args.mode,
        config,
    )
    checkpoint_paths = [_checkpoint_path(checkpoint_root, task) for task in tasks]
    missing_checkpoints = [item for item in checkpoint_paths if not item.is_file()]
    integrity.update(
        {
            "checkpoint_expected_files": int(len(tasks)),
            "checkpoint_observed_files": int(
                len(list(checkpoint_root.glob("*.json.gz")))
            ),
            "checkpoint_missing_files": int(len(missing_checkpoints)),
            "checkpoint_config_sha256": config_hash,
            "checkpoint_runner_sha256": runner_hash,
            "checkpoint_patient_level_trajectories_persisted": False,
        }
    )
    checkpoint_integrity = bool(
        not missing_checkpoints
        and integrity["checkpoint_observed_files"] == len(tasks)
    )
    integrity["checkpoint_integrity_pass"] = checkpoint_integrity
    integrity["integrity_pass"] = bool(
        integrity["integrity_pass"] and checkpoint_integrity
    )
    gate = build_gate(
        args.mode,
        frames["estimates"],
        frames["selection"],
        frames["refits"],
        primary_summaries,
        normal_summaries,
        integrity,
        config,
    )

    output_frames = {
        "v3_stage5c2d_estimates.csv": frames["estimates"],
        "v3_stage5c2d_selection.csv": frames["selection"],
        "v3_stage5c2d_source_decisions.csv": frames["source_decisions"],
        "v3_stage5c2d_source_components.csv": frames["source_components"],
        "v3_stage5c2d_role_assignments.csv": frames["role_assignments"],
        "v3_stage5c2d_nonlinear_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage5c2d_nuisance_provenance.csv": frames["nuisance_diagnostics"],
        "v3_stage5c2d_refit_pipeline.csv": frames["refits"],
        "v3_stage5c2d_full_q_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage5c2d_full_behavior_diagnostics.csv": frames[
            "behavior_diagnostics"
        ],
        "v3_stage5c2d_full_risk_diagnostics.csv": frames["risk_diagnostics"],
        "v3_stage5c2d_full_selectors.csv": frames["selectors"],
        "v3_stage5c2d_integrity_by_replication.csv": frames["integrity"],
        "v3_stage5c2d_selection_summary.csv": selection_summary,
    }
    for label, summaries in [
        ("finite_v", primary_summaries),
        ("normal", normal_summaries),
    ]:
        method = (
            "selection_aware_cc_str_hs_2dgr_finite_v"
            if label == "finite_v"
            else "selection_aware_cc_str_hs_2dgr_normal"
        )
        for level, frame in summaries.items():
            output_frames[
                f"v3_stage5c2d_{label}_performance_{level}.csv"
            ] = _export_summary(frame, method)
    for filename, frame in output_frames.items():
        frame.to_csv(output_dir / filename, index=False)
    integrity_path = output_dir / "v3_stage5c2d_integrity.json"
    gate_path = output_dir / "v3_stage5c2d_gate.json"
    integrity_path.write_text(json.dumps(integrity, indent=2) + "\n")
    gate_path.write_text(json.dumps(gate, indent=2) + "\n")
    checkpoint_manifest_path = output_dir / "v3_stage5c2d_checkpoint_manifest.json"
    checkpoint_manifest = {
        "schema": "v3_stage5c2d_checkpoint_manifest_v1",
        "mode": args.mode,
        "tasks": len(tasks),
        "resumed_tasks": int(resumed),
        "computed_tasks": int(len(pending_tasks)),
        "config_sha256": config_hash,
        "runner_sha256": runner_hash,
        "patient_level_trajectories_persisted": False,
        "checkpoint_sha256": {
            str(item.relative_to(PROJECT_ROOT)): stage5b.sha256(item)
            for item in sorted(checkpoint_paths)
        },
    }
    checkpoint_manifest_path.write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True) + "\n"
    )

    direct_sources = {
        resolved(args.config),
        resolved(config["contract"]),
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_cc_str_refit_inference.py",
        PROJECT_ROOT / "src/estimation/v3_calibration_constrained_sequential_risk.py",
        PROJECT_ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        PROJECT_ROOT / "src/estimation/v3_history_retentive_gformula.py",
        PROJECT_ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        resolved(config["parent_stage5c2a_config"]),
        resolved(config["parent_stage5c2a_gate"]),
        resolved(config["parent_stage5c2a_audit"]),
        resolved(config["parent_stage5c2a_manifest"]),
        resolved(config["parent_stage5c2c_config"]),
        resolved(config["parent_stage5c2c_gate"]),
        resolved(config["parent_stage5c2c_audit"]),
        resolved(config["parent_stage5c2c_manifest"]),
        resolved(config["failed_stage5c_config"]),
        resolved(config["failed_stage5c_gate"]),
        resolved(config["failed_stage5c_audit"]),
        resolved(config["failed_stage5c_manifest"]),
        resolved(config["truth_gate"]),
        resolved(config["truth_manifest"]),
        resolved(config["truth_path"]),
    }
    for manifest in [c2a_manifest, c2c_manifest, failed_manifest, truth_manifest]:
        direct_sources.update(
            resolved(path) for path in _manifest_entries(manifest, "source_sha256")
        )
    output_paths = [
        *(output_dir / name for name in output_frames),
        integrity_path,
        gate_path,
        checkpoint_manifest_path,
    ]
    manifest = {
        "stage": "V3_Stage_5C2D_Full_Source_Selection_Aware_CC_STR_Inference",
        "mode": args.mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "tasks": len(tasks),
        "whole_pipeline_refits": int(len(frames["refits"])),
        "checkpoint_resumed_tasks": int(resumed),
        "checkpoint_computed_tasks": int(len(pending_tasks)),
        "checkpoint_manifest": str(
            checkpoint_manifest_path.relative_to(PROJECT_ROOT)
        ),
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
        "terminal_q": PRIMARY_MODE,
        "nuisance_selector": "cc_str",
        "q_architecture_selected_within_replication": False,
        "source_gate_roles_rerun_in_every_refit": True,
        "gate": gate,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): stage5b.sha256(path)
            for path in sorted(direct_sources)
        },
        "output_sha256": {
            str(path.relative_to(PROJECT_ROOT)): stage5b.sha256(path)
            for path in output_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(gate, indent=2), flush=True)
    print(f"elapsed_seconds={time.time() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()
