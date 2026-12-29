#!/usr/bin/env python3
"""Run the frozen V3 Stage-5D.1 SSR-HQ dual-sentinel component screen."""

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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_fixed_target_propensity_benchmark import fold_assignments  # noqa: E402
from src.estimation.v3_history_retentive_gformula import (  # noqa: E402
    crossfit_history_retentive_contrast,
)
from src.estimation.v3_honest_refit_inference import (  # noqa: E402
    crossfit_factorized_contrast_with_auxiliary,
)
from src.estimation.v3_state_sufficiency_residual_history import (  # noqa: E402
    crossfit_state_sufficiency_residual_history_contrast,
)
from src.simulation.v3_q_robustness_dgp import (  # noqa: E402
    simulate_v3_q_robustness_dgp,
)
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    simulate_v3_stage5b_factorial_source_dgp,
)


SHARED_ENDPOINT = "shared_reference"
LATENT_ENDPOINT = "s10_latent_residual_case_mix"
ENDPOINTS = [SHARED_ENDPOINT, LATENT_ENDPOINT]
ANCHOR = "factorized_shared_action"
FULL_HISTORY = "history_additive_shared"
PRIMARY = "state_sufficiency_residual_history"
METHODS = [ANCHOR, FULL_HISTORY, PRIMARY]
TARGET = "fixed_delta_2_minus_delta_0.5"
ESTIMATE_KEYS = ["endpoint", "cell_id", "replication", "method"]


def resolved(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(resolved(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        result[package] = importlib.metadata.version(package)
    return result


def seed_envelope(
    config: dict[str, Any], block: dict[str, Any]
) -> tuple[int, int]:
    stride = config["seed_stride"]
    offsets = config["seed_offsets"]
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    lower = int(block["random_seed"])
    upper = (
        lower
        + (len(ENDPOINTS) - 1) * int(stride["endpoint"])
        + (cells - 1) * int(stride["cell"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, offsets.values()))
        + 100000
    )
    return lower, upper


def disjoint(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[1] < right[0] or right[1] < left[0]


def validate_design(
    config: dict[str, Any],
    mode: str,
    stage5d0_gate: dict[str, Any],
    stage5d0_audit: dict[str, Any],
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
    # Previous frozen seed regions nearest this design.  The exact bounds are
    # deliberately conservative, so a pass implies disjointness.
    prior_stage5d0 = (802610001, 1100000000)
    prior_stage5c1 = (2426096501, 2700000000)
    checks = {
        "parent_d7_pass": bool(d7_gate["v3_d7_full_pass"]),
        "parent_d7_integrity": bool(d7_gate["integrity_pass"]),
        "parent_d7_audit": bool(d7_audit["audit_pass"]),
        "stage5d0_failed": not bool(stage5d0_gate["history_q_structure_bridge_pass"]),
        "stage5d0_integrity": bool(stage5d0_gate["integrity_pass"]),
        "stage5d0_audit": bool(stage5d0_audit["audit_pass"]),
        "stage5d0_gate_agreement": bool(stage5d0_audit["gate_agreement"]),
        "endpoints_exact": config["endpoints"] == ENDPOINTS,
        "methods_exact": config["methods"] == METHODS,
        "primary_exact": config["primary_method"] == PRIMARY,
        "projection_exact": config["projection_state"] == ["C", "S", "L2"],
        "history_exact": config["residual_history"] == ["L0", "L1"],
        "raw_correction_only": config["correction_features"]
        == "standardized_raw_residuals_only",
        "no_correction_intercept": not bool(config["correction_intercept"]),
        "penalty_rule_frozen": config["correction_penalty_rule"]
        == "sqrt_log_p_plus_1_over_n_train"
        and float(config["correction_penalty_multiplier"]) == 1.0,
        "factorized_matches_stage3": config["factorized"] == stage3["factorized"],
        "factorized_matches_stage5c1b": config["factorized"]
        == stage5c1b["factorized"],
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
        "smoke_budget": int(blocks["smoke"]["n"]) == 600
        and int(blocks["smoke"]["replications"]) == 1
        and bool(blocks["smoke"]["anchor_cell_only"]),
        "pilot_budget": int(blocks["pilot"]["n"]) == 2000
        and int(blocks["pilot"]["replications"]) == 12
        and not bool(blocks["pilot"]["anchor_cell_only"]),
        "new_seed_blocks_disjoint": disjoint(
            envelopes["smoke"], envelopes["pilot"]
        ),
        "new_seeds_disjoint_stage5d0": all(
            disjoint(envelope, prior_stage5d0) for envelope in envelopes.values()
        ),
        "new_seeds_disjoint_stage5c1": all(
            disjoint(envelope, prior_stage5c1) for envelope in envelopes.values()
        ),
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
        "output_inside_project": resolved(config["output_directory"]).is_relative_to(
            ROOT
        ),
        "mode_known": mode in blocks,
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.1 design validation failed: {failed}")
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
    data_seed = base_seed + int(offsets["data"])
    if endpoint == SHARED_ENDPOINT:
        data = simulate_v3_q_robustness_dgp(
            int(block["n"]),
            data_seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
            shared_structure,
        )
    elif endpoint == LATENT_ENDPOINT:
        data = simulate_v3_stage5b_factorial_source_dgp(
            int(block["n"]),
            data_seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
            latent_scenario,
            "test",
            treatment_policy_shift,
        )
    else:
        raise ValueError(f"unknown Stage-5D.1 endpoint: {endpoint}")

    fold_seed = base_seed + int(offsets["fold"])
    fit_seed = base_seed + int(offsets["fit"])
    assignments = fold_assignments(len(data), int(config["crossfit_folds"]), fold_seed)
    candidate, internal_anchor, candidate_diagnostics = (
        crossfit_state_sufficiency_residual_history_contrast(
            data,
            assignments,
            stage2["fixed_policy"],
            stage2["deltas"],
            config,
            fit_seed,
        )
    )
    external_anchor, anchor_diagnostics = crossfit_factorized_contrast_with_auxiliary(
        data,
        assignments,
        None,
        stage2["fixed_policy"],
        stage2["deltas"],
        config["factorized"],
        True,
        fit_seed,
    )
    full_history, full_diagnostics = crossfit_history_retentive_contrast(
        data,
        assignments,
        stage2["fixed_policy"],
        stage2["deltas"],
        config["factorized"],
        FULL_HISTORY,
        fit_seed + 100000,
    )
    zero_identity = float(np.max(np.abs(internal_anchor - external_anchor)))
    common = {
        "endpoint": endpoint,
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "n": int(block["n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "data_seed": int(data_seed),
        "fold_seed": int(fold_seed),
        "fit_seed": int(fit_seed),
        "target": TARGET,
    }
    estimates = [
        _estimate_row(common, ANCHOR, external_anchor, truth),
        _estimate_row(common, FULL_HISTORY, full_history, truth),
        _estimate_row(common, PRIMARY, candidate, truth),
    ]
    fit_rows: list[dict[str, Any]] = []
    for row in anchor_diagnostics.to_dict(orient="records"):
        fit_rows.append(
            {
                **common,
                "method": ANCHOR,
                "fold": int(row["fold"]),
                "shared_nested_fit": True,
                **{key: value for key, value in row.items() if key != "fold"},
            }
        )
    for row in full_diagnostics.to_dict(orient="records"):
        fit_rows.append(
            {
                **common,
                "method": FULL_HISTORY,
                "fold": int(row["fold"]),
                "shared_nested_fit": False,
                **{key: value for key, value in row.items() if key != "fold"},
            }
        )
    for row in candidate_diagnostics.to_dict(orient="records"):
        fit_rows.append(
            {
                **common,
                "method": PRIMARY,
                "fold": int(row["fold"]),
                "shared_nested_fit": True,
                **{key: value for key, value in row.items() if key != "fold"},
            }
        )

    candidate_nonconvergence = int(
        (~candidate_diagnostics["outcome_converged"].astype(bool)).sum()
    )
    anchor_nonconvergence = int(
        (~anchor_diagnostics["outcome_converged"].astype(bool)).sum()
    )
    history_nonconvergence = int(
        (~full_diagnostics["outcome_converged"].astype(bool)).sum()
    )
    integrity = {
        **{key: common[key] for key in common if key != "target"},
        "estimate_rows": len(estimates),
        "fit_rows": len(fit_rows),
        "folds_complete": len(candidate_diagnostics)
        == len(anchor_diagnostics)
        == len(full_diagnostics)
        == int(config["crossfit_folds"]),
        "zero_correction_anchor_identity_error": zero_identity,
        "history_reconstruction_error": float(
            candidate_diagnostics["history_reconstruction_error"].max()
        ),
        "candidate_nonconvergence": candidate_nonconvergence,
        "anchor_nonconvergence": anchor_nonconvergence,
        "full_history_nonconvergence": history_nonconvergence,
        "history_or_future_violations": 0,
        "oracle_u_use": int(candidate_diagnostics["oracle_u_used"].sum())
        + int(full_diagnostics["oracle_u_used"].sum()),
        "truth_or_architecture_selection": 0,
        "effect_evaluation_outcome_access": int(
            candidate_diagnostics["effect_evaluation_outcome_columns_read"].sum()
        )
        + int(anchor_diagnostics["evaluation_outcome_columns_read"].sum())
        + int(full_diagnostics["effect_evaluation_outcome_columns_read"].sum()),
        "correction_penalty_min": float(
            candidate_diagnostics["correction_penalty"].min()
        ),
        "correction_coefficient_norm_mean": float(
            candidate_diagnostics["correction_coefficient_norm"].mean()
        ),
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    return {"estimates": estimates, "fit_diagnostics": fit_rows, "integrity": [integrity]}


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication_inner(payload)


def summarize_by_cell(estimates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, frame in estimates.groupby(["endpoint", "cell_id", "method"], sort=True):
        error = frame["error"].to_numpy(dtype=float)
        rows.append(
            {
                "endpoint": keys[0],
                "cell_id": keys[1],
                "method": keys[2],
                "truth": float(frame["truth"].iloc[0]),
                "mean_estimate": float(frame["estimate"].mean()),
                "bias": float(np.mean(error)),
                "absolute_bias": float(abs(np.mean(error))),
                "empirical_sd": float(np.std(error, ddof=1)) if len(error) > 1 else np.nan,
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
                "replications": int(len(frame)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["endpoint", "cell_id", "method"], ignore_index=True
    )


def summarize_aggregate(
    estimates: pd.DataFrame, by_cell: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, frame in estimates.groupby(["endpoint", "method"], sort=True):
        error = frame["error"].to_numpy(dtype=float)
        cells = by_cell.loc[
            by_cell["endpoint"].eq(keys[0]) & by_cell["method"].eq(keys[1])
        ]
        rows.append(
            {
                "endpoint": keys[0],
                "method": keys[1],
                "pooled_bias": float(np.mean(error)),
                "pooled_absolute_bias": float(abs(np.mean(error))),
                "pooled_rmse": float(np.sqrt(np.mean(np.square(error)))),
                "mean_cell_absolute_bias": float(cells["absolute_bias"].mean()),
                "max_cell_absolute_bias": float(cells["absolute_bias"].max()),
                "tasks": int(len(frame)),
            }
        )
    return pd.DataFrame(rows).sort_values(["endpoint", "method"], ignore_index=True)


def build_comparison(by_cell: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (endpoint, cell_id), frame in by_cell.groupby(
        ["endpoint", "cell_id"], sort=True
    ):
        lookup = frame.set_index("method")
        primary = lookup.loc[PRIMARY]
        anchor = lookup.loc[ANCHOR]
        history = lookup.loc[FULL_HISTORY]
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
            }
        )
    return pd.DataFrame(rows).sort_values(["endpoint", "cell_id"], ignore_index=True)


def build_integrity(
    config: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design_checks: dict[str, bool],
) -> dict[str, Any]:
    cells = 1 if bool(block["anchor_cell_only"]) else 4
    expected_tasks = len(ENDPOINTS) * cells * int(block["replications"])
    estimates = frames["estimates"]
    fits = frames["fit_diagnostics"]
    rows = frames["integrity"]
    thresholds = config["integrity_thresholds"]
    facts = {
        "expected_tasks": expected_tasks,
        "observed_tasks": int(len(rows)),
        "expected_estimate_rows": expected_tasks * len(METHODS),
        "observed_estimate_rows": int(len(estimates)),
        "expected_fit_rows": expected_tasks * len(METHODS) * int(config["crossfit_folds"]),
        "observed_fit_rows": int(len(fits)),
        "duplicate_estimate_keys": int(estimates.duplicated(ESTIMATE_KEYS).sum()),
        "duplicate_fit_keys": int(
            fits.duplicated(ESTIMATE_KEYS + ["fold"]).sum()
        ),
        "nonfinite_estimates": int(
            (~np.isfinite(estimates[["truth", "estimate", "error"]])).sum().sum()
        ),
        "maximum_zero_correction_anchor_identity_error": float(
            rows["zero_correction_anchor_identity_error"].max()
        ),
        "maximum_history_reconstruction_error": float(
            rows["history_reconstruction_error"].max()
        ),
        "nonconvergence": int(
            rows[
                [
                    "candidate_nonconvergence",
                    "anchor_nonconvergence",
                    "full_history_nonconvergence",
                ]
            ].sum().sum()
        ),
        "incomplete_folds": int((~rows["folds_complete"].astype(bool)).sum()),
        "history_or_future_violations": int(rows["history_or_future_violations"].sum()),
        "oracle_u_use": int(rows["oracle_u_use"].sum()),
        "truth_or_architecture_selection": int(
            rows["truth_or_architecture_selection"].sum()
        ),
        "effect_evaluation_outcome_access": int(
            rows["effect_evaluation_outcome_access"].sum()
        ),
        "patient_or_hidden_output": int(rows["patient_trajectory_written"].sum())
        + int(rows["hidden_u_written"].sum()),
        "minimum_correction_penalty": float(rows["correction_penalty_min"].min()),
    }
    checks = {
        "design": all(design_checks.values()),
        "task_count": facts["observed_tasks"] == facts["expected_tasks"],
        "estimate_count": facts["observed_estimate_rows"]
        == facts["expected_estimate_rows"],
        "fit_count": facts["observed_fit_rows"] == facts["expected_fit_rows"],
        "unique_keys": facts["duplicate_estimate_keys"] + facts["duplicate_fit_keys"]
        <= int(thresholds["maximum_duplicate_keys"]),
        "finite": facts["nonfinite_estimates"] <= int(thresholds["maximum_nonfinite"]),
        "strict_nesting": facts["maximum_zero_correction_anchor_identity_error"]
        <= float(thresholds["maximum_zero_correction_anchor_identity_error"]),
        "history_reconstruction": facts["maximum_history_reconstruction_error"]
        <= float(thresholds["maximum_history_reconstruction_error"]),
        "convergence": facts["nonconvergence"]
        <= int(thresholds["maximum_nonconvergence"]),
        "folds_complete": facts["incomplete_folds"] == 0,
        "history_only": facts["history_or_future_violations"]
        <= int(thresholds["maximum_history_or_future_violations"]),
        "no_oracle_u": facts["oracle_u_use"]
        <= int(thresholds["maximum_oracle_u_use"]),
        "no_truth_or_architecture_selection": facts["truth_or_architecture_selection"]
        <= int(thresholds["maximum_truth_or_architecture_selection"]),
        "effect_blinded": facts["effect_evaluation_outcome_access"]
        <= int(thresholds["maximum_effect_evaluation_outcome_access"]),
        "no_patient_or_hidden_output": facts["patient_or_hidden_output"] == 0,
        "positive_fixed_penalty": facts["minimum_correction_penalty"] > 0.0,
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
    aggregate: pd.DataFrame,
    comparison: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "stage": "V3_Stage_5D1_SSRHQ_Dual_Sentinel",
            "mode": mode,
            "interpretation_allowed": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "smoke_pass": bool(integrity["integrity_pass"]),
            "ssrhq_dual_sentinel_pass": False,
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
        <= float(
            thresholds["maximum_shared_mean_cell_absolute_bias_increase_vs_anchor"]
        ),
    }

    latent = comparison.loc[comparison["endpoint"].eq(LATENT_ENDPOINT)]
    lookup = aggregate.loc[aggregate["endpoint"].eq(LATENT_ENDPOINT)].set_index("method")
    primary = lookup.loc[PRIMARY]
    anchor = lookup.loc[ANCHOR]
    history = lookup.loc[FULL_HISTORY]
    latent_bias_reduction = float(
        1.0
        - primary["mean_cell_absolute_bias"]
        / anchor["mean_cell_absolute_bias"]
    )
    latent_rmse_reduction = float(
        1.0 - primary["pooled_rmse"] / anchor["pooled_rmse"]
    )
    latent_cells_improved = int(
        (latent["absolute_bias_improvement_vs_anchor"] > 0.0).sum()
    )
    latent_max_bias_degradation = float(
        (-latent["absolute_bias_improvement_vs_anchor"]).max()
    )
    latent_history_ratio = float(primary["pooled_rmse"] / history["pooled_rmse"])
    latent_checks = {
        "absolute_bias": float(primary["mean_cell_absolute_bias"])
        <= float(thresholds["maximum_latent_primary_mean_cell_absolute_bias"]),
        "bias_reduction": latent_bias_reduction
        >= float(
            thresholds["minimum_latent_mean_cell_absolute_bias_reduction_vs_anchor"]
        ),
        "rmse_reduction": latent_rmse_reduction
        >= float(thresholds["minimum_latent_pooled_rmse_reduction_vs_anchor"]),
        "cells_improved": latent_cells_improved
        >= int(thresholds["minimum_latent_cells_with_bias_improvement"]),
        "cell_bias_degradation": latent_max_bias_degradation
        <= float(thresholds["maximum_latent_cell_bias_degradation"]),
        "max_cell_absolute_bias": float(np.abs(latent["primary_bias"]).max())
        <= float(thresholds["maximum_latent_cell_absolute_bias"]),
        "full_history_rmse_guardrail": latent_history_ratio
        <= float(thresholds["maximum_latent_pooled_rmse_ratio_vs_full_history"]),
    }
    passed = bool(
        integrity["integrity_pass"]
        and all(shared_checks.values())
        and all(latent_checks.values())
    )
    return {
        "stage": "V3_Stage_5D1_SSRHQ_Dual_Sentinel",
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
            "primary_mean_cell_absolute_bias": float(
                primary["mean_cell_absolute_bias"]
            ),
            "mean_cell_absolute_bias_reduction_vs_anchor": latent_bias_reduction,
            "pooled_rmse_reduction_vs_anchor": latent_rmse_reduction,
            "cells_with_bias_improvement": latent_cells_improved,
            "maximum_cell_bias_degradation": latent_max_bias_degradation,
            "maximum_cell_absolute_bias": float(np.abs(latent["primary_bias"]).max()),
            "pooled_rmse_ratio_vs_full_history": latent_history_ratio,
            "checks": {name: bool(value) for name, value in latent_checks.items()},
        },
        "ssrhq_dual_sentinel_pass": passed,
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
        for comparator_index, comparator in enumerate((ANCHOR, FULL_HISTORY)):
            rng = np.random.default_rng(
                int(config["bootstrap"]["seed"])
                + endpoint_index * 100000
                + comparator_index * 1000
                + (0 if mode == "smoke" else 1)
            )
            cell_improvements: list[np.ndarray] = []
            for cell in cells:
                frame = endpoint_frame.loc[endpoint_frame["cell_id"].eq(cell)]
                pivot = frame.pivot(
                    index="replication", columns="method", values="error"
                ).sort_index()
                indices = rng.integers(0, len(pivot), size=(draws, len(pivot)))
                primary_error = pivot[PRIMARY].to_numpy(dtype=float)
                comparator_error = pivot[comparator].to_numpy(dtype=float)
                primary_rmse = np.sqrt(
                    np.mean(np.square(primary_error[indices]), axis=1)
                )
                comparator_rmse = np.sqrt(
                    np.mean(np.square(comparator_error[indices]), axis=1)
                )
                cell_improvements.append(1.0 - primary_rmse / comparator_rmse)
            values = np.mean(np.column_stack(cell_improvements), axis=1)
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
        "--config", default="configs/v3_stage5d1_ssrhq_dual_sentinel_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "pilot"], default="smoke")
    args = parser.parse_args()
    config_path = resolved(args.config)
    config = load_json(config_path)
    stage5d0_gate = load_json(config["parent_stage5d0_gate"])
    stage5d0_audit = load_json(config["parent_stage5d0_audit"])
    d7_gate = load_json(config["parent_d7_gate"])
    d7_audit = load_json(config["parent_d7_audit"])
    stage2 = load_json(config["stage2_config"])
    stage3 = load_json(config["stage3_config"])
    stage4 = load_json(config["stage4_config"])
    stage5c1b = load_json(config["stage5c1b_config"])
    base_dgp = load_json(config["base_dgp_config"])
    source_parent = load_json(stage4["parent_v2_1_config"])
    truth_shared = pd.read_csv(resolved(config["stage3_truth"]))
    truth_latent = pd.read_csv(resolved(config["stage5c_truth"]))
    design_checks = validate_design(
        config,
        args.mode,
        stage5d0_gate,
        stage5d0_audit,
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
    payloads: list[tuple[Any, ...]] = []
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

    output_dir = resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[dict[str, Any]]] = {
        "estimates": [],
        "fit_diagnostics": [],
        "integrity": [],
    }
    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.1 {args.mode}: {len(payloads)} paired tasks, "
        f"{len(payloads) * len(METHODS)} estimates, workers={workers}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_replication, payload) for payload in payloads]
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            for name in outputs:
                outputs[name].extend(result[name])
            if completed % max(1, min(12, len(payloads) // 8)) == 0 or completed == len(payloads):
                print(
                    f"completed {completed}/{len(payloads)}; elapsed={time.time()-started:.1f}s",
                    flush=True,
                )

    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    for name, frame in frames.items():
        sort_columns = [
            column
            for column in (ESTIMATE_KEYS + ["fold"])
            if column in frame.columns
        ]
        frame.sort_values(sort_columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_stage5d1_{name}.csv", index=False)
    by_cell = summarize_by_cell(frames["estimates"])
    aggregate = summarize_aggregate(frames["estimates"], by_cell)
    comparison = build_comparison(by_cell)
    bootstrap = paired_bootstrap(frames["estimates"], config, args.mode)
    integrity = build_integrity(config, block, frames, design_checks)
    gate = build_gate(config, args.mode, aggregate, comparison, integrity)
    by_cell.to_csv(output_dir / "v3_stage5d1_performance_by_cell.csv", index=False)
    aggregate.to_csv(output_dir / "v3_stage5d1_performance_aggregate.csv", index=False)
    comparison.to_csv(output_dir / "v3_stage5d1_comparison_by_cell.csv", index=False)
    bootstrap.to_csv(output_dir / "v3_stage5d1_bootstrap_summary.csv", index=False)
    (output_dir / "v3_stage5d1_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d1_gate.json").write_text(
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
    truth_output.to_csv(output_dir / "v3_stage5d1_truth.csv", index=False)

    source_paths = [
        config_path,
        resolved(config["contract"]),
        resolved(config["feasibility_audit"]),
        Path(__file__).resolve(),
        ROOT / "src/estimation/v3_state_sufficiency_residual_history.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/estimation/v3_honest_refit_inference.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
        resolved(config["stage3_truth"]),
        resolved(config["stage5c_truth"]),
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    manifest = {
        "stage": "V3_Stage_5D1_SSRHQ_Dual_Sentinel",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "workers": workers,
        "tasks": int(len(payloads)),
        "method_estimates": int(len(frames["estimates"])),
        "package_versions": package_versions(),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in output_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
