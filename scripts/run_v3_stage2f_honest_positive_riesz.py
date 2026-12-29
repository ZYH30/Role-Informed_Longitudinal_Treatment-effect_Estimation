#!/usr/bin/env python3
"""Run the frozen V3 Stage-2f two-block positive-Riesz development."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
from math import comb
import platform
from pathlib import Path
import sys
import time
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fixed_target_propensity_benchmark import fold_assignments  # noqa: E402
from scripts.run_v3_stage2e_positive_riesz_pilot import (  # noqa: E402
    TARGET,
    _correlation,
    _feature_map_from_base,
    _replication_inner as stage2e_replication_inner,
    _summarize_estimates,
    load_json,
    sha256,
)
from src.estimation.incremental_longitudinal import mean_estimate  # noqa: E402
from src.estimation.v3_generalized_riesz import (  # noqa: E402
    crossfit_recursive_sq_projected,
)
from src.estimation.v3_power_riesz import crossfit_recursive_bp_riesz  # noqa: E402
from src.estimation.v3_recursive_riesz import recursive_riesz_contribution  # noqa: E402
from src.estimation.v3_safe_targeting import (  # noqa: E402
    crossfit_q_backend,
    intervention_matrices,
    q_identity_error,
)
from src.simulation.known_graph_dgp import role_informed_q_features  # noqa: E402
from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp  # noqa: E402


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _replication_inner(payload)


def _basis_dimension(raw_feature_count: int, degree: int) -> int:
    return int(comb(raw_feature_count + degree, degree))


def _enrich_diagnostic(row: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(row)
    if not np.isfinite(float(enriched.get("basis_dimension", np.nan))):
        enriched["basis_dimension"] = _basis_dimension(
            int(enriched["raw_feature_count"]), int(enriched["degree"])
        )
    for name in (
        "training_domain_violation_fraction",
        "heldout_domain_violation_fraction",
        "heldout_domain_brake_fraction",
    ):
        if not np.isfinite(float(enriched.get(name, np.nan))):
            enriched[name] = 0.0
    for name in (
        "projection_cap",
        "heldout_projection_fraction",
        "heldout_raw_negative_fraction",
        "training_domain_minimum",
        "heldout_domain_minimum",
    ):
        if name not in enriched:
            enriched[name] = np.nan
    return enriched


def _replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        baseline_config,
        stage2,
        base_dgp,
        stage1,
        role_benchmark,
        role_config,
        oracle_roles,
        cell,
        cell_index,
        replication,
    ) = payload
    requested = [dict(item) for item in config["active_candidates"]]
    requested_names = {str(item["method"]) for item in requested}
    if len(requested_names) != len(requested):
        raise ValueError("duplicate active candidate")
    non_bp = [item for item in requested if str(item["loss"]) != "bp"]
    anchor = next(
        item
        for item in config["candidates"]
        if str(item["method"]) == "sq_safe_quadratic_c1_projected"
    )
    stage2e_config = deepcopy(config)
    stage2e_config["candidates"] = [dict(item) for item in non_bp]
    if not any(str(item["loss"]) == "sq_projected" for item in non_bp):
        stage2e_config["candidates"].append(dict(anchor))
    base_payload = (
        stage2e_config,
        baseline_config,
        stage2,
        base_dgp,
        stage1,
        role_benchmark,
        role_config,
        oracle_roles,
        cell,
        cell_index,
        replication,
    )
    base = stage2e_replication_inner(base_payload)
    common_source = base["integrity"][0]
    common_keys = (
        "cell_id",
        "family",
        "n",
        "confounding_strength",
        "nonlinearity",
        "positivity_strength",
        "replication",
        "discovery_seed",
        "estimation_seed",
    )
    common = {key: common_source[key] for key in common_keys}
    estimates = [
        row
        for row in base["estimates"]
        if row["method_family"] == "manual_propensity"
        or str(row["method"]) in requested_names
    ]
    diagnostic_rows = [
        _enrich_diagnostic(row)
        for row in base["positive_diagnostics"]
        if str(row["method"]) in requested_names
    ]
    analytic_rows = [
        row
        for row in base["analytic_comparison"]
        if str(row["method"]) in requested_names
    ]
    representation_rows = [
        row
        for row in base["representation_maps"]
        if str(row["method"]) in requested_names
    ]

    safe_map = _feature_map_from_base(
        base["representation_maps"], "sq_safe_quadratic_c1_projected"
    )
    estimation = simulate_v2_factorial_role_dgp(
        int(cell["n"]),
        int(common["estimation_seed"]),
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )
    base_seed = (
        int(config["random_seed"])
        + cell_index * 1_000_000
        + replication * 1000
    )
    assignments = fold_assignments(
        len(estimation),
        int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    q_components, _ = crossfit_q_backend(
        estimation,
        role_informed_q_features(),
        assignments,
        stage2["fixed_policy"],
        [float(value) for value in stage2["deltas"]],
        "shallow_lgbm",
        config["q_backend"],
        int(common["estimation_seed"]) + 100_000,
    )
    q_matrices = intervention_matrices(
        estimation,
        stage2["fixed_policy"],
        [float(value) for value in stage2["deltas"]],
    )
    q_identity_maximum = max(
        q_identity_error(estimation, q_components[delta], q_matrices[delta])
        for delta in sorted(q_matrices)
    )
    clusters = estimation["id"].to_numpy()
    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    true_g = estimation[["g0", "g1", "g2"]].to_numpy(dtype=float)
    low, high = min(q_matrices), max(q_matrices)

    for specification in requested:
        if str(specification["loss"]) != "bp":
            continue
        method = str(specification["method"])
        representers, diagnostics = crossfit_recursive_bp_riesz(
            estimation,
            safe_map,
            assignments,
            q_matrices,
            int(specification["degree"]),
            float(specification["ridge_constant"]),
            float(specification["omega"]),
            config["optimization"],
        )
        diagnostic_rows.extend(
            {
                "method": method,
                "feature_map": "v3_safe",
                **_enrich_diagnostic(row),
            }
            for row in diagnostics.to_dict("records")
        )
        for stage in range(3):
            representation_rows.append(
                {
                    **common,
                    "method": method,
                    "feature_map": "v3_safe",
                    "decision_time": stage,
                    "features": "|".join(safe_map[stage]),
                    "feature_count": len(safe_map[stage]),
                }
            )
        contributions: dict[float, np.ndarray] = {}
        for delta in sorted(q_matrices):
            contributions[delta] = recursive_riesz_contribution(
                estimation, q_components[delta], representers[delta]
            )
            q = q_matrices[delta]
            ratio = np.where(
                actions == 1, q / true_g, (1.0 - q) / (1.0 - true_g)
            )
            analytic = np.cumprod(ratio, axis=1)
            for stage in range(3):
                fitted = representers[delta][:, stage]
                target = analytic[:, stage]
                analytic_rows.append(
                    {
                        **common,
                        "method": method,
                        "delta": float(delta),
                        "decision_time": stage,
                        "rmse_vs_true_density_ratio": float(
                            np.sqrt(np.mean(np.square(fitted - target)))
                        ),
                        "correlation_with_true_density_ratio": _correlation(
                            fitted, target
                        ),
                    }
                )
        contrast = contributions[high] - contributions[low]
        estimates.append(
            {
                **common,
                "method": method,
                "base_method": method,
                "estimator": "positive_recursive_riesz",
                "method_family": "positive_recursive_riesz",
                "target": TARGET,
                "if_variance": float(np.var(contrast, ddof=1)),
                **mean_estimate(contrast, clusters),
            }
        )

    diagnostics_frame = pd.DataFrame(diagnostic_rows)
    if not np.isfinite(
        pd.DataFrame(estimates)[
            ["estimate", "se", "ci_lower", "ci_upper", "if_variance"]
        ].to_numpy(dtype=float)
    ).all():
        raise FloatingPointError("nonfinite Stage-2f estimate")
    optimizer_rows = diagnostics_frame.loc[
        ~diagnostics_frame["loss"].eq("sq_projected")
    ]
    sq_rows = diagnostics_frame.loc[
        diagnostics_frame["loss"].eq("sq_projected")
    ]
    bp_rows = diagnostics_frame.loc[diagnostics_frame["loss"].eq("bp")]
    sq_cap_violations = int(
        (
            sq_rows["heldout_maximum"]
            > sq_rows["projection_cap"] + 1e-10
        ).sum()
    ) if len(sq_rows) else 0
    base_integrity = base["integrity"][0]
    return {
        "estimates": estimates,
        "weights": base["weights"],
        "positive_diagnostics": [
            {**common, **row} for row in diagnostic_rows
        ],
        "analytic_comparison": analytic_rows,
        "representation_maps": representation_rows,
        "outcome_map_audit": base["outcome_map_audit"],
        "roles": base["roles"],
        "selectors": base["selectors"],
        "g_diagnostics": base["g_diagnostics"],
        "feature_maps": base["feature_maps"],
        "q_fit": base["q_fit"],
        "nonlinear_diagnostics": base["nonlinear_diagnostics"],
        "fold_support": base["fold_support"],
        "integrity": [
            {
                **common,
                "q_identity_error": max(
                    float(base_integrity["q_identity_error"]),
                    q_identity_maximum,
                ),
                "normalization_error": float(
                    base_integrity["normalization_error"]
                ),
                "fold_unassigned": int(base_integrity["fold_unassigned"]),
                "fold_support_violations": int(
                    base_integrity["fold_support_violations"]
                ),
                "history_only_violations": int(
                    base_integrity["history_only_violations"]
                ),
                "nonlinear_evidence_integrity": bool(
                    base_integrity["nonlinear_evidence_integrity"]
                ),
                "maximum_optimizer_gradient_error": float(
                    optimizer_rows["training_gradient_error"].max()
                ) if len(optimizer_rows) else 0.0,
                "maximum_sq_normal_equation_error": float(
                    sq_rows["training_gradient_error"].max()
                ) if len(sq_rows) else 0.0,
                "optimizer_nonconvergence": int(
                    (~optimizer_rows["converged"]).sum()
                ) if len(optimizer_rows) else 0,
                "optimizer_line_search_failures": int(
                    optimizer_rows["line_search_failed"].sum()
                ) if len(optimizer_rows) else 0,
                "bp_training_domain_violations": int(
                    bp_rows["training_domain_violation_fraction"].gt(0).sum()
                ) if len(bp_rows) else 0,
                "bp_heldout_domain_violations": int(
                    bp_rows["heldout_domain_violation_fraction"].gt(0).sum()
                ) if len(bp_rows) else 0,
                "sq_projection_cap_violations": sq_cap_violations,
                "dynamic_balance_nonconvergence": int(
                    base_integrity["dynamic_balance_nonconvergence"]
                ),
            }
        ],
    }


def _candidate_tables(
    performance: pd.DataFrame,
    diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manual = performance.loc[performance["estimator"].eq("sdr")]
    feasible = manual.loc[
        manual["base_method"].isin(config["feasible_reference_envelope"])
    ]
    envelope = (
        feasible.sort_values(["cell_id", "rmse", "base_method"])
        .groupby("cell_id", as_index=False)
        .first()[["cell_id", "base_method", "rmse"]]
        .rename(
            columns={
                "base_method": "strongest_feasible_method",
                "rmse": "strongest_feasible_rmse",
            }
        )
    )
    candidates = performance.loc[
        performance["estimator"].eq("positive_recursive_riesz")
    ].merge(envelope, on="cell_id", validate="many_to_one")
    candidates["relative_rmse_improvement"] = 1.0 - (
        candidates["rmse"] / candidates["strongest_feasible_rmse"]
    )
    loal_bias = float(
        manual.loc[
            manual["base_method"].eq("loal_algorithmic_adaptation"), "bias"
        ].abs().mean()
    )
    performance_summary = (
        candidates.groupby("base_method", as_index=False)
        .agg(
            mean_relative_rmse_improvement=(
                "relative_rmse_improvement", "mean"
            ),
            cells_improved=(
                "relative_rmse_improvement", lambda values: int((values > 0).sum())
            ),
            worst_cell_relative_rmse_improvement=(
                "relative_rmse_improvement", "min"
            ),
            mean_absolute_bias=("bias", lambda values: float(values.abs().mean())),
        )
        .rename(columns={"base_method": "method"})
    )
    performance_summary["loal_mean_absolute_bias"] = loal_bias
    performance_summary["mean_absolute_bias_increase_vs_loal"] = (
        performance_summary["mean_absolute_bias"] - loal_bias
    )

    work = diagnostics.copy()
    work["cap_violation"] = (
        work["loss"].eq("sq_projected")
        & work["heldout_maximum"].gt(work["projection_cap"] + 1e-10)
    )
    diagnostic_summary = (
        work.groupby(["method", "loss"], as_index=False)
        .agg(
            minimum_heldout_representer=("heldout_minimum", "min"),
            maximum_heldout_representer=("heldout_maximum", "max"),
            maximum_negative_fraction=("heldout_negative_fraction", "max"),
            maximum_training_gradient_error=(
                "training_gradient_error", "max"
            ),
            optimizer_converged_all=("converged", "all"),
            line_search_failures=("line_search_failed", "sum"),
            maximum_training_linear_clip_fraction=(
                "training_linear_clip_fraction", "max"
            ),
            maximum_heldout_linear_clip_fraction=(
                "heldout_linear_clip_fraction", "max"
            ),
            mean_heldout_moment_l2=("heldout_moment_l2", "mean"),
            maximum_heldout_moment=("heldout_moment_maximum", "max"),
            maximum_condition_number=("condition_number", "max"),
            maximum_basis_dimension=("basis_dimension", "max"),
            mean_projection_fraction=("heldout_projection_fraction", "mean"),
            maximum_raw_negative_fraction=(
                "heldout_raw_negative_fraction", "max"
            ),
            maximum_training_domain_violation_fraction=(
                "training_domain_violation_fraction", "max"
            ),
            maximum_heldout_domain_violation_fraction=(
                "heldout_domain_violation_fraction", "max"
            ),
            minimum_training_domain_base=("training_domain_minimum", "min"),
            minimum_heldout_domain_base=("heldout_domain_minimum", "min"),
            cap_violations=("cap_violation", "sum"),
        )
    )
    summary = performance_summary.merge(
        diagnostic_summary, on="method", validate="one_to_one"
    )
    rules = config["architecture_eligibility"]
    thresholds = config["integrity_thresholds"]
    summary["performance_pass"] = (
        summary["mean_relative_rmse_improvement"].ge(
            float(rules["minimum_mean_rmse_improvement"])
        )
        & summary["cells_improved"].ge(int(rules["minimum_cells_improved"]))
        & summary["worst_cell_relative_rmse_improvement"].ge(
            -float(rules["maximum_worst_cell_degradation"])
        )
        & summary["mean_absolute_bias_increase_vs_loal"].le(
            float(rules["maximum_mean_absolute_bias_increase_vs_loal"])
        )
    )
    summary["tail_pass"] = (
        summary["minimum_heldout_representer"].ge(0.0)
        & summary["maximum_negative_fraction"].le(
            float(rules["maximum_negative_fraction"])
        )
        & summary["maximum_heldout_representer"].le(
            float(rules["maximum_absolute_representer"])
        )
        & summary["cap_violations"].eq(0)
    )
    gradient_limit = float(thresholds["maximum_optimizer_gradient_error"])
    generalized_optimizer = (
        summary["optimizer_converged_all"]
        & summary["line_search_failures"].eq(0)
        & summary["maximum_training_gradient_error"].le(gradient_limit)
        & summary["maximum_training_linear_clip_fraction"].le(0.0)
        & summary["maximum_heldout_linear_clip_fraction"].le(0.0)
    )
    sq_optimizer = summary["maximum_training_gradient_error"].le(
        float(thresholds["maximum_sq_normal_equation_error"])
    )
    summary["optimizer_pass"] = np.where(
        summary["loss"].eq("sq_projected"),
        sq_optimizer,
        generalized_optimizer,
    )
    summary["domain_pass"] = np.where(
        summary["loss"].eq("bp"),
        summary["maximum_training_domain_violation_fraction"].le(0.0)
        & summary["maximum_heldout_domain_violation_fraction"].le(0.0),
        True,
    )
    summary["moment_pass"] = (
        summary["mean_heldout_moment_l2"].le(
            float(rules["maximum_mean_heldout_moment_l2"])
        )
        & summary["maximum_heldout_moment"].le(
            float(rules["maximum_heldout_moment"])
        )
    )
    summary["architecture_eligible"] = (
        summary["performance_pass"]
        & summary["tail_pass"]
        & summary["optimizer_pass"]
        & summary["domain_pass"]
        & summary["moment_pass"]
    )
    return (
        candidates.sort_values(["cell_id", "rmse", "base_method"]).reset_index(
            drop=True
        ),
        summary.sort_values(
            ["architecture_eligible", "mean_relative_rmse_improvement", "method"],
            ascending=[False, False, True],
        ).reset_index(drop=True),
    )


def _select_architecture(
    summary: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
    integrity_pass: bool,
) -> dict[str, Any]:
    eligible = summary.loc[summary["architecture_eligible"]].copy()
    interpretation_allowed = mode == "architecture"
    selected: pd.Series | None = None
    if len(eligible):
        maximum = float(eligible["mean_relative_rmse_improvement"].max())
        tolerance = float(
            config["architecture_eligibility"]["rmse_tie_tolerance"]
        )
        shortlist = eligible.loc[
            eligible["mean_relative_rmse_improvement"].ge(maximum - tolerance)
        ]
        selected = shortlist.sort_values(
            [
                "mean_heldout_moment_l2",
                "maximum_basis_dimension",
                "method",
            ]
        ).iloc[0]
    selection_pass = bool(
        interpretation_allowed and integrity_pass and selected is not None
    )
    return {
        "stage": "V3_Stage_2f_architecture_selection",
        "mode": mode,
        "interpretation_allowed": interpretation_allowed,
        "eligible_candidate_count": int(len(eligible)),
        "eligible_candidates": sorted(eligible["method"].astype(str).tolist()),
        "selected_method": None if selected is None else str(selected["method"]),
        "selected_loss": None if selected is None else str(selected["loss"]),
        "selected_mean_relative_rmse_improvement": (
            None
            if selected is None
            else float(selected["mean_relative_rmse_improvement"])
        ),
        "selected_mean_heldout_moment_l2": (
            None if selected is None else float(selected["mean_heldout_moment_l2"])
        ),
        "selected_maximum_representer": (
            None
            if selected is None
            else float(selected["maximum_heldout_representer"])
        ),
        "integrity_pass": bool(integrity_pass),
        "architecture_selection_pass": selection_pass,
        "evaluation_open": selection_pass,
        "stage2_development_pass": False,
        "stage3_q_robustness_open": False,
        "source_stage_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def _integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cell_count: int,
    replications: int,
) -> dict[str, Any]:
    integrity = frames["integrity"]
    duplicate_estimates = int(
        frames["estimates"].duplicated(
            ["cell_id", "replication", "method"]
        ).sum()
    )
    duplicate_diagnostics = int(
        frames["positive_diagnostics"].duplicated(
            [
                "cell_id",
                "replication",
                "method",
                "fold",
                "delta",
                "decision_time",
            ]
        ).sum()
    )
    required_numeric = {
        "estimates": ["estimate", "se", "ci_lower", "ci_upper", "if_variance"],
        "weights": ["mean", "p99", "maximum", "ess_fraction"],
        "positive_diagnostics": [
            "training_objective",
            "training_gradient_error",
            "heldout_objective",
            "heldout_moment_l2",
            "heldout_minimum",
            "heldout_maximum",
            "condition_number",
            "basis_dimension",
        ],
        "analytic_comparison": [
            "rmse_vs_true_density_ratio",
            "correlation_with_true_density_ratio",
        ],
    }
    nonfinite = {
        name: int(
            (~np.isfinite(frames[name][columns].to_numpy(dtype=float))).sum()
        )
        for name, columns in required_numeric.items()
    }
    thresholds = config["integrity_thresholds"]
    audit = {
        "expected_replications": int(cell_count * replications),
        "observed_replications": int(len(integrity)),
        "duplicate_estimate_keys": duplicate_estimates,
        "duplicate_diagnostic_keys": duplicate_diagnostics,
        "nonfinite_values": nonfinite,
        "maximum_q_identity_error": float(integrity["q_identity_error"].max()),
        "maximum_normalization_error": float(
            integrity["normalization_error"].max()
        ),
        "fold_unassigned": int(integrity["fold_unassigned"].sum()),
        "fold_support_violations": int(
            integrity["fold_support_violations"].sum()
        ),
        "history_only_violations": int(
            integrity["history_only_violations"].sum()
        ),
        "nonlinear_evidence_integrity_all": bool(
            integrity["nonlinear_evidence_integrity"].all()
        ),
        "optimizer_nonconvergence": int(
            integrity["optimizer_nonconvergence"].sum()
        ),
        "optimizer_line_search_failures": int(
            integrity["optimizer_line_search_failures"].sum()
        ),
        "bp_training_domain_violations": int(
            integrity["bp_training_domain_violations"].sum()
        ),
        "bp_heldout_domain_violations": int(
            integrity["bp_heldout_domain_violations"].sum()
        ),
        "sq_projection_cap_violations": int(
            integrity["sq_projection_cap_violations"].sum()
        ),
        "dynamic_balance_nonconvergence": int(
            integrity["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    audit["integrity_pass"] = bool(
        len(integrity) == cell_count * replications
        and duplicate_estimates == 0
        and duplicate_diagnostics == 0
        and not any(nonfinite.values())
        and audit["maximum_q_identity_error"]
        <= float(thresholds["maximum_q_identity_error"])
        and audit["maximum_normalization_error"]
        <= float(thresholds["maximum_normalization_error"])
        and audit["fold_unassigned"] == 0
        and audit["fold_support_violations"] == 0
        and audit["history_only_violations"] == 0
        and audit["nonlinear_evidence_integrity_all"]
    )
    return audit


def _evaluation_gate(
    estimates: pd.DataFrame,
    comparison: pd.DataFrame,
    candidate_summary: pd.DataFrame,
    config: dict[str, Any],
    integrity: dict[str, Any],
    winner: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    block = config["blocks"]["evaluation"]
    draws = int(block["bootstrap_draws"])
    rng = np.random.default_rng(int(block["bootstrap_seed"]))
    improvement_draws = []
    for row in comparison.itertuples(index=False):
        candidate = estimates.loc[
            estimates["cell_id"].eq(row.cell_id)
            & estimates["method"].eq(winner)
        ].sort_values("replication")
        reference = estimates.loc[
            estimates["cell_id"].eq(row.cell_id)
            & estimates["base_method"].eq(row.strongest_feasible_method)
            & estimates["estimator"].eq("sdr")
        ].sort_values("replication")
        paired = candidate[["replication", "error"]].merge(
            reference[["replication", "error"]],
            on="replication",
            suffixes=("_candidate", "_reference"),
            validate="one_to_one",
        )
        indices = rng.integers(0, len(paired), size=(draws, len(paired)))
        candidate_rmse = np.sqrt(
            np.mean(
                np.square(paired["error_candidate"].to_numpy()[indices]),
                axis=1,
            )
        )
        reference_rmse = np.sqrt(
            np.mean(
                np.square(paired["error_reference"].to_numpy()[indices]),
                axis=1,
            )
        )
        improvement_draws.append(1.0 - candidate_rmse / reference_rmse)
    mean_draw = np.column_stack(improvement_draws).mean(axis=1)
    lower, upper = np.quantile(mean_draw, [0.025, 0.975])
    bootstrap = {
        "bootstrap_seed": int(block["bootstrap_seed"]),
        "bootstrap_draws": draws,
        "ci_lower_95": float(lower),
        "ci_upper_95": float(upper),
        "probability_improvement_positive": float(np.mean(mean_draw > 0.0)),
    }

    row = candidate_summary.loc[candidate_summary["method"].eq(winner)].iloc[0]
    rules = config["evaluation_gate"]
    d5 = bool(
        row["mean_relative_rmse_improvement"]
        >= float(rules["minimum_mean_rmse_improvement"])
        and lower > float(rules["minimum_bootstrap_ci_lower"])
        and int(row["cells_improved"]) >= int(rules["minimum_cells_improved"])
        and row["worst_cell_relative_rmse_improvement"]
        >= -float(rules["maximum_worst_cell_degradation"])
    )
    d6 = bool(
        row["mean_absolute_bias_increase_vs_loal"]
        <= float(rules["maximum_mean_absolute_bias_increase_vs_loal"])
    )
    representer_pass = bool(
        row["tail_pass"]
        and row["optimizer_pass"]
        and row["domain_pass"]
        and row["moment_pass"]
    )
    development_pass = bool(
        integrity["integrity_pass"] and d5 and d6 and representer_pass
    )
    gate = {
        "stage": "V3_Stage_2f_independent_evaluation",
        "winner": winner,
        "mean_relative_rmse_improvement": float(
            row["mean_relative_rmse_improvement"]
        ),
        "bootstrap_ci_lower_95": float(lower),
        "bootstrap_ci_upper_95": float(upper),
        "cells_improved": int(row["cells_improved"]),
        "worst_cell_relative_rmse_improvement": float(
            row["worst_cell_relative_rmse_improvement"]
        ),
        "mean_absolute_bias": float(row["mean_absolute_bias"]),
        "loal_mean_absolute_bias": float(row["loal_mean_absolute_bias"]),
        "mean_absolute_bias_increase_vs_loal": float(
            row["mean_absolute_bias_increase_vs_loal"]
        ),
        "v3_d5_pass": d5,
        "v3_d6_pass": d6,
        "representer_safety_pass": representer_pass,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "stage2_development_pass": development_pass,
        "stage3_q_robustness_open": development_pass,
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    return gate, bootstrap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage2f_honest_positive_riesz_v1.json"
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "architecture", "evaluation"),
        default="smoke",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    started = time.time()
    config = load_json(args.config)
    block = config["blocks"][args.mode]
    config["random_seed"] = int(block["random_seed"])
    selection_record: dict[str, Any] | None = None
    selection_path = (
        PROJECT_ROOT
        / config["output_dir"]
        / "architecture"
        / "v3_stage2f_selection.json"
    )
    if args.mode == "evaluation":
        if not selection_path.exists():
            raise FileNotFoundError("architecture selection record is required")
        selection_record = json.loads(selection_path.read_text(encoding="utf-8"))
        if not bool(selection_record["architecture_selection_pass"]):
            raise RuntimeError("architecture selection did not pass")
        selected_method = str(selection_record["selected_method"])
        config["active_candidates"] = [
            item
            for item in config["candidates"]
            if str(item["method"]) == selected_method
        ]
        if len(config["active_candidates"]) != 1:
            raise ValueError("selected method does not resolve uniquely")
    else:
        config["active_candidates"] = [dict(item) for item in config["candidates"]]

    baseline_config = load_json(config["stage2d_baseline_config"])
    for key in (
        "random_seed",
        "discovery_seed_offset",
        "estimation_seed_offset",
        "fold_seed_offset",
        "crossfit_folds",
        "q_backend",
    ):
        baseline_config[key] = config[key]
    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(baseline_config["base_dgp_config"])
    stage1 = load_json(baseline_config["stage1_config"])
    role_benchmark = load_json(baseline_config["role_benchmark_config"])
    role_config = load_json(baseline_config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / baseline_config["oracle_roles_path"])
    truth = pd.read_csv(PROJECT_ROOT / baseline_config["truth_path"])
    cells = stage2["cells"]
    replications = int(block["replications"])
    output_root = PROJECT_ROOT / config["output_dir"] / args.mode
    output_root.mkdir(parents=True, exist_ok=True)

    payloads = [
        (
            config,
            baseline_config,
            stage2,
            base_dgp,
            stage1,
            role_benchmark,
            role_config,
            oracle_roles,
            cell,
            cell_index,
            replication,
        )
        for cell_index, cell in enumerate(cells)
        for replication in range(replications)
    ]
    names = (
        "estimates",
        "weights",
        "positive_diagnostics",
        "analytic_comparison",
        "representation_maps",
        "outcome_map_audit",
        "roles",
        "selectors",
        "g_diagnostics",
        "feature_maps",
        "q_fit",
        "nonlinear_diagnostics",
        "fold_support",
        "integrity",
    )
    accumulators: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, result in enumerate(
            executor.map(_replication, payloads), start=1
        ):
            for name, rows in result.items():
                accumulators[name].extend(rows)
            if completed % 4 == 0 or completed == len(payloads):
                print(f"completed {completed}/{len(payloads)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in accumulators.items()}
    performance = _summarize_estimates(frames["estimates"], truth)
    comparison, candidate_summary = _candidate_tables(
        performance, frames["positive_diagnostics"], config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    bootstrap: dict[str, Any] | None = None
    if args.mode == "evaluation":
        winner = str(selection_record["selected_method"])
        gate, bootstrap = _evaluation_gate(
            frames["estimates"],
            comparison,
            candidate_summary,
            config,
            integrity,
            winner,
        )
    else:
        gate = _select_architecture(
            candidate_summary, config, args.mode, integrity["integrity_pass"]
        )

    output_files = {
        "v3_stage2f_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2f_performance_by_cell.csv": performance,
        "v3_stage2f_comparison_by_cell.csv": comparison,
        "v3_stage2f_candidate_summary.csv": candidate_summary,
        "v3_stage2f_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2f_positive_riesz_diagnostics.csv": frames[
            "positive_diagnostics"
        ],
        "v3_stage2f_riesz_vs_analytic.csv": frames["analytic_comparison"],
        "v3_stage2f_representation_maps.csv": frames["representation_maps"],
        "v3_stage2f_outcome_map_audit.csv": frames["outcome_map_audit"],
        "v3_stage2f_role_metrics.csv": frames["roles"],
        "v3_stage2f_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2f_g_fit_diagnostics.csv": frames["g_diagnostics"],
        "v3_stage2f_crossfit_feature_maps.csv": frames["feature_maps"],
        "v3_stage2f_q_fit_diagnostics.csv": frames["q_fit"],
        "v3_stage2f_nonlinear_role_diagnostics.csv": frames[
            "nonlinear_diagnostics"
        ],
        "v3_stage2f_fold_support.csv": frames["fold_support"],
        "v3_stage2f_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2f_truth.csv": truth.loc[truth["target"].eq(TARGET)].copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2f_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2f_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    extra_outputs = ["v3_stage2f_integrity.json", "v3_stage2f_gate.json"]
    if args.mode == "architecture":
        (output_root / "v3_stage2f_selection.json").write_text(
            json.dumps(gate, indent=2), encoding="utf-8"
        )
        extra_outputs.append("v3_stage2f_selection.json")
    if selection_record is not None:
        (output_root / "v3_stage2f_locked_selection.json").write_text(
            json.dumps(selection_record, indent=2), encoding="utf-8"
        )
        extra_outputs.append("v3_stage2f_locked_selection.json")
    if bootstrap is not None:
        (output_root / "v3_stage2f_bootstrap.json").write_text(
            json.dumps(bootstrap, indent=2), encoding="utf-8"
        )
        extra_outputs.append("v3_stage2f_bootstrap.json")

    source_paths = [
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_power_riesz.py",
        PROJECT_ROOT / "src/estimation/v3_generalized_riesz.py",
        PROJECT_ROOT / "scripts/run_v3_stage2e_positive_riesz_pilot.py",
        PROJECT_ROOT / "src/estimation/v3_recursive_riesz.py",
        PROJECT_ROOT / config["stage2d_baseline_config"],
    ]
    if args.mode == "evaluation":
        source_paths.append(selection_path)
    manifest = {
        "stage": f"V3_Stage_2f_{args.mode}",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(
            started, tz=timezone.utc
        ).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "workers": int(args.workers),
        "replications_per_cell": replications,
        "active_candidates": [
            str(item["method"]) for item in config["active_candidates"]
        ],
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path)
            for path in source_paths
        },
        "output_sha256": {
            filename: sha256(output_root / filename)
            for filename in [*output_files, *extra_outputs]
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
