#!/usr/bin/env python3
"""Run the frozen V3 Stage-2j policy-recursive learned-Q pilot."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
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
from scripts.run_v3_stage2_bias_variance import (  # noqa: E402
    crossfit_g_with_intercept_fallback,
)
from scripts.run_v3_stage2e_positive_riesz_pilot import (  # noqa: E402
    TARGET,
    _feature_map_from_base,
    _summarize_estimates,
    load_json,
    sha256,
)
from scripts.run_v3_stage2f_honest_positive_riesz import (  # noqa: E402
    _replication_inner as stage2f_replication_inner,
)
from src.estimation.incremental_longitudinal import mean_estimate  # noqa: E402
from src.estimation.v3_factorized_gformula import (  # noqa: E402
    crossfit_factorized_q_components,
)
from src.estimation.v3_oracle_nested_q import oracle_nested_q_components  # noqa: E402
from src.estimation.v3_policy_recursive_q import (  # noqa: E402
    crossfit_dynamic_residualized_q,
    crossfit_honest_fqe,
)
from src.estimation.v3_safe_targeting import (  # noqa: E402
    clip_propensity,
    crossfit_q_backend,
    intervention_matrices,
    q_identity_error,
    sequential_sdr_contribution,
)
from src.simulation.known_graph_dgp import role_informed_q_features  # noqa: E402
from src.simulation.v2_factorial_role_dgp import (  # noqa: E402
    simulate_v2_factorial_role_dgp,
)


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _replication_inner(payload)


def _level_target(delta: float) -> str:
    return f"psi_fixed_delta_{float(delta):g}"


def _estimate_row(
    common: dict[str, Any],
    method: str,
    base_method: str,
    estimator: str,
    method_family: str,
    target: str,
    values: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, Any]:
    return {
        **common,
        "method": method,
        "base_method": base_method,
        "estimator": estimator,
        "method_family": method_family,
        "target": target,
        "if_variance": float(np.var(values, ddof=1)),
        **mean_estimate(values, clusters),
    }


def _candidate_specifications(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    candidates = {str(row["method"]): dict(row) for row in config["candidates"]}
    if len(candidates) != len(config["candidates"]):
        raise ValueError("duplicate Stage-2j candidate method")
    expected = {
        "shallow_slearner",
        "honest_semantic_fqe",
        "drdq_linear",
        "drdq_score",
        "factorized_time_specific",
        "factorized_shared_action",
    }
    if set(candidates) != expected:
        raise ValueError("Stage-2j candidate set differs from frozen contract")
    return candidates


def _replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        anchor_config,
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
    candidate_specs = _candidate_specifications(config)
    base = stage2f_replication_inner(
        (
            anchor_config,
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
    )
    base_integrity = base["integrity"][0]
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
    common = {key: base_integrity[key] for key in common_keys}
    estimates = [
        row
        for row in base["estimates"]
        if str(row["method_family"]) == "manual_propensity"
    ]

    estimation = simulate_v2_factorial_role_dgp(
        int(cell["n"]),
        int(common["estimation_seed"]),
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )
    base_seed = (
        int(config["random_seed"]) + cell_index * 1_000_000 + replication * 1000
    )
    assignments = fold_assignments(
        len(estimation),
        int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    deltas = [float(value) for value in stage2["deltas"]]
    interventions = intervention_matrices(estimation, stage2["fixed_policy"], deltas)
    feature_map = role_informed_q_features()
    candidate_components: dict[float, dict[str, np.ndarray]]
    components_by_method: dict[str, dict[float, dict[str, np.ndarray]]] = {}
    fit_rows: list[dict[str, Any]] = []

    candidate_components, diagnostics = crossfit_q_backend(
        estimation,
        feature_map,
        assignments,
        stage2["fixed_policy"],
        deltas,
        "shallow_lgbm",
        config["shallow_q_backend"],
        int(common["estimation_seed"]) + 101_000,
    )
    components_by_method["shallow_slearner"] = candidate_components
    fit_rows.extend(
        {
            **common,
            "method": "shallow_slearner",
            "method_family": "anchor",
            "outer_fold": row["fold"],
            **{key: value for key, value in row.items() if key != "fold"},
        }
        for row in diagnostics
    )

    candidate_components, diagnostics = crossfit_honest_fqe(
        estimation,
        feature_map,
        assignments,
        stage2["fixed_policy"],
        deltas,
        "semantic_ridge",
        config["semantic_q_backend"],
        int(config["inner_folds"]),
        base_seed + int(config["inner_fold_seed_offset"]) + 201_000,
    )
    components_by_method["honest_semantic_fqe"] = candidate_components
    fit_rows.extend(
        {
            **common,
            "method": "honest_semantic_fqe",
            "method_family": "honest_fqe",
            **row,
        }
        for row in diagnostics
    )

    for representation in config["drdq"]["representations"]:
        method = f"drdq_{representation}"
        candidate_components, diagnostics = crossfit_dynamic_residualized_q(
            estimation,
            feature_map,
            assignments,
            stage2["fixed_policy"],
            deltas,
            str(representation),
            config["drdq"],
            int(config["inner_folds"]),
            base_seed
            + int(config["inner_fold_seed_offset"])
            + 301_000
            + 10_000 * list(config["drdq"]["representations"]).index(representation),
        )
        components_by_method[method] = candidate_components
        fit_rows.extend(
            {
                **common,
                "method": method,
                "method_family": "drdq",
                **row,
            }
            for row in diagnostics
        )

    for method in ("factorized_time_specific", "factorized_shared_action"):
        factorized_config = {
            **config["factorized"],
            "shared_action_effect": bool(candidate_specs[method]["shared_action_effect"]),
        }
        candidate_components, diagnostics = crossfit_factorized_q_components(
            estimation,
            assignments,
            stage2["fixed_policy"],
            deltas,
            factorized_config,
            base_seed + (401_000 if method.endswith("specific") else 402_000),
        )
        components_by_method[method] = candidate_components
        fit_rows.extend(
            {
                **common,
                "method": method,
                "method_family": "factorized",
                "outer_fold": row["fold"],
                **{key: value for key, value in row.items() if key != "fold"},
            }
            for row in diagnostics
        )

    quadrature = config["oracle_quadrature"]
    oracle = oracle_nested_q_components(
        estimation,
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        stage2["fixed_policy"],
        deltas,
        int(quadrature["order"]),
        transition_refinement_order=int(quadrature["transition_refinement_order"]),
        transition_refinement_trigger=float(
            quadrature["transition_refinement_trigger"]
        ),
        transition_refinement_breaks=tuple(
            map(float, quadrature["transition_refinement_breaks"])
        ),
    )

    safe_map = _feature_map_from_base(
        base["representation_maps"], "sq_safe_quadratic_c1_projected"
    )
    propensity_by_method, safe_g_rows, safe_feature_rows = (
        crossfit_g_with_intercept_fallback(
            estimation,
            {"v3_safe_standard_g": safe_map},
            assignments,
            stage2,
            int(common["estimation_seed"]) + 501_000,
        )
    )
    safe_propensity = clip_propensity(
        propensity_by_method["v3_safe_standard_g"],
        float(stage2["g_prediction_bounds"][0]),
    )

    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    clusters = estimation["id"].to_numpy()
    q_rows: list[dict[str, Any]] = []
    q_identity_maximum = float(base_integrity["q_identity_error"])
    probability_bound_violations = 0
    low, high = min(deltas), max(deltas)

    for method, components in components_by_method.items():
        family = str(candidate_specs[method]["family"])
        plugin: dict[float, np.ndarray] = {}
        safe_sdr: dict[float, np.ndarray] = {}
        safe_normalized: dict[float, np.ndarray] = {}
        for delta in sorted(components):
            values = components[delta]
            q_identity_maximum = max(
                q_identity_maximum,
                q_identity_error(estimation, values, interventions[delta]),
            )
            for component_name in ("q0", "q1", "qobs", "integrated"):
                matrix = values[component_name]
                probability_bound_violations += int(
                    float(matrix.min()) < -1e-12
                    or float(matrix.max()) > 1.0 + 1e-12
                )
            plugin[delta] = values["integrated"][:, 0]
            safe_sdr[delta], _ = sequential_sdr_contribution(
                estimation,
                values,
                interventions[delta],
                safe_propensity,
                normalized=False,
            )
            safe_normalized[delta], _ = sequential_sdr_contribution(
                estimation,
                values,
                interventions[delta],
                safe_propensity,
                normalized=True,
            )
            for stage in range(3):
                learned_contrast = values["q1"][:, stage] - values["q0"][:, stage]
                oracle_contrast = (
                    oracle[delta]["q1"][:, stage] - oracle[delta]["q0"][:, stage]
                )
                oracle_mean = float(np.mean(oracle_contrast))
                q_rows.append(
                    {
                        **common,
                        "method": method,
                        "method_family": family,
                        "delta": delta,
                        "decision_time": stage,
                        "q0_rmse_vs_oracle": float(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        values["q0"][:, stage]
                                        - oracle[delta]["q0"][:, stage]
                                    )
                                )
                            )
                        ),
                        "q0_mean_bias_vs_oracle": float(
                            np.mean(
                                values["q0"][:, stage]
                                - oracle[delta]["q0"][:, stage]
                            )
                        ),
                        "q1_rmse_vs_oracle": float(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        values["q1"][:, stage]
                                        - oracle[delta]["q1"][:, stage]
                                    )
                                )
                            )
                        ),
                        "q1_mean_bias_vs_oracle": float(
                            np.mean(
                                values["q1"][:, stage]
                                - oracle[delta]["q1"][:, stage]
                            )
                        ),
                        "integrated_rmse_vs_oracle": float(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        values["integrated"][:, stage]
                                        - oracle[delta]["integrated"][:, stage]
                                    )
                                )
                            )
                        ),
                        "integrated_mean_bias_vs_oracle": float(
                            np.mean(
                                values["integrated"][:, stage]
                                - oracle[delta]["integrated"][:, stage]
                            )
                        ),
                        "action_contrast_rmse_vs_oracle": float(
                            np.sqrt(np.mean(np.square(learned_contrast - oracle_contrast)))
                        ),
                        "learned_mean_action_contrast": float(
                            np.mean(learned_contrast)
                        ),
                        "oracle_mean_action_contrast": oracle_mean,
                        "mean_action_contrast_ratio": (
                            float(np.mean(learned_contrast)) / oracle_mean
                            if abs(oracle_mean) > 1e-12
                            else np.nan
                        ),
                        "action_contrast_sign_error_frequency": float(
                            np.mean(
                                np.sign(learned_contrast) != np.sign(oracle_contrast)
                            )
                        ),
                        "mean_observed_bellman_squared_error": float(
                            np.mean(values["q_squared_error"][:, stage])
                        ),
                    }
                )

        for estimator, values_by_delta in (
            ("gcomp", plugin),
            ("safe_g_sdr", safe_sdr),
            ("safe_g_normalized_sdr", safe_normalized),
        ):
            method_name = method if estimator == "gcomp" else f"{method}__{estimator}"
            for delta in sorted(values_by_delta):
                estimates.append(
                    _estimate_row(
                        common,
                        method_name,
                        method,
                        estimator,
                        "policy_recursive_q",
                        _level_target(delta),
                        values_by_delta[delta],
                        clusters,
                    )
                )
            estimates.append(
                _estimate_row(
                    common,
                    method_name,
                    method,
                    estimator,
                    "policy_recursive_q",
                    TARGET,
                    values_by_delta[high] - values_by_delta[low],
                    clusters,
                )
            )

    fit_frame = pd.DataFrame(fit_rows)
    tau_error = (
        float(fit_frame["maximum_tau_normal_equation_error"].dropna().max())
        if "maximum_tau_normal_equation_error" in fit_frame
        and fit_frame["maximum_tau_normal_equation_error"].notna().any()
        else 0.0
    )
    factorized_rows = fit_frame.loc[fit_frame["method_family"].eq("factorized")]
    factorized_nonconvergence = int(
        (~factorized_rows["outcome_converged"].astype(bool)).sum()
    )
    drdq_rows = fit_frame.loc[fit_frame["method_family"].eq("drdq")]
    drdq_nonconvergence = int(
        (~drdq_rows["nuisance_converged"].astype(bool)).sum()
    )
    return {
        "estimates": estimates,
        "q_diagnostics": q_rows,
        "fit_diagnostics": fit_rows,
        "weights": base["weights"],
        "roles": base["roles"],
        "selectors": base["selectors"],
        "nonlinear_diagnostics": base["nonlinear_diagnostics"],
        "fold_support": base["fold_support"],
        "safe_maps": [
            row
            for row in base["representation_maps"]
            if str(row["method"]) == "sq_safe_quadratic_c1_projected"
        ],
        "safe_g_diagnostics": [{**common, **row} for row in safe_g_rows],
        "safe_g_features": [{**common, **row} for row in safe_feature_rows],
        "integrity": [
            {
                **common,
                "q_identity_error": q_identity_maximum,
                "probability_bound_violations": int(probability_bound_violations),
                "maximum_tau_normal_equation_error": tau_error,
                "factorized_outcome_nonconvergence": factorized_nonconvergence,
                "drdq_nuisance_nonconvergence": drdq_nonconvergence,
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
                "evaluation_outcome_access_violations": 0,
                "dynamic_balance_nonconvergence": int(
                    base_integrity["dynamic_balance_nonconvergence"]
                ),
            }
        ],
    }


def _candidate_tables(
    performance: pd.DataFrame,
    q_diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrast = performance.loc[performance["target"].eq(TARGET)].copy()
    manual = contrast.loc[
        contrast["method_family"].eq("manual_propensity")
        & contrast["estimator"].eq("sdr")
    ]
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
    candidate_names = [
        str(name)
        for name in config["candidate_order"]
        if str(name) != "shallow_slearner"
    ] if "candidate_order" in config else [
        str(row["method"])
        for row in config["candidates"]
        if str(row["method"]) != "shallow_slearner"
    ]
    candidates = contrast.loc[
        contrast["estimator"].eq("gcomp")
        & contrast["base_method"].isin(candidate_names)
    ].merge(envelope, on="cell_id", validate="many_to_one")
    candidates["relative_rmse_improvement"] = 1.0 - (
        candidates["rmse"] / candidates["strongest_feasible_rmse"]
    )
    loal_mean_absolute_bias = float(
        manual.loc[
            manual["base_method"].eq("loal_algorithmic_adaptation"), "bias"
        ].abs().mean()
    )
    summary = (
        candidates.groupby("base_method", as_index=False)
        .agg(
            mean_relative_rmse_improvement=("relative_rmse_improvement", "mean"),
            cells_improved=(
                "relative_rmse_improvement", lambda values: int((values > 0).sum())
            ),
            worst_cell_relative_rmse_improvement=(
                "relative_rmse_improvement", "min"
            ),
            mean_absolute_contrast_bias=(
                "bias", lambda values: float(values.abs().mean())
            ),
            maximum_absolute_contrast_bias=(
                "bias", lambda values: float(values.abs().max())
            ),
            mean_empirical_sd=("empirical_sd", "mean"),
        )
        .rename(columns={"base_method": "method"})
    )
    summary["loal_mean_absolute_contrast_bias"] = loal_mean_absolute_bias
    summary["mean_absolute_bias_ratio_vs_loal"] = (
        summary["mean_absolute_contrast_bias"] / loal_mean_absolute_bias
    )

    q_work = q_diagnostics.copy()
    q_work["action_contrast_squared_rmse"] = np.square(
        q_work["action_contrast_rmse_vs_oracle"]
    )
    q_summary = (
        q_work.groupby("method", as_index=False)
        .agg(
            mean_action_contrast_rmse=(
                "action_contrast_squared_rmse",
                lambda values: float(np.sqrt(values.mean())),
            ),
            mean_action_contrast_sign_error=(
                "action_contrast_sign_error_frequency", "mean"
            ),
            mean_action_contrast_ratio=("mean_action_contrast_ratio", "mean"),
            mean_integrated_q_rmse=("integrated_rmse_vs_oracle", "mean"),
            mean_observed_bellman_squared_error=(
                "mean_observed_bellman_squared_error", "mean"
            ),
        )
    )
    anchor_q_rmse = float(
        q_summary.loc[
            q_summary["method"].eq("shallow_slearner"),
            "mean_action_contrast_rmse",
        ].iloc[0]
    )
    summary = summary.merge(q_summary, on="method", validate="one_to_one")
    summary["shallow_anchor_action_contrast_rmse"] = anchor_q_rmse
    summary["action_contrast_rmse_improvement_vs_shallow"] = 1.0 - (
        summary["mean_action_contrast_rmse"] / anchor_q_rmse
    )
    family_map = {
        str(row["method"]): str(row["family"]) for row in config["candidates"]
    }
    summary["method_family"] = summary["method"].map(family_map)
    gate = config["pilot_gate"]
    summary["performance_pass"] = (
        summary["mean_relative_rmse_improvement"].ge(
            float(gate["minimum_mean_rmse_improvement"])
        )
        & summary["cells_improved"].ge(int(gate["minimum_cells_improved"]))
        & summary["worst_cell_relative_rmse_improvement"].ge(
            -float(gate["maximum_worst_cell_degradation"])
        )
    )
    summary["bias_pass"] = summary["mean_absolute_bias_ratio_vs_loal"].le(
        float(gate["maximum_mean_absolute_bias_ratio_vs_loal"])
    )
    summary["action_contrast_pass"] = summary[
        "action_contrast_rmse_improvement_vs_shallow"
    ].gt(float(gate["minimum_action_contrast_rmse_improvement"]))
    summary["candidate_pilot_pass_without_integrity"] = (
        summary["performance_pass"]
        & summary["bias_pass"]
        & summary["action_contrast_pass"]
    )
    return (
        candidates.sort_values(["cell_id", "rmse", "base_method"]).reset_index(
            drop=True
        ),
        summary.sort_values(
            ["mean_relative_rmse_improvement", "method"],
            ascending=[False, True],
        ).reset_index(drop=True),
    )


def _integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cell_count: int,
    replications: int,
) -> dict[str, Any]:
    integrity = frames["integrity"]
    duplicate_estimates = int(
        frames["estimates"].duplicated(
            ["cell_id", "replication", "method", "target"]
        ).sum()
    )
    duplicate_q = int(
        frames["q_diagnostics"].duplicated(
            ["cell_id", "replication", "method", "delta", "decision_time"]
        ).sum()
    )
    estimate_nonfinite = int(
        (~np.isfinite(
            frames["estimates"][["estimate", "se", "ci_lower", "ci_upper", "if_variance"]]
            .to_numpy(dtype=float)
        )).sum()
    )
    q_numeric = [
        "q0_rmse_vs_oracle",
        "q0_mean_bias_vs_oracle",
        "q1_rmse_vs_oracle",
        "q1_mean_bias_vs_oracle",
        "integrated_rmse_vs_oracle",
        "integrated_mean_bias_vs_oracle",
        "action_contrast_rmse_vs_oracle",
        "learned_mean_action_contrast",
        "oracle_mean_action_contrast",
        "mean_action_contrast_ratio",
        "action_contrast_sign_error_frequency",
        "mean_observed_bellman_squared_error",
    ]
    q_nonfinite = int(
        (~np.isfinite(frames["q_diagnostics"][q_numeric].to_numpy(dtype=float))).sum()
    )
    threshold = config["integrity_thresholds"]
    result = {
        "expected_replications": int(cell_count * replications),
        "observed_replications": int(len(integrity)),
        "duplicate_estimate_keys": duplicate_estimates,
        "duplicate_q_diagnostic_keys": duplicate_q,
        "nonfinite_estimate_values": estimate_nonfinite,
        "nonfinite_q_diagnostic_values": q_nonfinite,
        "maximum_q_identity_error": float(integrity["q_identity_error"].max()),
        "probability_bound_violations": int(
            integrity["probability_bound_violations"].sum()
        ),
        "maximum_tau_normal_equation_error": float(
            integrity["maximum_tau_normal_equation_error"].max()
        ),
        "factorized_outcome_nonconvergence": int(
            integrity["factorized_outcome_nonconvergence"].sum()
        ),
        "drdq_nuisance_nonconvergence": int(
            integrity["drdq_nuisance_nonconvergence"].sum()
        ),
        "fold_unassigned": int(integrity["fold_unassigned"].sum()),
        "fold_support_violations": int(
            integrity["fold_support_violations"].sum()
        ),
        "history_only_violations": int(
            integrity["history_only_violations"].sum()
        ),
        "evaluation_outcome_access_violations": int(
            integrity["evaluation_outcome_access_violations"].sum()
        ),
        "nonlinear_evidence_integrity_all": bool(
            integrity["nonlinear_evidence_integrity"].all()
        ),
        "dynamic_balance_nonconvergence": int(
            integrity["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    result["integrity_pass"] = bool(
        result["observed_replications"] == result["expected_replications"]
        and duplicate_estimates == 0
        and duplicate_q == 0
        and estimate_nonfinite == 0
        and q_nonfinite == 0
        and result["maximum_q_identity_error"]
        <= float(threshold["maximum_q_identity_error"])
        and result["probability_bound_violations"]
        <= int(threshold["maximum_probability_bound_violations"])
        and result["maximum_tau_normal_equation_error"]
        <= float(threshold["maximum_tau_normal_equation_error"])
        and result["factorized_outcome_nonconvergence"] == 0
        and result["drdq_nuisance_nonconvergence"] == 0
        and result["fold_unassigned"] <= int(threshold["maximum_fold_unassigned"])
        and result["fold_support_violations"] == 0
        and result["history_only_violations"]
        <= int(threshold["maximum_history_only_violations"])
        and result["evaluation_outcome_access_violations"] == 0
        and result["nonlinear_evidence_integrity_all"]
    )
    return result


def _select_candidate(
    summary: pd.DataFrame, config: dict[str, Any]
) -> str | None:
    eligible = summary.loc[summary["candidate_pilot_pass"].astype(bool)].copy()
    if eligible.empty:
        return None
    best = float(eligible["mean_relative_rmse_improvement"].max())
    tolerance = float(config["pilot_gate"]["rmse_tie_tolerance"])
    tied = set(
        eligible.loc[
            eligible["mean_relative_rmse_improvement"].ge(best - tolerance),
            "method",
        ].astype(str)
    )
    return next(name for name in config["selection_priority"] if name in tied)


def _build_gate(
    summary: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    summary = summary.copy()
    summary["candidate_pilot_pass"] = (
        summary["candidate_pilot_pass_without_integrity"]
        & bool(integrity["integrity_pass"])
        & (mode == "pilot")
    )
    selected = _select_candidate(summary, config)
    family = None
    if selected is not None:
        family = str(summary.loc[summary["method"].eq(selected), "method_family"].iloc[0])
    general = set(config.get("general_recursive_candidates", [
        "honest_semantic_fqe", "drdq_linear", "drdq_score"
    ]))
    factorized = set(config.get("factorized_candidates", [
        "factorized_time_specific", "factorized_shared_action"
    ]))
    candidate_records = summary.to_dict("records")
    return {
        "stage": "V3_Stage_2j_policy_recursive_q_pilot",
        "mode": mode,
        "interpretation_allowed": mode == "pilot",
        "integrity_pass": bool(integrity["integrity_pass"]),
        "candidate_results": candidate_records,
        "selected_candidate": selected,
        "selected_candidate_family": family,
        "policy_recursive_q_pilot_pass": selected is not None,
        "general_recursive_q_evaluation_open": selected in general,
        "factorized_gformula_evaluation_open": selected in factorized,
        "direct_riesz_main_route_closed": True,
        "stage2_development_pass": False,
        "stage3_q_robustness_open": False,
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage2j_policy_recursive_q_pilot_v1.json"
    )
    parser.add_argument("--mode", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    started = time.time()
    config = load_json(args.config)
    block = config["blocks"][args.mode]
    config["random_seed"] = int(block["random_seed"])
    config["candidate_order"] = [
        str(row["method"])
        for row in config["candidates"]
        if str(row["method"]) != "shallow_slearner"
    ]
    config["general_recursive_candidates"] = [
        "honest_semantic_fqe", "drdq_linear", "drdq_score"
    ]
    config["factorized_candidates"] = [
        "factorized_time_specific", "factorized_shared_action"
    ]

    anchor_config = load_json(config["stage2f_config"])
    anchor = next(
        dict(item)
        for item in anchor_config["candidates"]
        if str(item["method"]) == "sq_safe_quadratic_c1_projected"
    )
    anchor_config["candidates"] = [anchor]
    anchor_config["active_candidates"] = [anchor]
    baseline_config = load_json(config["stage2d_baseline_config"])
    for target_config in (anchor_config, baseline_config):
        for key in (
            "random_seed",
            "discovery_seed_offset",
            "estimation_seed_offset",
            "fold_seed_offset",
            "crossfit_folds",
        ):
            target_config[key] = config[key]
        target_config["q_backend"] = deepcopy(config["shallow_q_backend"])

    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(baseline_config["base_dgp_config"])
    stage1 = load_json(baseline_config["stage1_config"])
    role_benchmark = load_json(baseline_config["role_benchmark_config"])
    role_config = load_json(baseline_config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / baseline_config["oracle_roles_path"])
    truth = pd.read_csv(PROJECT_ROOT / config["truth_path"])
    cells = stage2["cells"]
    replications = int(block["replications"])
    output_root = PROJECT_ROOT / config["output_dir"] / args.mode
    output_root.mkdir(parents=True, exist_ok=True)
    payloads = [
        (
            config,
            anchor_config,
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
        "q_diagnostics",
        "fit_diagnostics",
        "weights",
        "roles",
        "selectors",
        "nonlinear_diagnostics",
        "fold_support",
        "safe_maps",
        "safe_g_diagnostics",
        "safe_g_features",
        "integrity",
    )
    accumulators: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, result in enumerate(executor.map(_replication, payloads), start=1):
            for name, rows in result.items():
                accumulators[name].extend(rows)
            if completed % 4 == 0 or completed == len(payloads):
                print(f"completed {completed}/{len(payloads)}", flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in accumulators.items()}
    performance = _summarize_estimates(frames["estimates"], truth)
    comparison, candidate_summary = _candidate_tables(
        performance, frames["q_diagnostics"], config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    gate = _build_gate(candidate_summary, config, args.mode, integrity)
    candidate_summary = candidate_summary.copy()
    candidate_summary["candidate_pilot_pass"] = (
        candidate_summary["candidate_pilot_pass_without_integrity"]
        & bool(integrity["integrity_pass"])
        & (args.mode == "pilot")
    )

    output_files = {
        "v3_stage2j_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2j_performance_by_cell.csv": performance,
        "v3_stage2j_comparison_by_cell.csv": comparison,
        "v3_stage2j_candidate_summary.csv": candidate_summary,
        "v3_stage2j_q_oracle_diagnostics.csv": frames["q_diagnostics"],
        "v3_stage2j_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage2j_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2j_role_metrics.csv": frames["roles"],
        "v3_stage2j_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2j_nonlinear_role_diagnostics.csv": frames[
            "nonlinear_diagnostics"
        ],
        "v3_stage2j_fold_support.csv": frames["fold_support"],
        "v3_stage2j_safe_maps.csv": frames["safe_maps"],
        "v3_stage2j_safe_g_diagnostics.csv": frames["safe_g_diagnostics"],
        "v3_stage2j_safe_g_feature_maps.csv": frames["safe_g_features"],
        "v3_stage2j_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2j_truth.csv": truth.copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2j_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2j_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    extra_outputs = ["v3_stage2j_integrity.json", "v3_stage2j_gate.json"]
    source_paths = [
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_policy_recursive_q.py",
        PROJECT_ROOT / "src/estimation/v3_factorized_gformula.py",
        PROJECT_ROOT / "src/estimation/v3_oracle_nested_q.py",
        PROJECT_ROOT / "src/estimation/v3_safe_targeting.py",
        PROJECT_ROOT / "src/simulation/v2_factorial_role_dgp.py",
        PROJECT_ROOT / config["stage2f_config"],
        PROJECT_ROOT / config["stage2d_baseline_config"],
        PROJECT_ROOT / config["stage2_config"],
        PROJECT_ROOT / config["truth_path"],
    ]
    manifest = {
        "stage": f"V3_Stage_2j_{args.mode}",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "workers": int(args.workers),
        "replications_per_cell": replications,
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths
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

