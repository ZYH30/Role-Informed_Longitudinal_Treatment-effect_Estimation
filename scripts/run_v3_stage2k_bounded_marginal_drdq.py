#!/usr/bin/env python3
"""Run the frozen V3 Stage-2k bounded marginal-preserving DRDQ pilot."""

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
from scripts.run_v3_stage2j_policy_recursive_q_pilot import (  # noqa: E402
    _estimate_row,
    _level_target,
)
from src.estimation.v3_bounded_residualized_q import (  # noqa: E402
    crossfit_bounded_marginal_drdq,
)
from src.estimation.v3_factorized_gformula import (  # noqa: E402
    crossfit_factorized_q_components,
)
from src.estimation.v3_oracle_nested_q import oracle_nested_q_components  # noqa: E402
from src.estimation.v3_policy_recursive_q import (  # noqa: E402
    crossfit_dynamic_residualized_q,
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


METHOD_FAMILIES = {
    "shallow_slearner": "anchor",
    "drdq_score": "linear_clipped_drdq_anchor",
    "factorized_shared_action": "factorized_anchor",
    "bounded_marginal_drdq_score": "bounded_marginal_drdq",
}
PRIMARY = "bounded_marginal_drdq_score"


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _replication_inner(payload)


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
        "cell_id", "family", "n", "confounding_strength", "nonlinearity",
        "positivity_strength", "replication", "discovery_seed", "estimation_seed",
    )
    common = {key: base_integrity[key] for key in common_keys}
    estimates = [
        row for row in base["estimates"]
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
    base_seed = int(config["random_seed"]) + cell_index * 1_000_000 + replication * 1000
    assignments = fold_assignments(
        len(estimation), int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    deltas = [float(value) for value in stage2["deltas"]]
    interventions = intervention_matrices(estimation, stage2["fixed_policy"], deltas)
    feature_map = role_informed_q_features()
    components: dict[str, dict[float, dict[str, np.ndarray]]] = {}
    fit_rows: list[dict[str, Any]] = []

    shallow, diagnostics = crossfit_q_backend(
        estimation, feature_map, assignments, stage2["fixed_policy"], deltas,
        "shallow_lgbm", config["shallow_q_backend"],
        int(common["estimation_seed"]) + 101_000,
    )
    components["shallow_slearner"] = shallow
    fit_rows.extend(
        {**common, "method": "shallow_slearner", "method_family": "anchor",
         "outer_fold": row["fold"],
         **{key: value for key, value in row.items() if key != "fold"}}
        for row in diagnostics
    )

    drdq, diagnostics = crossfit_dynamic_residualized_q(
        estimation, feature_map, assignments, stage2["fixed_policy"], deltas,
        "score", config["drdq"], int(config["inner_folds"]),
        base_seed + int(config["inner_fold_seed_offset"]) + 201_000,
    )
    components["drdq_score"] = drdq
    fit_rows.extend(
        {**common, "method": "drdq_score",
         "method_family": "linear_clipped_drdq_anchor", **row}
        for row in diagnostics
    )

    factorized, diagnostics = crossfit_factorized_q_components(
        estimation, assignments, stage2["fixed_policy"], deltas,
        config["factorized"], base_seed + 301_000,
    )
    components["factorized_shared_action"] = factorized
    fit_rows.extend(
        {**common, "method": "factorized_shared_action",
         "method_family": "factorized_anchor", "outer_fold": row["fold"],
         **{key: value for key, value in row.items() if key != "fold"}}
        for row in diagnostics
    )

    bounded, diagnostics = crossfit_bounded_marginal_drdq(
        estimation, feature_map, assignments, stage2["fixed_policy"], deltas,
        config["bounded_drdq"], int(config["inner_folds"]),
        base_seed + int(config["inner_fold_seed_offset"]) + 401_000,
    )
    components[PRIMARY] = bounded
    fit_rows.extend(
        {**common, "method": PRIMARY, "method_family": "bounded_marginal_drdq", **row}
        for row in diagnostics
    )

    quadrature = config["oracle_quadrature"]
    oracle = oracle_nested_q_components(
        estimation, base_dgp, float(cell["confounding_strength"]),
        str(cell["nonlinearity"]), stage2["fixed_policy"], deltas,
        int(quadrature["order"]),
        transition_refinement_order=int(quadrature["transition_refinement_order"]),
        transition_refinement_trigger=float(quadrature["transition_refinement_trigger"]),
        transition_refinement_breaks=tuple(
            map(float, quadrature["transition_refinement_breaks"])
        ),
    )

    safe_map = _feature_map_from_base(
        base["representation_maps"], "sq_safe_quadratic_c1_projected"
    )
    propensity_by_method, safe_g_rows, safe_feature_rows = crossfit_g_with_intercept_fallback(
        estimation, {"v3_safe_standard_g": safe_map}, assignments, stage2,
        int(common["estimation_seed"]) + 501_000,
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

    for method, by_delta in components.items():
        plugin: dict[float, np.ndarray] = {}
        for delta in sorted(by_delta):
            values = by_delta[delta]
            q_identity_maximum = max(
                q_identity_maximum,
                q_identity_error(estimation, values, interventions[delta]),
            )
            for component_name in ("q0", "q1", "qobs", "integrated"):
                matrix = values[component_name]
                probability_bound_violations += int(
                    float(matrix.min()) < -1e-12 or float(matrix.max()) > 1.0 + 1e-12
                )
            plugin[delta] = values["integrated"][:, 0]
            for stage in range(3):
                learned = values["q1"][:, stage] - values["q0"][:, stage]
                target_contrast = oracle[delta]["q1"][:, stage] - oracle[delta]["q0"][:, stage]
                target_mean = float(np.mean(target_contrast))
                q_rows.append(
                    {
                        **common, "method": method,
                        "method_family": METHOD_FAMILIES[method], "delta": delta,
                        "decision_time": stage,
                        "q0_rmse_vs_oracle": float(np.sqrt(np.mean(np.square(
                            values["q0"][:, stage] - oracle[delta]["q0"][:, stage]
                        )))),
                        "q1_rmse_vs_oracle": float(np.sqrt(np.mean(np.square(
                            values["q1"][:, stage] - oracle[delta]["q1"][:, stage]
                        )))),
                        "integrated_rmse_vs_oracle": float(np.sqrt(np.mean(np.square(
                            values["integrated"][:, stage]
                            - oracle[delta]["integrated"][:, stage]
                        )))),
                        "action_contrast_rmse_vs_oracle": float(
                            np.sqrt(np.mean(np.square(learned - target_contrast)))
                        ),
                        "learned_mean_action_contrast": float(np.mean(learned)),
                        "oracle_mean_action_contrast": target_mean,
                        "mean_action_contrast_ratio": (
                            float(np.mean(learned)) / target_mean
                            if abs(target_mean) > 1e-12 else np.nan
                        ),
                        "action_contrast_sign_error_frequency": float(
                            np.mean(np.sign(learned) != np.sign(target_contrast))
                        ),
                        "mean_observed_bellman_squared_error": float(
                            np.mean(values["q_squared_error"][:, stage])
                        ),
                    }
                )
        for delta in sorted(plugin):
            estimates.append(
                _estimate_row(
                    common, method, method, "gcomp", "policy_recursive_q",
                    _level_target(delta), plugin[delta], clusters,
                )
            )
        estimates.append(
            _estimate_row(
                common, method, method, "gcomp", "policy_recursive_q", TARGET,
                plugin[high] - plugin[low], clusters,
            )
        )

    safe_sdr: dict[float, np.ndarray] = {}
    safe_normalized: dict[float, np.ndarray] = {}
    for delta in deltas:
        safe_sdr[delta], _ = sequential_sdr_contribution(
            estimation, components[PRIMARY][delta], interventions[delta],
            safe_propensity, normalized=False,
        )
        safe_normalized[delta], _ = sequential_sdr_contribution(
            estimation, components[PRIMARY][delta], interventions[delta],
            safe_propensity, normalized=True,
        )
    for estimator, values_by_delta in (
        ("safe_g_sdr", safe_sdr),
        ("safe_g_normalized_sdr", safe_normalized),
    ):
        method_name = f"{PRIMARY}__{estimator}"
        for delta in sorted(values_by_delta):
            estimates.append(
                _estimate_row(
                    common, method_name, PRIMARY, estimator, "policy_recursive_q",
                    _level_target(delta), values_by_delta[delta], clusters,
                )
            )
        estimates.append(
            _estimate_row(
                common, method_name, PRIMARY, estimator, "policy_recursive_q", TARGET,
                values_by_delta[high] - values_by_delta[low], clusters,
            )
        )

    fit_frame = pd.DataFrame(fit_rows)
    bounded_rows = fit_frame.loc[fit_frame["method"].eq(PRIMARY)]
    factorized_rows = fit_frame.loc[fit_frame["method"].eq("factorized_shared_action")]
    drdq_rows = fit_frame.loc[fit_frame["method"].eq("drdq_score")]
    return {
        "estimates": estimates,
        "q_diagnostics": q_rows,
        "fit_diagnostics": fit_rows,
        "weights": base["weights"],
        "roles": base["roles"],
        "selectors": base["selectors"],
        "nonlinear_diagnostics": base["nonlinear_diagnostics"],
        "fold_support": base["fold_support"],
        "safe_maps": [row for row in base["representation_maps"]
                      if str(row["method"]) == "sq_safe_quadratic_c1_projected"],
        "safe_g_diagnostics": [{**common, **row} for row in safe_g_rows],
        "safe_g_features": [{**common, **row} for row in safe_feature_rows],
        "integrity": [
            {
                **common,
                "q_identity_error": q_identity_maximum,
                "probability_bound_violations": int(probability_bound_violations),
                "maximum_marginal_reconstruction_error": float(
                    bounded_rows["maximum_marginal_reconstruction_error"].max()
                ),
                "maximum_optimizer_gradient": float(
                    bounded_rows["maximum_optimizer_gradient"].max()
                ),
                "bounded_optimizer_nonconvergence": int(
                    (~bounded_rows["optimizer_converged"].astype(bool)).sum()
                ),
                "bounded_nuisance_nonconvergence": int(
                    (~bounded_rows["nuisance_converged"].astype(bool)).sum()
                ),
                "maximum_posthoc_q_clipping_fraction": float(
                    bounded_rows["posthoc_q_clipping_fraction"].max()
                ),
                "factorized_outcome_nonconvergence": int(
                    (~factorized_rows["outcome_converged"].astype(bool)).sum()
                ),
                "drdq_nuisance_nonconvergence": int(
                    (~drdq_rows["nuisance_converged"].astype(bool)).sum()
                ),
                "fold_unassigned": int(base_integrity["fold_unassigned"]),
                "fold_support_violations": int(base_integrity["fold_support_violations"]),
                "history_only_violations": int(base_integrity["history_only_violations"]),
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


def _candidate_summary(
    performance: pd.DataFrame,
    q_diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrast = performance.loc[performance["target"].eq(TARGET)]
    manual = contrast.loc[
        contrast["method_family"].eq("manual_propensity")
        & contrast["estimator"].eq("sdr")
    ]
    feasible = manual.loc[
        manual["base_method"].isin(config["feasible_reference_envelope"])
    ]
    envelope = (
        feasible.sort_values(["cell_id", "rmse", "base_method"])
        .groupby("cell_id", as_index=False).first()
        [["cell_id", "base_method", "rmse"]]
        .rename(columns={"base_method": "strongest_feasible_method",
                         "rmse": "strongest_feasible_rmse"})
    )
    comparison = contrast.loc[
        contrast["estimator"].eq("gcomp") & contrast["base_method"].eq(PRIMARY)
    ].merge(envelope, on="cell_id", validate="one_to_one")
    comparison["relative_rmse_improvement"] = 1.0 - (
        comparison["rmse"] / comparison["strongest_feasible_rmse"]
    )
    loal_bias = float(
        manual.loc[manual["base_method"].eq("loal_algorithmic_adaptation"), "bias"]
        .abs().mean()
    )
    q_work = q_diagnostics.assign(
        squared=np.square(q_diagnostics["action_contrast_rmse_vs_oracle"])
    )
    q_rmse = q_work.groupby("method")["squared"].mean().pow(0.5)
    mean_bias = float(comparison["bias"].abs().mean())
    row = {
        "method": PRIMARY,
        "mean_relative_rmse_improvement": float(
            comparison["relative_rmse_improvement"].mean()
        ),
        "cells_improved": int((comparison["relative_rmse_improvement"] > 0).sum()),
        "worst_cell_relative_rmse_improvement": float(
            comparison["relative_rmse_improvement"].min()
        ),
        "mean_absolute_contrast_bias": mean_bias,
        "maximum_absolute_contrast_bias": float(comparison["bias"].abs().max()),
        "loal_mean_absolute_contrast_bias": loal_bias,
        "mean_absolute_bias_ratio_vs_loal": mean_bias / loal_bias,
        "mean_action_contrast_rmse": float(q_rmse[PRIMARY]),
        "shallow_action_contrast_rmse": float(q_rmse["shallow_slearner"]),
        "drdq_score_action_contrast_rmse": float(q_rmse["drdq_score"]),
        "action_contrast_improvement_vs_shallow": 1.0
        - float(q_rmse[PRIMARY] / q_rmse["shallow_slearner"]),
        "action_contrast_improvement_vs_drdq_score": 1.0
        - float(q_rmse[PRIMARY] / q_rmse["drdq_score"]),
    }
    gate = config["pilot_gate"]
    row["performance_pass"] = bool(
        row["mean_relative_rmse_improvement"]
        >= float(gate["minimum_mean_rmse_improvement"])
        and row["cells_improved"] >= int(gate["minimum_cells_improved"])
        and row["worst_cell_relative_rmse_improvement"]
        >= -float(gate["maximum_worst_cell_degradation"])
    )
    row["bias_pass"] = bool(
        row["mean_absolute_bias_ratio_vs_loal"]
        <= float(gate["maximum_mean_absolute_bias_ratio_vs_loal"])
    )
    row["action_contrast_pass"] = bool(
        row["action_contrast_improvement_vs_shallow"]
        > float(gate["minimum_action_contrast_rmse_improvement_vs_shallow"])
        and row["action_contrast_improvement_vs_drdq_score"]
        > float(gate["minimum_action_contrast_rmse_improvement_vs_drdq_score"])
    )
    row["candidate_pass_without_integrity"] = bool(
        row["performance_pass"] and row["bias_pass"] and row["action_contrast_pass"]
    )
    return comparison, pd.DataFrame([row])


def _integrity_audit(
    frames: dict[str, pd.DataFrame], config: dict[str, Any],
    cell_count: int, replications: int,
) -> dict[str, Any]:
    frame = frames["integrity"]
    duplicate_estimates = int(frames["estimates"].duplicated(
        ["cell_id", "replication", "method", "target"]
    ).sum())
    duplicate_q = int(frames["q_diagnostics"].duplicated(
        ["cell_id", "replication", "method", "delta", "decision_time"]
    ).sum())
    estimate_nonfinite = int((~np.isfinite(frames["estimates"][
        ["estimate", "se", "ci_lower", "ci_upper", "if_variance"]
    ].to_numpy(dtype=float))).sum())
    q_columns = [
        "q0_rmse_vs_oracle", "q1_rmse_vs_oracle", "integrated_rmse_vs_oracle",
        "action_contrast_rmse_vs_oracle", "learned_mean_action_contrast",
        "oracle_mean_action_contrast", "mean_action_contrast_ratio",
        "action_contrast_sign_error_frequency", "mean_observed_bellman_squared_error",
    ]
    q_nonfinite = int((~np.isfinite(
        frames["q_diagnostics"][q_columns].to_numpy(dtype=float)
    )).sum())
    threshold = config["integrity_thresholds"]
    result = {
        "expected_replications": int(cell_count * replications),
        "observed_replications": int(len(frame)),
        "duplicate_estimate_keys": duplicate_estimates,
        "duplicate_q_diagnostic_keys": duplicate_q,
        "nonfinite_estimate_values": estimate_nonfinite,
        "nonfinite_q_values": q_nonfinite,
        "maximum_q_identity_error": float(frame["q_identity_error"].max()),
        "probability_bound_violations": int(frame["probability_bound_violations"].sum()),
        "maximum_marginal_reconstruction_error": float(
            frame["maximum_marginal_reconstruction_error"].max()
        ),
        "maximum_optimizer_gradient": float(frame["maximum_optimizer_gradient"].max()),
        "bounded_optimizer_nonconvergence": int(
            frame["bounded_optimizer_nonconvergence"].sum()
        ),
        "bounded_nuisance_nonconvergence": int(
            frame["bounded_nuisance_nonconvergence"].sum()
        ),
        "maximum_posthoc_q_clipping_fraction": float(
            frame["maximum_posthoc_q_clipping_fraction"].max()
        ),
        "factorized_outcome_nonconvergence": int(
            frame["factorized_outcome_nonconvergence"].sum()
        ),
        "drdq_nuisance_nonconvergence": int(frame["drdq_nuisance_nonconvergence"].sum()),
        "fold_unassigned": int(frame["fold_unassigned"].sum()),
        "fold_support_violations": int(frame["fold_support_violations"].sum()),
        "history_only_violations": int(frame["history_only_violations"].sum()),
        "evaluation_outcome_access_violations": int(
            frame["evaluation_outcome_access_violations"].sum()
        ),
        "nonlinear_evidence_integrity_all": bool(
            frame["nonlinear_evidence_integrity"].all()
        ),
        "dynamic_balance_nonconvergence": int(
            frame["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    result["integrity_pass"] = bool(
        result["observed_replications"] == result["expected_replications"]
        and duplicate_estimates == duplicate_q == estimate_nonfinite == q_nonfinite == 0
        and result["maximum_q_identity_error"]
        <= float(threshold["maximum_q_identity_error"])
        and result["probability_bound_violations"]
        <= int(threshold["maximum_probability_bound_violations"])
        and result["maximum_marginal_reconstruction_error"]
        <= float(threshold["maximum_marginal_reconstruction_error"])
        and result["maximum_optimizer_gradient"]
        <= float(threshold["maximum_optimizer_gradient"])
        and result["bounded_optimizer_nonconvergence"] == 0
        and result["bounded_nuisance_nonconvergence"] == 0
        and result["maximum_posthoc_q_clipping_fraction"]
        <= float(threshold["maximum_posthoc_q_clipping_fraction"])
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


def _build_gate(
    summary: pd.DataFrame, integrity: dict[str, Any], mode: str
) -> dict[str, Any]:
    row = summary.iloc[0].to_dict()
    passed = bool(
        mode == "pilot" and integrity["integrity_pass"]
        and row["candidate_pass_without_integrity"]
    )
    return {
        "stage": "V3_Stage_2k_bounded_marginal_drdq",
        "mode": mode,
        "interpretation_allowed": mode == "pilot",
        "integrity_pass": bool(integrity["integrity_pass"]),
        "candidate_result": row,
        "bounded_marginal_drdq_pilot_pass": passed,
        "bounded_marginal_drdq_evaluation_open": passed,
        "stage2_development_pass": False,
        "direct_riesz_main_route_closed": True,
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
        "--config", default="configs/v3_stage2k_bounded_marginal_drdq_v1.json"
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
    anchor_config = load_json(config["stage2f_config"])
    anchor = next(dict(item) for item in anchor_config["candidates"]
                  if str(item["method"]) == "sq_safe_quadratic_c1_projected")
    anchor_config["candidates"] = [anchor]
    anchor_config["active_candidates"] = [anchor]
    baseline_config = load_json(config["stage2d_baseline_config"])
    for target_config in (anchor_config, baseline_config):
        for key in (
            "random_seed", "discovery_seed_offset", "estimation_seed_offset",
            "fold_seed_offset", "crossfit_folds",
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
        (config, anchor_config, baseline_config, stage2, base_dgp, stage1,
         role_benchmark, role_config, oracle_roles, cell, cell_index, replication)
        for cell_index, cell in enumerate(cells)
        for replication in range(replications)
    ]
    names = (
        "estimates", "q_diagnostics", "fit_diagnostics", "weights", "roles",
        "selectors", "nonlinear_diagnostics", "fold_support", "safe_maps",
        "safe_g_diagnostics", "safe_g_features", "integrity",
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
    comparison, summary = _candidate_summary(
        performance, frames["q_diagnostics"], config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    gate = _build_gate(summary, integrity, args.mode)
    summary = summary.copy()
    summary["candidate_pass"] = bool(gate["bounded_marginal_drdq_pilot_pass"])

    output_files = {
        "v3_stage2k_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2k_performance_by_cell.csv": performance,
        "v3_stage2k_comparison_by_cell.csv": comparison,
        "v3_stage2k_candidate_summary.csv": summary,
        "v3_stage2k_q_oracle_diagnostics.csv": frames["q_diagnostics"],
        "v3_stage2k_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage2k_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2k_role_metrics.csv": frames["roles"],
        "v3_stage2k_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2k_nonlinear_role_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage2k_fold_support.csv": frames["fold_support"],
        "v3_stage2k_safe_maps.csv": frames["safe_maps"],
        "v3_stage2k_safe_g_diagnostics.csv": frames["safe_g_diagnostics"],
        "v3_stage2k_safe_g_feature_maps.csv": frames["safe_g_features"],
        "v3_stage2k_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2k_truth.csv": truth.copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2k_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2k_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    extra_outputs = ["v3_stage2k_integrity.json", "v3_stage2k_gate.json"]
    source_paths = [
        PROJECT_ROOT / config["contract"], PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_bounded_residualized_q.py",
        PROJECT_ROOT / "src/estimation/v3_policy_recursive_q.py",
        PROJECT_ROOT / "src/estimation/v3_factorized_gformula.py",
        PROJECT_ROOT / "src/estimation/v3_oracle_nested_q.py",
        PROJECT_ROOT / "src/estimation/v3_safe_targeting.py",
        PROJECT_ROOT / "src/simulation/v2_factorial_role_dgp.py",
        PROJECT_ROOT / config["stage2j_config"], PROJECT_ROOT / config["stage2f_config"],
        PROJECT_ROOT / config["stage2d_baseline_config"],
        PROJECT_ROOT / config["stage2_config"], PROJECT_ROOT / config["truth_path"],
    ]
    manifest = {
        "stage": f"V3_Stage_2k_{args.mode}", "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started, "workers": int(args.workers),
        "replications_per_cell": replications, "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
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

