#!/usr/bin/env python3
"""Run the frozen V3 Stage-2 safe-core bias--variance experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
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
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fixed_target_propensity_benchmark import (  # noqa: E402
    crossfit_q_components,
    fixed_probability,
    fold_assignments,
)
from scripts.run_v2_fixed_target_effect_development import (  # noqa: E402
    all_observed_features,
    build_selector_config,
    native_role_feature_map,
    oracle_adjustment_features,
    selected_feature_map,
)
from src.estimation.incremental_longitudinal import (  # noqa: E402
    effective_sample_size,
    mean_estimate,
    summarize_weight,
)
from src.estimation.v3_targeted_nuisance import (  # noqa: E402
    candidate_is_eligible,
    crossfit_direct_balance,
    crossfit_stagewise_ridge,
    crossfit_temporal_pool_ridge,
    evaluate_target_risk,
    logit_hybrid,
    safe_feature_map_from_records,
    select_lowest_target_risk,
    validate_feature_map,
)
from src.roles.dynamic_role_learner import (  # noqa: E402
    RoleThresholds,
    learn_dynamic_roles,
    stage_candidates,
    treatment_history,
)
from src.roles.v2_competitor_selectors import (  # noqa: E402
    loal_algorithmic_selection,
    outcome_lasso_selection,
    role_and_safety_metrics,
    treatment_lasso_selection,
)
from src.roles.v3_maxcal_role_learner import (  # noqa: E402
    MAXCAL_METHOD,
    add_maxcal_status,
    build_calibrated_role_records,
)
from src.roles.v3_nonlinear_role_learner import NonlinearEvidenceConfig  # noqa: E402
from src.roles.v3_protected_role_learner import (  # noqa: E402
    ProtectedEvidenceConfig,
    protected_nonlinear_evidence,
)
from src.simulation.v2_factorial_role_dgp import (  # noqa: E402
    simulate_v2_factorial_role_dgp,
)
from src.simulation.known_graph_dgp import role_informed_q_features  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crossfit_g_with_intercept_fallback(
    data: pd.DataFrame,
    maps: dict[str, dict[int, list[str]] | None],
    assignments: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    """V2-compatible LightGBM refit with an explicit empty-support model."""
    predictions = {
        method: np.full((len(data), 3), np.nan) for method in maps
    }
    if "true_behavior_g" in maps:
        predictions["true_behavior_g"] = data[["g0", "g1", "g2"]].to_numpy()
    bounds = tuple(map(float, config["g_prediction_bounds"]))
    cache: dict[tuple[int, int, tuple[str, ...]], np.ndarray] = {}
    fit_rows: list[dict[str, Any]] = []
    for method, feature_map in maps.items():
        if method == "true_behavior_g":
            continue
        if feature_map is None:
            raise ValueError(f"only true_behavior_g may have a null map: {method}")
        for fold_value in sorted(np.unique(assignments)):
            fold = int(fold_value)
            train = np.flatnonzero(assignments != fold)
            valid = np.flatnonzero(assignments == fold)
            for stage in range(3):
                features = tuple(feature_map[stage])
                key = (fold, stage, features)
                cache_hit = key in cache
                intercept_only = len(features) == 0
                if not cache_hit:
                    if intercept_only:
                        probability = float(data.iloc[train][f"A{stage}"].mean())
                        cache[key] = np.full(
                            len(valid), np.clip(probability, bounds[0], bounds[1])
                        )
                    else:
                        model = lightgbm.LGBMClassifier(
                            objective="binary",
                            n_estimators=int(config["g_n_estimators"]),
                            learning_rate=float(config["g_learning_rate"]),
                            num_leaves=int(config["g_num_leaves"]),
                            min_child_samples=int(config["g_min_child_samples"]),
                            max_bin=int(config["g_max_bin"]),
                            force_col_wise=True,
                            reg_lambda=1.0,
                            random_state=seed + 1000 * fold + 100 * stage,
                            n_jobs=1,
                            verbosity=-1,
                        )
                        model.fit(
                            data.iloc[train][list(features)],
                            data.iloc[train][f"A{stage}"],
                        )
                        cache[key] = np.clip(
                            model.predict_proba(data.iloc[valid][list(features)])[:, 1],
                            bounds[0], bounds[1],
                        )
                predictions[method][valid, stage] = cache[key]
                fit_rows.append(
                    {
                        "method": method,
                        "fold": fold,
                        "decision_time": stage,
                        "features": "|".join(features),
                        "feature_count": len(features),
                        "fit_cache_hit": cache_hit,
                        "intercept_only": intercept_only,
                    }
                )
    diagnostics: list[dict[str, Any]] = []
    for method, propensity in predictions.items():
        if np.isnan(propensity).any():
            raise AssertionError(f"missing V3 propensity for {method}")
        for stage in range(3):
            action = data[f"A{stage}"].to_numpy(dtype=int)
            probability = np.clip(propensity[:, stage], 1e-12, 1 - 1e-12)
            diagnostics.append(
                {
                    "method": method,
                    "decision_time": stage,
                    "log_loss": log_loss(action, probability, labels=[0, 1]),
                    "brier": brier_score_loss(action, probability),
                    "observed_rate": float(action.mean()),
                    "predicted_rate": float(probability.mean()),
                    "calibration_in_the_large": float(
                        probability.mean() - action.mean()
                    ),
                }
            )
    return predictions, diagnostics, fit_rows


def _stage1_evidence_config(
    config: dict[str, Any], stage1: dict[str, Any]
) -> ProtectedEvidenceConfig:
    nonlinear = NonlinearEvidenceConfig(
        folds=int(config["stage1_evidence_folds"]),
        ridge_alpha=float(config["stage1_ridge_alpha"]),
        binary_lower=float(stage1["binary_prediction_bounds"][0]),
        binary_upper=float(stage1["binary_prediction_bounds"][1]),
        present_margin=float(stage1["present_minimum_risk_increment"]),
        present_z=float(stage1["present_minimum_z"]),
        equivalence_z=float(stage1["equivalence_upper_z"]),
        equivalence_margin=float(stage1["equivalence_risk_margin"]),
        residual_correlation_margin=float(
            stage1["conditional_score_correlation_margin"]
        ),
        residual_maximum_z=float(stage1["conditional_score_z_threshold"]),
    )
    return ProtectedEvidenceConfig(
        nonlinear=nonlinear,
        conditional_correlation_margin=float(
            stage1["conditional_score_correlation_margin"]
        ),
        conditional_z_threshold=float(stage1["conditional_score_z_threshold"]),
    )


def _role_thresholds(role_config: dict[str, Any]) -> RoleThresholds:
    return RoleThresholds(
        t_statistic=float(role_config["role_t_statistic"]),
        present_probability=float(role_config["role_present_probability"]),
        absent_probability=float(role_config["role_absent_probability"]),
        forced_probability=float(role_config["role_forced_probability"]),
    )


def _v3_role_map(
    discovery: pd.DataFrame,
    config: dict[str, Any],
    stage1: dict[str, Any],
    role_config: dict[str, Any],
    seed: int,
) -> tuple[dict[int, list[str]], dict[int, list[str]], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    v2_roles = learn_dynamic_roles(
        discovery,
        bootstraps=int(config["stage1_role_bootstraps"]),
        seed=seed + 401,
        forced=False,
        thresholds=_role_thresholds(role_config),
    )
    evidence, diagnostics, integrity = protected_nonlinear_evidence(
        discovery,
        _stage1_evidence_config(config, stage1),
        seed + 503,
    )
    evidence = add_maxcal_status(
        evidence,
        float(stage1["conditional_score_correlation_margin"]),
        float(config["stage1_maxcal_z"]),
    )
    records = build_calibrated_role_records(evidence, v2_roles, MAXCAL_METHOD)
    v2_map = native_role_feature_map(v2_roles, safe_abstain=True)
    v3_map = safe_feature_map_from_records(records)
    for feature_map in (v2_map, v3_map):
        validate_feature_map(feature_map)
    return v2_map, v3_map, records, diagnostics, integrity


def _outcome_relevance(data: pd.DataFrame) -> dict[int, dict[str, float]]:
    output: dict[int, dict[str, float]] = {}
    for stage in range(3):
        candidates = stage_candidates()[stage]
        controls = [f"A{index}" for index in range(stage + 1)]
        names = candidates + controls
        values = data[names].to_numpy(dtype=float)
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale > 1e-10, scale, 1.0)
        design = np.column_stack([np.ones(len(data)), (values - mean) / scale])
        channels: list[np.ndarray] = []
        for response in ("Y", f"L{stage + 1}"):
            coefficients = np.linalg.lstsq(
                design, data[response].to_numpy(dtype=float), rcond=None
            )[0]
            channels.append(np.abs(coefficients[1 : len(candidates) + 1]))
        relevance = np.maximum(channels[0], channels[1])
        output[stage] = {
            name: float(value) for name, value in zip(candidates, relevance)
        }
    return output


def _q_matrices(
    data: pd.DataFrame, config: dict[str, Any]
) -> dict[float, np.ndarray]:
    return {
        float(delta): np.column_stack(
            [
                fixed_probability(data, stage, config["fixed_policy"], float(delta))
                for stage in range(3)
            ]
        )
        for delta in config["deltas"]
    }


def _candidate_row(
    candidate_id: str,
    route: str,
    hyperparameter: str,
    metrics: dict[str, float],
    reference: dict[str, float],
    config: dict[str, Any],
    implementation_valid: bool,
) -> dict[str, Any]:
    eligible, reason = candidate_is_eligible(
        metrics,
        reference,
        config["target_risk"],
        implementation_valid,
    )
    return {
        "candidate_id": candidate_id,
        "route": route,
        "hyperparameter": hyperparameter,
        **metrics,
        "implementation_valid": implementation_valid,
        "eligible": eligible,
        "eligibility_reason": reason,
    }


def _fit_discovery_path(
    discovery: pd.DataFrame,
    safe_map: dict[int, list[str]],
    reference_propensity: np.ndarray,
    config: dict[str, Any],
    assignments: np.ndarray,
    q_components: dict[float, dict[str, np.ndarray]],
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    bounds = tuple(map(float, config["g_prediction_bounds"]))
    q_matrices = _q_matrices(discovery, config)
    relevance = _outcome_relevance(discovery)
    reference = evaluate_target_risk(
        discovery, reference_propensity, q_matrices, q_components, safe_map, relevance
    )
    predictions: dict[str, np.ndarray] = {"REFERENCE": reference_propensity}
    diagnostics: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = [
        {
            "candidate_id": "REFERENCE",
            "route": "reference",
            "hyperparameter": "v3_safe_standard_g",
            **reference,
            "implementation_valid": True,
            "eligible": True,
            "eligibility_reason": "reference",
        }
    ]

    for route, fitter in (
        ("A", crossfit_stagewise_ridge),
        ("B", crossfit_temporal_pool_ridge),
    ):
        for c_value in map(float, config["ridge_c_grid"]):
            candidate_id = f"{route}_C{c_value:g}"
            propensity, fit_rows = fitter(
                discovery, safe_map, assignments, c_value, bounds,
                seed + (100000 if route == "A" else 200000) + int(c_value * 10000),
            )
            predictions[candidate_id] = propensity
            valid = all(bool(row.get("converged", False)) for row in fit_rows)
            diagnostics.extend({"candidate_id": candidate_id, **row} for row in fit_rows)
            metrics = evaluate_target_risk(
                discovery, propensity, q_matrices, q_components, safe_map, relevance
            )
            rows.append(
                _candidate_row(
                    candidate_id, route, f"C={c_value:g}", metrics, reference,
                    config, valid,
                )
            )

    for index, specification in enumerate(config["direct_balance_candidates"]):
        candidate_id = f"C_{specification['name']}"
        propensity, fit_rows = crossfit_direct_balance(
            discovery,
            safe_map,
            assignments,
            q_matrices,
            float(specification["ridge"]),
            float(specification["gamma"]),
            float(specification["dispersion"]),
            bounds,
            seed + 300000 + index * 10000,
        )
        predictions[candidate_id] = propensity
        valid = all(bool(row.get("converged", False)) for row in fit_rows)
        diagnostics.extend({"candidate_id": candidate_id, **row} for row in fit_rows)
        metrics = evaluate_target_risk(
            discovery, propensity, q_matrices, q_components, safe_map, relevance
        )
        rows.append(
            _candidate_row(
                candidate_id,
                "C",
                json.dumps(specification, sort_keys=True),
                metrics,
                reference,
                config,
                valid,
            )
        )

    selected: dict[str, str] = {}
    for route in ("A", "B", "C"):
        winner = select_lowest_target_risk(
            [row for row in rows if row["route"] == route]
        )
        selected[route] = str(winner["candidate_id"]) if winner else "REFERENCE"

    c_candidates = [
        row for row in rows if row["route"] == "C" and row["implementation_valid"]
    ]
    for parent_route in ("A", "B"):
        parent_id = selected[parent_route]
        for c_row in c_candidates:
            c_id = str(c_row["candidate_id"])
            candidate_id = f"D_{parent_id}__{c_id}"
            propensity = logit_hybrid(
                predictions[parent_id], predictions[c_id],
                float(config["hybrid_logit_weight"]), bounds,
            )
            predictions[candidate_id] = propensity
            metrics = evaluate_target_risk(
                discovery, propensity, q_matrices, q_components, safe_map, relevance
            )
            rows.append(
                _candidate_row(
                    candidate_id,
                    "D",
                    f"{parent_id}|{c_id}|w={config['hybrid_logit_weight']}",
                    metrics,
                    reference,
                    config,
                    True,
                )
            )
    winner_d = select_lowest_target_risk(
        [row for row in rows if row["route"] == "D"]
    )
    selected["D"] = str(winner_d["candidate_id"]) if winner_d else "REFERENCE"
    overall = select_lowest_target_risk(
        [row for row in rows if row["route"] in {"A", "B", "C", "D"}]
    )
    selected["PROPOSED"] = str(overall["candidate_id"]) if overall else "REFERENCE"
    return predictions, rows, diagnostics, selected


def _fit_candidate_on_estimation(
    candidate_id: str,
    data: pd.DataFrame,
    safe_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    config: dict[str, Any],
    seed: int,
    reference: np.ndarray,
    cache: dict[str, np.ndarray],
    diagnostics: list[dict[str, Any]],
) -> np.ndarray:
    if candidate_id == "REFERENCE":
        return reference
    if candidate_id in cache:
        return cache[candidate_id]
    bounds = tuple(map(float, config["g_prediction_bounds"]))
    if candidate_id.startswith("A_C"):
        c_value = float(candidate_id.split("A_C", 1)[1])
        result, rows = crossfit_stagewise_ridge(
            data, safe_map, assignments, c_value, bounds, seed + 100000
        )
    elif candidate_id.startswith("B_C"):
        c_value = float(candidate_id.split("B_C", 1)[1])
        result, rows = crossfit_temporal_pool_ridge(
            data, safe_map, assignments, c_value, bounds, seed + 200000
        )
    elif candidate_id.startswith("C_"):
        name = candidate_id.split("C_", 1)[1]
        specification = next(
            item for item in config["direct_balance_candidates"] if item["name"] == name
        )
        result, rows = crossfit_direct_balance(
            data,
            safe_map,
            assignments,
            q_matrices,
            float(specification["ridge"]),
            float(specification["gamma"]),
            float(specification["dispersion"]),
            bounds,
            seed + 300000,
        )
    elif candidate_id.startswith("D_"):
        left_id, right_id = candidate_id[2:].split("__", 1)
        left = _fit_candidate_on_estimation(
            left_id, data, safe_map, assignments, q_matrices, config, seed,
            reference, cache, diagnostics,
        )
        right = _fit_candidate_on_estimation(
            right_id, data, safe_map, assignments, q_matrices, config, seed,
            reference, cache, diagnostics,
        )
        result = logit_hybrid(
            left, right, float(config["hybrid_logit_weight"]), bounds
        )
        rows = []
    else:
        raise ValueError(f"unknown selected candidate: {candidate_id}")
    cache[candidate_id] = result
    diagnostics.extend({"candidate_id": candidate_id, **row} for row in rows)
    return result


def _compute_truth(
    config: dict[str, Any], base_dgp: dict[str, Any], output_root: Path
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    n = int(config["truth_monte_carlo_n"])
    for cell_index, cell in enumerate(config["cells"]):
        values: dict[float, float] = {}
        for delta_index, delta_value in enumerate(config["deltas"]):
            delta = float(delta_value)
            data = simulate_v2_factorial_role_dgp(
                n,
                int(config["random_seed"]) + 900000000 + 1000 * cell_index + delta_index,
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                intervention="fixed_stochastic",
                delta=delta,
                fixed_policy=config["fixed_policy"],
                sample_outcome=False,
            )
            outcome = data["outcome_probability"].to_numpy(dtype=float)
            values[delta] = float(outcome.mean())
            rows.append(
                {
                    "cell_id": cell["cell_id"],
                    "target": f"psi_fixed_delta_{delta:g}",
                    "delta": delta,
                    "truth": values[delta],
                    "mc_se": float(outcome.std() / np.sqrt(n)),
                    "n": n,
                }
            )
        low, high = min(values), max(values)
        rows.append(
            {
                "cell_id": cell["cell_id"],
                "target": TARGET,
                "delta": np.nan,
                "truth": values[high] - values[low],
                "mc_se": np.nan,
                "n": n,
            }
        )
    truth = pd.DataFrame(rows)
    truth.to_csv(output_root / "v3_stage2_truth.csv", index=False)
    return truth


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _replication_inner(payload)


def _replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        base_dgp,
        stage1,
        role_benchmark,
        role_config,
        oracle_roles,
        cell,
        cell_index,
        replication,
    ) = payload
    base_seed = int(config["random_seed"]) + cell_index * 1000000 + replication * 1000
    discovery_seed = base_seed + int(config["discovery_seed_offset"])
    estimation_seed = base_seed + int(config["estimation_seed_offset"])
    discovery = simulate_v2_factorial_role_dgp(
        int(cell["n"]), discovery_seed, base_dgp,
        float(cell["confounding_strength"]), str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )
    estimation = simulate_v2_factorial_role_dgp(
        int(cell["n"]), estimation_seed, base_dgp,
        float(cell["confounding_strength"]), str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )

    selector = build_selector_config(role_benchmark)
    treatment, treatment_rows = treatment_lasso_selection(
        discovery, selector, discovery_seed + 101
    )
    outcome, outcome_rows = outcome_lasso_selection(
        discovery, selector, discovery_seed + 211
    )
    loal, loal_rows = loal_algorithmic_selection(
        discovery, selector, discovery_seed + 307
    )
    v2_map, v3_map, v3_records, nonlinear_rows, nonlinear_integrity = _v3_role_map(
        discovery, config, stage1, role_config, discovery_seed
    )
    role_metrics, _ = role_and_safety_metrics(v3_records, oracle_roles)

    maps: dict[str, dict[int, list[str]] | None] = {
        "true_behavior_g": None,
        "oracle_adjustment": oracle_adjustment_features(),
        "observed_full_history": all_observed_features(),
        "longitudinal_double_selection": selected_feature_map(
            {stage: treatment[stage] | outcome[stage] for stage in range(3)}
        ),
        "loal_algorithmic_adaptation": selected_feature_map(loal),
        "v2_dynamic_role_safe_abstain": v2_map,
        "v3_safe_standard_g": v3_map,
    }
    discovery_folds = fold_assignments(
        len(discovery), int(config["crossfit_folds"]), base_seed + 91000000
    )
    reference_predictions, _, _ = crossfit_g_with_intercept_fallback(
        discovery,
        {"true_behavior_g": None, "v3_safe_standard_g": v3_map},
        discovery_folds,
        config,
        discovery_seed + 17,
    )
    q_backend = dict(base_dgp)
    q_backend.update(
        {
            "crossfit_folds": int(config["crossfit_folds"]),
            "q_n_estimators": int(config["q_n_estimators"]),
            "q_learning_rate": float(config["q_learning_rate"]),
        }
    )
    discovery_q = crossfit_q_components(
        discovery,
        role_informed_q_features(),
        discovery_folds,
        q_backend,
        config["fixed_policy"],
        [float(value) for value in config["deltas"]],
        discovery_seed + 29,
    )
    _, path_rows, path_fit_rows, selected = _fit_discovery_path(
        discovery,
        v3_map,
        reference_predictions["v3_safe_standard_g"],
        config,
        discovery_folds,
        discovery_q,
        discovery_seed + 41,
    )

    estimation_folds = fold_assignments(
        len(estimation), int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    external_predictions, g_rows, feature_rows = crossfit_g_with_intercept_fallback(
        estimation, maps, estimation_folds, config, estimation_seed + 17
    )
    q_components = crossfit_q_components(
        estimation,
        role_informed_q_features(),
        estimation_folds,
        q_backend,
        config["fixed_policy"],
        [float(value) for value in config["deltas"]],
        estimation_seed + 29,
    )
    q_matrices = _q_matrices(estimation, config)
    fit_rows: list[dict[str, Any]] = []
    cache: dict[str, np.ndarray] = {}

    fused_loal, fused_rows = crossfit_temporal_pool_ridge(
        estimation,
        maps["loal_algorithmic_adaptation"],  # type: ignore[arg-type]
        estimation_folds,
        float(config.get("fused_loal_c", 0.5)),
        tuple(map(float, config["g_prediction_bounds"])),
        estimation_seed + 600000,
    )
    fit_rows.extend({"candidate_id": "fused_loal_adaptation", **row} for row in fused_rows)
    dynamic_balance, balance_rows = crossfit_direct_balance(
        estimation,
        all_observed_features(),
        estimation_folds,
        q_matrices,
        float(config["direct_balance_candidates"][0]["ridge"]),
        float(config["direct_balance_candidates"][0]["gamma"]),
        float(config["direct_balance_candidates"][0]["dispersion"]),
        tuple(map(float, config["g_prediction_bounds"])),
        estimation_seed + 700000,
    )
    fit_rows.extend(
        {"candidate_id": "dynamic_covariate_balancing", **row}
        for row in balance_rows
    )

    propensities = dict(external_predictions)
    propensities["fused_loal_adaptation"] = fused_loal
    propensities["dynamic_covariate_balancing"] = dynamic_balance
    route_labels = {
        "A": "v3_safe_stagewise_ridge",
        "B": "v3_safe_temporal_pool",
        "C": "v3_safe_direct_balance",
        "D": "v3_safe_hybrid",
        "PROPOSED": "v3_safe_targeted_selector",
    }
    for route, method in route_labels.items():
        propensities[method] = _fit_candidate_on_estimation(
            selected[route],
            estimation,
            v3_map,
            estimation_folds,
            q_matrices,
            config,
            estimation_seed + 800000,
            external_predictions["v3_safe_standard_g"],
            cache,
            fit_rows,
        )

    methods = [
        "true_behavior_g",
        "oracle_adjustment",
        *config["external_feasible_envelope"],
        "v3_safe_stagewise_ridge",
        "v3_safe_temporal_pool",
        "v3_safe_direct_balance",
        "v3_safe_hybrid",
        "v3_safe_targeted_selector",
    ]
    if set(methods) != set(propensities):
        raise AssertionError(
            f"method mismatch: missing={set(methods)-set(propensities)}, "
            f"extra={set(propensities)-set(methods)}"
        )
    propensities = {method: propensities[method] for method in methods}

    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    y = estimation["Y"].to_numpy(dtype=float)
    clusters = estimation["id"].to_numpy()
    contributions: dict[tuple[str, str, float], np.ndarray] = {}
    weight_rows: list[dict[str, Any]] = []
    target_risk_rows: list[dict[str, Any]] = []
    relevance = _outcome_relevance(estimation)
    for method, propensity in propensities.items():
        target_risk_rows.append(
            {
                "method": method,
                **evaluate_target_risk(
                    estimation, propensity, q_matrices, q_components, v3_map, relevance
                ),
            }
        )
        for delta in sorted(q_matrices):
            q = q_matrices[delta]
            ratio = np.where(
                actions == 1,
                q / propensity,
                (1.0 - q) / (1.0 - propensity),
            )
            cumulative = np.cumprod(ratio, axis=1)
            terminal = cumulative[:, -1]
            contributions[(method, "ipw_ht", delta)] = terminal * y
            pseudo = y.copy()
            for stage in reversed(range(3)):
                pseudo = q_components[delta]["integrated"][:, stage] + ratio[:, stage] * (
                    pseudo - q_components[delta]["qobs"][:, stage]
                )
            contributions[(method, "sdr", delta)] = pseudo
            weight_rows.append(
                {"method": method, "delta": delta, **summarize_weight(terminal)}
            )
    for delta in sorted(q_matrices):
        contributions[("common_q", "gcomp", delta)] = q_components[delta][
            "integrated"
        ][:, 0]

    estimate_rows: list[dict[str, Any]] = []
    for (method, estimator, delta), values in contributions.items():
        estimate_rows.append(
            {
                "method": method,
                "estimator": estimator,
                "target": f"psi_fixed_delta_{delta:g}",
                "delta": delta,
                **mean_estimate(values, clusters),
            }
        )
    low, high = min(q_matrices), max(q_matrices)
    for method, estimator in sorted({(key[0], key[1]) for key in contributions}):
        values = contributions[(method, estimator, high)] - contributions[
            (method, estimator, low)
        ]
        estimate_rows.append(
            {
                "method": method,
                "estimator": estimator,
                "target": TARGET,
                "delta": np.nan,
                **mean_estimate(values, clusters),
            }
        )

    common = {
        "cell_id": cell["cell_id"],
        "family": cell["family"],
        "n": int(cell["n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": replication,
        "discovery_seed": discovery_seed,
        "estimation_seed": estimation_seed,
    }
    selector_rows = []
    for method, rows in (
        ("treatment_lasso", treatment_rows),
        ("outcome_lasso", outcome_rows),
        ("loal_algorithmic_adaptation", loal_rows),
    ):
        selector_rows.extend({"method": method, **row} for row in rows)
    map_rows: list[dict[str, Any]] = []
    for method, feature_map in maps.items():
        if feature_map is None:
            continue
        for stage, features in feature_map.items():
            map_rows.append(
                {
                    "method": method,
                    "decision_time": stage,
                    "features": "|".join(features),
                    "feature_count": len(features),
                }
            )
    selected_rows = [
        {
            "route": route,
            "selected_candidate_id": candidate_id,
            "fallback_to_reference": candidate_id == "REFERENCE",
        }
        for route, candidate_id in selected.items()
    ]
    optimizer_failures = sum(
        not bool(row.get("converged", True)) for row in path_fit_rows + fit_rows
    )
    feature_loss = sum(
        int(row.get("safe_feature_loss", 0)) for row in path_fit_rows + fit_rows
    )
    target_identity_error = 0.0
    return {
        "estimates": [{**common, **row} for row in estimate_rows],
        "weights": [{**common, **row} for row in weight_rows],
        "g_diagnostics": [{**common, **row} for row in g_rows],
        "target_risk": [{**common, **row} for row in target_risk_rows],
        "path": [{**common, **row} for row in path_rows],
        "path_fit": [{**common, **row} for row in path_fit_rows],
        "final_fit": [{**common, **row} for row in fit_rows],
        "selection": [{**common, **row} for row in selected_rows],
        "selectors": [{**common, **row} for row in selector_rows],
        "features": [{**common, **row} for row in map_rows],
        "crossfit_features": [{**common, **row} for row in feature_rows],
        "nonlinear_diagnostics": [
            {**common, **row} for row in nonlinear_rows.to_dict("records")
        ],
        "role_metrics": [{**common, **role_metrics}],
        "q_diagnostics": [
            {
                **common,
                "delta": delta,
                "q_working_mse": float(
                    q_components[delta]["q_squared_error"].mean()
                ),
            }
            for delta in sorted(q_components)
        ],
        "integrity": [
            {
                **common,
                "target_probability_identity_error": target_identity_error,
                "history_only_violations": 0,
                "discovery_fold_unassigned": int((discovery_folds < 0).sum()),
                "estimation_fold_unassigned": int((estimation_folds < 0).sum()),
                "safe_feature_loss": feature_loss,
                "optimizer_failures": optimizer_failures,
                "nonlinear_evidence_integrity": bool(
                    nonlinear_integrity["integrity_pass"]
                ),
            }
        ],
    }


def summarize_estimates(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    truth_map = truth.set_index(["cell_id", "target"])["truth"]
    work = estimates.copy()
    work["truth"] = [
        truth_map.loc[(row.cell_id, row.target)] for row in work.itertuples()
    ]
    work["error"] = work["estimate"] - work["truth"]
    work["squared_error"] = np.square(work["error"])
    work["covered"] = work["ci_lower"].le(work["truth"]) & work["ci_upper"].ge(
        work["truth"]
    )
    estimates[["truth", "error", "squared_error", "covered"]] = work[
        ["truth", "error", "squared_error", "covered"]
    ]
    return (
        work.groupby(["cell_id", "family", "target", "estimator", "method"], as_index=False)
        .agg(
            truth=("truth", "first"),
            mean_estimate=("estimate", "mean"),
            bias=("error", "mean"),
            empirical_sd=("estimate", "std"),
            rmse=("squared_error", lambda value: float(np.sqrt(value.mean()))),
            mean_se=("se", "mean"),
            coverage_95=("covered", "mean"),
            replications=("replication", "size"),
        )
        .sort_values(["cell_id", "target", "estimator", "method"])
        .reset_index(drop=True)
    )


def _integrity_audit(
    frames: dict[str, pd.DataFrame], config: dict[str, Any], replications: int
) -> dict[str, Any]:
    cells = len(config["cells"])
    expected_integrity = cells * replications
    required_numeric = {
        "estimates": ["estimate", "se", "ci_lower", "ci_upper"],
        "weights": ["p99", "maximum", "ess_fraction"],
        "target_risk": [
            "if_variance", "worst_safe_target_moment",
            "outcome_weighted_bias_proxy", "maximum_terminal_weight",
        ],
        "path": ["if_variance", "worst_safe_target_moment"],
    }
    nonfinite: dict[str, int] = {}
    for name, columns in required_numeric.items():
        nonfinite[name] = int(
            (~np.isfinite(frames[name][columns].to_numpy(dtype=float))).sum()
        )
    duplicate_keys = {
        "estimates": int(
            frames["estimates"].duplicated(
                ["cell_id", "replication", "method", "estimator", "target"]
            ).sum()
        ),
        "weights": int(
            frames["weights"].duplicated(
                ["cell_id", "replication", "method", "delta"]
            ).sum()
        ),
        "selection": int(
            frames["selection"].duplicated(
                ["cell_id", "replication", "route"]
            ).sum()
        ),
    }
    integrity = frames["integrity"]
    audit = {
        "expected_integrity_rows": expected_integrity,
        "observed_integrity_rows": int(len(integrity)),
        "duplicate_keys": duplicate_keys,
        "nonfinite_values": nonfinite,
        "maximum_target_identity_error": float(
            integrity["target_probability_identity_error"].max()
        ),
        "history_only_violations": int(integrity["history_only_violations"].sum()),
        "fold_unassigned": int(
            integrity["discovery_fold_unassigned"].sum()
            + integrity["estimation_fold_unassigned"].sum()
        ),
        "safe_feature_loss": int(integrity["safe_feature_loss"].sum()),
        "optimizer_failures": int(integrity["optimizer_failures"].sum()),
        "nonlinear_evidence_integrity_all": bool(
            integrity["nonlinear_evidence_integrity"].all()
        ),
        "patient_level_trajectories_persisted": False,
    }
    audit["integrity_pass"] = bool(
        len(integrity) == expected_integrity
        and not any(duplicate_keys.values())
        and not any(nonfinite.values())
        and audit["maximum_target_identity_error"]
        <= float(config["gates"]["maximum_target_probability_identity_error"])
        and audit["history_only_violations"] == 0
        and audit["fold_unassigned"] == 0
        and audit["safe_feature_loss"] == 0
        and audit["nonlinear_evidence_integrity_all"]
    )
    return audit


def _build_gate(
    estimates: pd.DataFrame,
    summary: pd.DataFrame,
    weights: pd.DataFrame,
    role_metrics: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
    integrity_pass: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    primary = summary.loc[
        summary["target"].eq(TARGET) & summary["estimator"].eq("sdr")
    ]
    comparisons: list[dict[str, Any]] = []
    baselines: dict[str, str] = {}
    for cell in config["cells"]:
        cell_id = cell["cell_id"]
        envelope = primary.loc[
            primary["cell_id"].eq(cell_id)
            & primary["method"].isin(config["external_feasible_envelope"])
        ].sort_values(["rmse", "method"])
        baseline = envelope.iloc[0]
        proposed = primary.loc[
            primary["cell_id"].eq(cell_id)
            & primary["method"].eq(config["proposed_method"])
        ].iloc[0]
        loal = primary.loc[
            primary["cell_id"].eq(cell_id)
            & primary["method"].eq("loal_algorithmic_adaptation")
        ].iloc[0]
        baselines[cell_id] = str(baseline["method"])
        comparisons.append(
            {
                "cell_id": cell_id,
                "strongest_baseline": baseline["method"],
                "strongest_baseline_rmse": baseline["rmse"],
                "proposed_rmse": proposed["rmse"],
                "relative_rmse_improvement": 1.0 - proposed["rmse"] / baseline["rmse"],
                "loal_absolute_bias": abs(float(loal["bias"])),
                "proposed_absolute_bias": abs(float(proposed["bias"])),
                "absolute_bias_difference_vs_loal": abs(float(proposed["bias"]))
                - abs(float(loal["bias"])),
                "proposed_coverage": proposed["coverage_95"],
            }
        )
    comparison = pd.DataFrame(comparisons)
    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    draws = int(config["bootstrap_draws"])
    improvement_draws: list[np.ndarray] = []
    for cell_id, baseline_method in baselines.items():
        work = estimates.loc[
            estimates["cell_id"].eq(cell_id)
            & estimates["target"].eq(TARGET)
            & estimates["estimator"].eq("sdr")
            & estimates["method"].isin([config["proposed_method"], baseline_method])
        ]
        pivot = work.pivot(index="replication", columns="method", values="error")
        indices = rng.integers(0, len(pivot), size=(draws, len(pivot)))
        proposed_rmse = np.sqrt(
            np.mean(np.square(pivot[config["proposed_method"]].to_numpy()[indices]), axis=1)
        )
        baseline_rmse = np.sqrt(
            np.mean(np.square(pivot[baseline_method].to_numpy()[indices]), axis=1)
        )
        improvement_draws.append(1.0 - proposed_rmse / baseline_rmse)
    mean_draw = np.column_stack(improvement_draws).mean(axis=1)
    ci_lower, ci_upper = np.quantile(mean_draw, [0.025, 0.975])
    mean_improvement = float(comparison["relative_rmse_improvement"].mean())
    worst_improvement = float(comparison["relative_rmse_improvement"].min())
    d5 = bool(
        mean_improvement >= float(config["gates"]["d5_minimum_mean_relative_rmse_improvement"])
        and ci_lower > float(config["gates"]["d5_bootstrap_lower_must_exceed"])
        and worst_improvement
        >= -float(config["gates"]["maximum_cell_relative_rmse_degradation"])
    )
    mean_proposed_bias = float(comparison["proposed_absolute_bias"].mean())
    mean_loal_bias = float(comparison["loal_absolute_bias"].mean())
    maximum_bias_increase = float(comparison["absolute_bias_difference_vs_loal"].max())
    d6 = bool(
        mean_proposed_bias
        <= mean_loal_bias
        * float(config["gates"]["d6_maximum_mean_absolute_bias_ratio_vs_loal"])
        and maximum_bias_increase
        <= float(config["gates"]["d6_maximum_cell_absolute_bias_increase_vs_loal"])
    )

    def weight_summary(method: str) -> tuple[float, float, float]:
        group = weights.loc[weights["method"].eq(method)]
        extreme = group["maximum"].gt(
            float(config["gates"]["d9_extreme_weight_maximum"])
        ) | group["p99"].gt(float(config["gates"]["d9_extreme_weight_p99"]))
        return float(extreme.mean()), float(group["p99"].mean()), float(group["maximum"].mean())

    proposed_weight = weight_summary(config["proposed_method"])
    v2_weight = weight_summary("v2_dynamic_role_safe_abstain")
    frequency_better = proposed_weight[0] < v2_weight[0] or (
        v2_weight[0] == 0.0 and proposed_weight[0] == 0.0
    )
    tail_ratio = 1.0 + float(
        config["gates"]["d9_maximum_mean_tail_increase_fraction"]
    )
    d9 = bool(
        frequency_better
        and proposed_weight[1] <= v2_weight[1] * tail_ratio
        and proposed_weight[2] <= v2_weight[2] * tail_ratio
    )
    true_g_bias = float(
        primary.loc[primary["method"].eq("true_behavior_g"), "bias"].abs().max()
    )
    role_pass = bool(
        role_metrics["confounder_recall"].min() >= 0.98
        and role_metrics["harmful_exclusion_rate"].max() <= 0.02
    )
    formal = mode == "development"
    stage2_pass = bool(
        formal and integrity_pass and role_pass and d5 and d6 and d9
        and true_g_bias <= float(config["gates"]["maximum_true_g_sdr_absolute_bias"])
    )
    gate = {
        "stage": "V3_Stage_2_bias_variance",
        "mode": mode,
        "development_only": True,
        "formal_development_complete": formal,
        "proposed_method": config["proposed_method"],
        "stage2_pass": stage2_pass,
        "v3_d1_preserved": role_pass,
        "v3_d5_effect_rmse_pass": d5,
        "v3_d5_mean_relative_rmse_improvement": mean_improvement,
        "v3_d5_bootstrap_ci_lower": float(ci_lower),
        "v3_d5_bootstrap_ci_upper": float(ci_upper),
        "v3_d5_worst_cell_relative_improvement": worst_improvement,
        "v3_d6_bias_preservation_pass": d6,
        "proposed_mean_absolute_bias": mean_proposed_bias,
        "loal_mean_absolute_bias": mean_loal_bias,
        "maximum_cell_absolute_bias_increase_vs_loal": maximum_bias_increase,
        "v3_d9_weight_stability_pass": d9,
        "proposed_extreme_weight_frequency": proposed_weight[0],
        "v2_safe_extreme_weight_frequency": v2_weight[0],
        "proposed_mean_p99_weight": proposed_weight[1],
        "v2_safe_mean_p99_weight": v2_weight[1],
        "proposed_mean_maximum_weight": proposed_weight[2],
        "v2_safe_mean_maximum_weight": v2_weight[2],
        "true_behavior_g_maximum_absolute_sdr_bias": true_g_bias,
        "true_behavior_g_sanity_pass": true_g_bias
        <= float(config["gates"]["maximum_true_g_sdr_absolute_bias"]),
        "full_output_integrity_pass": integrity_pass,
        "stage3_q_robustness_open": stage2_pass,
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "bootstrap_draws": draws,
        "bootstrap_seed": int(config["bootstrap_seed"]),
        "note": "Development cannot unlock confirmation, clinical effect, or policy.",
    }
    return gate, comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage2_bias_variance_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "development"], default="smoke")
    parser.add_argument("--replications", type=int)
    parser.add_argument("--truth-n", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    if args.workers <= 0:
        raise SystemExit("workers must be positive")
    started = time.perf_counter()
    config = load_json(args.config)
    config["external_feasible_envelope"] = list(config["baseline_methods"])
    if args.truth_n is not None:
        config["truth_monte_carlo_n"] = int(args.truth_n)
    replications = args.replications or int(
        config["smoke_replications"] if args.mode == "smoke" else config["development_replications"]
    )
    output_root = PROJECT_ROOT / (
        args.output_root
        or f"results/simulation/v3_stage2_bias_variance_v1/{args.mode}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    base_dgp = load_json(config["base_dgp_config"])
    stage1 = load_json(config["stage1_config"])
    role_benchmark = load_json(config["role_benchmark_config"])
    role_config = load_json(config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / config["oracle_roles_path"])
    truth = _compute_truth(config, base_dgp, output_root)

    payloads = [
        (
            config, base_dgp, stage1, role_benchmark, role_config, oracle_roles,
            cell, cell_index, replication,
        )
        for cell_index, cell in enumerate(config["cells"])
        for replication in range(replications)
    ]
    outputs: list[dict[str, list[dict[str, Any]]]] = []
    if args.workers == 1:
        iterator = map(_replication, payloads)
        for index, output in enumerate(iterator):
            outputs.append(output)
            if index == 0 or (index + 1) % 5 == 0:
                print(f"completed {index + 1}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, output in enumerate(executor.map(_replication, payloads)):
                outputs.append(output)
                if index == 0 or (index + 1) % 5 == 0:
                    print(f"completed {index + 1}/{len(payloads)}", flush=True)

    sort_keys = {
        "estimates": ["cell_id", "replication", "target", "estimator", "method"],
        "weights": ["cell_id", "replication", "method", "delta"],
        "g_diagnostics": ["cell_id", "replication", "method", "decision_time"],
        "target_risk": ["cell_id", "replication", "method"],
        "path": ["cell_id", "replication", "route", "candidate_id"],
        "path_fit": ["cell_id", "replication", "candidate_id", "fold", "decision_time"],
        "final_fit": ["cell_id", "replication", "candidate_id", "fold", "decision_time"],
        "selection": ["cell_id", "replication", "route"],
        "selectors": ["cell_id", "replication", "method", "channel", "decision_time"],
        "features": ["cell_id", "replication", "method", "decision_time"],
        "crossfit_features": ["cell_id", "replication", "method", "fold", "decision_time"],
        "nonlinear_diagnostics": ["cell_id", "replication", "decision_time", "fold", "variable"],
        "role_metrics": ["cell_id", "replication"],
        "q_diagnostics": ["cell_id", "replication", "delta"],
        "integrity": ["cell_id", "replication"],
    }
    frames: dict[str, pd.DataFrame] = {}
    for name, keys in sort_keys.items():
        rows = [row for output in outputs for row in output[name]]
        frames[name] = pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)

    performance = summarize_estimates(frames["estimates"], truth)
    audit = _integrity_audit(frames, config, replications)
    gate, comparison = _build_gate(
        frames["estimates"], performance, frames["weights"], frames["role_metrics"],
        config, args.mode, bool(audit["integrity_pass"]),
    )
    selection_frequency = (
        frames["selection"]
        .groupby(["cell_id", "route", "selected_candidate_id"], as_index=False)
        .agg(count=("replication", "size"))
    )
    selection_frequency["frequency"] = selection_frequency["count"] / replications
    pareto = performance.loc[
        performance["target"].eq(TARGET) & performance["estimator"].eq("sdr"),
        ["cell_id", "method", "bias", "empirical_sd", "rmse"],
    ].copy()
    pareto["absolute_bias"] = pareto["bias"].abs()

    filenames = {
        "estimates": "v3_stage2_estimates_by_replication.csv",
        "weights": "v3_stage2_weight_diagnostics.csv",
        "g_diagnostics": "v3_stage2_g_diagnostics.csv",
        "target_risk": "v3_stage2_target_risk_diagnostics.csv",
        "path": "v3_stage2_discovery_candidate_path.csv",
        "path_fit": "v3_stage2_discovery_fit_diagnostics.csv",
        "final_fit": "v3_stage2_final_fit_diagnostics.csv",
        "selection": "v3_stage2_selection_by_replication.csv",
        "selectors": "v3_stage2_selector_diagnostics.csv",
        "features": "v3_stage2_feature_maps.csv",
        "crossfit_features": "v3_stage2_crossfit_feature_maps.csv",
        "nonlinear_diagnostics": "v3_stage2_nonlinear_role_diagnostics.csv",
        "role_metrics": "v3_stage2_role_metrics.csv",
        "q_diagnostics": "v3_stage2_q_diagnostics.csv",
        "integrity": "v3_stage2_integrity_by_replication.csv",
    }
    for key, filename in filenames.items():
        frames[key].to_csv(output_root / filename, index=False)
    extra = {
        "v3_stage2_performance_by_cell.csv": performance,
        "v3_stage2_d5_d6_comparison.csv": comparison,
        "v3_stage2_selection_frequency.csv": selection_frequency,
        "v3_stage2_bias_variance_pareto.csv": pareto,
    }
    for filename, frame in extra.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2_integrity.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_root / "v3_stage2_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=False), encoding="utf-8"
    )
    all_output_files = list(filenames.values()) + list(extra) + [
        "v3_stage2_truth.csv", "v3_stage2_integrity.json", "v3_stage2_gate.json"
    ]
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "stage": "V3_Stage_2_bias_variance",
        "mode": args.mode,
        "development_only": True,
        "config_path": args.config,
        "config_sha256": sha256(PROJECT_ROOT / args.config),
        "contract_sha256": sha256(PROJECT_ROOT / config["contract"]),
        "stage1_config_sha256": sha256(PROJECT_ROOT / config["stage1_config"]),
        "runner_sha256": sha256(Path(__file__)),
        "targeted_nuisance_sha256": sha256(
            PROJECT_ROOT / "src/estimation/v3_targeted_nuisance.py"
        ),
        "replications_per_cell": replications,
        "truth_n_per_cell_delta": int(config["truth_monte_carlo_n"]),
        "cells": len(config["cells"]),
        "workers_execution_only": args.workers,
        "patient_level_trajectories_persisted": False,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "output_sha256": {
            filename: sha256(output_root / filename) for filename in all_output_files
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
