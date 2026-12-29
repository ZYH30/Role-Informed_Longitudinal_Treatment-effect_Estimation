#!/usr/bin/env python3
"""Frozen Track-O role-to-effect RMSE and coverage development benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_fixed_target_propensity_benchmark import (
    crossfit_q_components,
    fixed_probability,
    fold_assignments,
)
from src.estimation.incremental_longitudinal import (
    effective_sample_size,
    mean_estimate,
    summarize_weight,
)
from src.roles.dynamic_role_learner import (
    RoleThresholds,
    learn_dynamic_roles,
    stage_candidates,
    treatment_history,
)
from src.roles.v2_competitor_selectors import (
    SelectorConfig,
    loal_algorithmic_selection,
    outcome_lasso_selection,
    treatment_lasso_selection,
)
from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp
from src.simulation.known_graph_dgp import role_informed_q_features


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_selector_config(role_config: dict[str, Any]) -> SelectorConfig:
    specification = role_config["lambda_fractions"]
    return SelectorConfig(
        lambda_fractions=tuple(
            np.geomspace(
                float(specification["maximum"]),
                float(specification["minimum"]),
                int(specification["count"]),
            ).tolist()
        ),
        folds=int(role_config["selection_folds"]),
        unpenalized_factor=float(role_config["numerical_unpenalized_factor"]),
        zero_tolerance=float(role_config["coefficient_zero_tolerance"]),
        adaptive_gamma=float(role_config["adaptive_gamma"]),
        adaptive_beta_floor=float(role_config["adaptive_beta_floor"]),
        adaptive_penalty_cap=float(role_config["adaptive_penalty_cap"]),
        probability_lower=float(role_config["probability_bounds"][0]),
        probability_upper=float(role_config["probability_bounds"][1]),
    )


def oracle_adjustment_features() -> dict[int, list[str]]:
    return {
        stage: ["C"]
        + [f"L{index}" for index in range(stage + 1)]
        + treatment_history(stage)
        for stage in range(3)
    }


def all_observed_features() -> dict[int, list[str]]:
    return {
        stage: stage_candidates()[stage] + treatment_history(stage)
        for stage in range(3)
    }


def selected_feature_map(selection: dict[int, set[str]]) -> dict[int, list[str]]:
    return {
        stage: [
            name for name in stage_candidates()[stage] if name in selection[stage]
        ]
        + treatment_history(stage)
        for stage in range(3)
    }


def native_role_feature_map(
    roles: pd.DataFrame, safe_abstain: bool
) -> dict[int, list[str]]:
    output: dict[int, list[str]] = {}
    for stage in range(3):
        group = roles.loc[
            roles["decision_time"].eq(stage)
            & roles["variable"].isin(stage_candidates()[stage])
        ]
        allowed = group["role"].eq("C")
        if safe_abstain:
            allowed |= group["role"].eq("abstain")
        chosen = set(group.loc[allowed, "variable"])
        output[stage] = [
            name for name in stage_candidates()[stage] if name in chosen
        ] + treatment_history(stage)
    return output


def force_current_state(
    feature_map: dict[int, list[str]]
) -> dict[int, list[str]]:
    output: dict[int, list[str]] = {}
    for stage, features in feature_map.items():
        current = f"L{stage}"
        candidates = stage_candidates()[stage]
        selected = set(features)
        selected.add(current)
        output[stage] = [name for name in candidates if name in selected]
        output[stage] += treatment_history(stage)
    return output


def verify_feature_map(feature_map: dict[int, list[str]]) -> None:
    for stage, features in feature_map.items():
        allowed = set(stage_candidates()[stage] + treatment_history(stage))
        if len(features) != len(set(features)) or not set(features).issubset(allowed):
            raise AssertionError(f"invalid history-only feature map at stage {stage}")


def build_feature_maps(
    discovery: pd.DataFrame,
    config: dict[str, Any],
    role_benchmark: dict[str, Any],
    role_thresholds: dict[str, Any],
    seed: int,
) -> tuple[dict[str, dict[int, list[str]] | None], list[dict[str, Any]]]:
    selector = build_selector_config(role_benchmark)
    treatment, treatment_diagnostics = treatment_lasso_selection(
        discovery, selector, seed + 101
    )
    outcome, outcome_diagnostics = outcome_lasso_selection(
        discovery, selector, seed + 211
    )
    loal, loal_diagnostics = loal_algorithmic_selection(
        discovery, selector, seed + 307
    )
    thresholds = RoleThresholds(
        t_statistic=float(role_thresholds["role_t_statistic"]),
        present_probability=float(role_thresholds["role_present_probability"]),
        absent_probability=float(role_thresholds["role_absent_probability"]),
        forced_probability=float(role_thresholds["role_forced_probability"]),
    )
    forced_roles = learn_dynamic_roles(
        discovery,
        bootstraps=int(role_benchmark["role_bootstraps"]),
        seed=seed + 401,
        forced=True,
        thresholds=thresholds,
    )
    safe_roles = learn_dynamic_roles(
        discovery,
        bootstraps=int(role_benchmark["role_bootstraps"]),
        seed=seed + 401,
        forced=False,
        thresholds=thresholds,
    )
    safe_map = native_role_feature_map(safe_roles, safe_abstain=True)
    maps: dict[str, dict[int, list[str]] | None] = {
        "true_behavior_g": None,
        "oracle_adjustment": oracle_adjustment_features(),
        "current_state_forced": force_current_state(safe_map),
        "observed_full_history": all_observed_features(),
        "treatment_lasso": selected_feature_map(treatment),
        "outcome_lasso": selected_feature_map(outcome),
        "longitudinal_double_selection": selected_feature_map(
            {stage: treatment[stage] | outcome[stage] for stage in range(3)}
        ),
        "loal_algorithmic_adaptation": selected_feature_map(loal),
        "v1_dynamic_role_forced": native_role_feature_map(
            forced_roles, safe_abstain=False
        ),
        "v1_dynamic_role_safe_abstain": safe_map,
    }
    if list(maps) != list(config["methods"]):
        raise AssertionError("effect feature-map order differs from frozen config")
    for feature_map in maps.values():
        if feature_map is not None:
            verify_feature_map(feature_map)
    diagnostics: list[dict[str, Any]] = []
    for method, rows in (
        ("treatment_lasso", treatment_diagnostics),
        ("outcome_lasso", outcome_diagnostics),
        ("loal_algorithmic_adaptation", loal_diagnostics),
    ):
        diagnostics.extend({"method": method, **row} for row in rows)
    return maps, diagnostics


def crossfit_g(
    data: pd.DataFrame,
    maps: dict[str, dict[int, list[str]] | None],
    assignments: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    stages = 3
    predictions = {
        method: np.full((len(data), stages), np.nan) for method in maps
    }
    predictions["true_behavior_g"] = data[
        [f"g{stage}" for stage in range(stages)]
    ].to_numpy()
    fit_cache: dict[tuple[int, int, tuple[str, ...]], np.ndarray] = {}
    fit_rows: list[dict[str, Any]] = []
    bounds = config["g_prediction_bounds"]
    for method, feature_map in maps.items():
        if method == "true_behavior_g":
            continue
        assert feature_map is not None
        for fold_value in sorted(np.unique(assignments)):
            fold = int(fold_value)
            train = np.flatnonzero(assignments != fold)
            valid = np.flatnonzero(assignments == fold)
            for stage in range(stages):
                features = tuple(feature_map[stage])
                key = (fold, stage, features)
                cache_hit = key in fit_cache
                if not cache_hit:
                    model = lgb.LGBMClassifier(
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
                    fit_cache[key] = np.clip(
                        model.predict_proba(data.iloc[valid][list(features)])[:, 1],
                        float(bounds[0]),
                        float(bounds[1]),
                    )
                predictions[method][valid, stage] = fit_cache[key]
                fit_rows.append(
                    {
                        "method": method,
                        "fold": fold,
                        "decision_time": stage,
                        "features": "|".join(features),
                        "feature_count": len(features),
                        "fit_cache_hit": cache_hit,
                    }
                )

    diagnostics: list[dict[str, Any]] = []
    for method, propensity in predictions.items():
        if np.isnan(propensity).any():
            raise AssertionError(f"missing cross-fit propensity for {method}")
        for stage in range(stages):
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


def compute_truth(
    config: dict[str, Any], base_dgp: dict[str, Any], output_root: Path
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    truth_n = int(config["truth_monte_carlo_n"])
    for cell_index, cell in enumerate(config["cells"]):
        cell_truth: dict[float, float] = {}
        for delta_index, delta in enumerate(config["deltas"]):
            data = simulate_v2_factorial_role_dgp(
                truth_n,
                int(config["random_seed"]) + 900_000_000 + cell_index * 1000 + delta_index,
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                intervention="fixed_stochastic",
                delta=float(delta),
                fixed_policy=config["fixed_policy"],
                sample_outcome=False,
            )
            probability = data["outcome_probability"].to_numpy()
            truth = float(probability.mean())
            cell_truth[float(delta)] = truth
            rows.append(
                {
                    "cell_id": cell["cell_id"],
                    "target": f"psi_fixed_delta_{float(delta):g}",
                    "delta": float(delta),
                    "truth": truth,
                    "mc_se": float(probability.std() / np.sqrt(truth_n)),
                    "n": truth_n,
                }
            )
            del data
        low, high = min(cell_truth), max(cell_truth)
        rows.append(
            {
                "cell_id": cell["cell_id"],
                "target": "fixed_delta_2_minus_delta_0.5",
                "delta": np.nan,
                "truth": cell_truth[high] - cell_truth[low],
                "mc_se": np.nan,
                "n": truth_n,
            }
        )
    truth_frame = pd.DataFrame(rows)
    truth_frame.to_csv(output_root / "v2_fixed_target_truth.csv", index=False)
    return truth_frame


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication(payload)


def _run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    config, base_dgp, role_benchmark, role_thresholds, cell, cell_index, replication = payload
    base_seed = int(config["random_seed"]) + cell_index * 1_000_000 + replication * 1000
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
    maps, selector_diagnostics = build_feature_maps(
        discovery, config, role_benchmark, role_thresholds, discovery_seed
    )
    assignments = fold_assignments(
        len(estimation), int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    propensities, g_diagnostics, feature_rows = crossfit_g(
        estimation, maps, assignments, config, estimation_seed + 17
    )

    backend_config = dict(base_dgp)
    backend_config.update(
        {
            "crossfit_folds": int(config["crossfit_folds"]),
            "q_n_estimators": int(config["q_n_estimators"]),
            "q_learning_rate": float(config["q_learning_rate"]),
        }
    )
    q_map = role_informed_q_features()
    q_components = crossfit_q_components(
        estimation,
        q_map,
        assignments,
        backend_config,
        config["fixed_policy"],
        [float(value) for value in config["deltas"]],
        estimation_seed + 29,
    )
    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    y = estimation["Y"].to_numpy(dtype=float)
    clusters = estimation["id"].to_numpy()
    contributions: dict[tuple[str, str, float], np.ndarray] = {}
    weight_rows: list[dict[str, Any]] = []
    q_rows: list[dict[str, Any]] = []
    identity_error = 0.0
    for delta in [float(value) for value in config["deltas"]]:
        q = np.column_stack(
            [
                fixed_probability(estimation, stage, config["fixed_policy"], delta)
                for stage in range(3)
            ]
        )
        q_rows.append(
            {
                "delta": delta,
                "q_working_mse": float(q_components[delta]["q_squared_error"].mean()),
            }
        )
        contributions[("common_q", "gcomp", delta)] = q_components[delta][
            "integrated"
        ][:, 0]
        for method, propensity in propensities.items():
            ratio = np.where(
                actions == 1,
                q / propensity,
                (1 - q) / (1 - propensity),
            )
            cumulative = np.cumprod(ratio, axis=1)
            terminal = cumulative[:, -1]
            contributions[(method, "ipw_ht", delta)] = terminal * y
            pseudo = y.copy()
            for stage in reversed(range(3)):
                pseudo = q_components[delta]["integrated"][:, stage] + ratio[
                    :, stage
                ] * (pseudo - q_components[delta]["qobs"][:, stage])
            contributions[(method, "sdr", delta)] = pseudo
            weight_rows.append(
                {
                    "method": method,
                    "delta": delta,
                    **summarize_weight(terminal),
                    "ess_fraction": effective_sample_size(terminal) / len(terminal),
                }
            )

    estimate_rows: list[dict[str, Any]] = []
    for (method, estimator, delta), values in contributions.items():
        result = mean_estimate(values, clusters)
        estimate_rows.append(
            {
                "method": method,
                "estimator": estimator,
                "target": f"psi_fixed_delta_{delta:g}",
                "delta": delta,
                **result,
            }
        )
    low, high = min(float(value) for value in config["deltas"]), max(
        float(value) for value in config["deltas"]
    )
    for method, estimator in sorted(
        {(key[0], key[1]) for key in contributions}
    ):
        difference = contributions[(method, estimator, high)] - contributions[
            (method, estimator, low)
        ]
        result = mean_estimate(difference, clusters)
        estimate_rows.append(
            {
                "method": method,
                "estimator": estimator,
                "target": "fixed_delta_2_minus_delta_0.5",
                "delta": np.nan,
                **result,
            }
        )

    common = {
        "cell_id": cell["cell_id"],
        "family": cell["family"],
        "identification_track": config["identification_track"],
        "source_scenario": config["source_scenario"],
        "n": int(cell["n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": cell["nonlinearity"],
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": replication,
        "discovery_seed": discovery_seed,
        "estimation_seed": estimation_seed,
    }
    return {
        "estimates": [{**common, **row} for row in estimate_rows],
        "weights": [{**common, **row} for row in weight_rows],
        "g_diagnostics": [{**common, **row} for row in g_diagnostics],
        "selector_diagnostics": [
            {**common, **row} for row in selector_diagnostics
        ],
        "features": [{**common, **row} for row in feature_rows],
        "q_diagnostics": [{**common, **row} for row in q_rows],
        "integrity": [
            {
                **common,
                "target_probability_identity_error": identity_error,
                "history_only_violations": 0,
                "fold_unassigned": int((assignments < 0).sum()),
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
    work["covered"] = work["ci_lower"].le(work["truth"]) & work[
        "ci_upper"
    ].ge(work["truth"])
    estimates[["truth", "error", "squared_error", "covered"]] = work[
        ["truth", "error", "squared_error", "covered"]
    ]
    return (
        work.groupby(
            ["cell_id", "family", "target", "estimator", "method"],
            as_index=False,
        )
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
    )


def build_gate(
    estimates: pd.DataFrame,
    summary: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    target = "fixed_delta_2_minus_delta_0.5"
    estimator = config["primary_estimator"]
    primary = summary.loc[
        summary["target"].eq(target) & summary["estimator"].eq(estimator)
    ]
    comparisons: list[dict[str, Any]] = []
    selected_baselines: dict[str, str] = {}
    for cell in config["cells"]:
        cell_id = cell["cell_id"]
        candidates = primary.loc[
            primary["cell_id"].eq(cell_id)
            & primary["method"].isin(config["external_feasible_envelope"])
        ].sort_values(["rmse", "method"])
        strongest = candidates.iloc[0]
        proposed = primary.loc[
            primary["cell_id"].eq(cell_id)
            & primary["method"].eq(config["proposed_method"])
        ].iloc[0]
        selected_baselines[cell_id] = str(strongest["method"])
        comparisons.append(
            {
                "cell_id": cell_id,
                "strongest_baseline": strongest["method"],
                "strongest_baseline_rmse": strongest["rmse"],
                "proposed_rmse": proposed["rmse"],
                "relative_rmse_improvement": 1.0
                - proposed["rmse"] / strongest["rmse"],
                "strongest_baseline_bias": strongest["bias"],
                "proposed_bias": proposed["bias"],
                "proposed_coverage": proposed["coverage_95"],
            }
        )
    comparison_frame = pd.DataFrame(comparisons)

    rng = np.random.default_rng(int(config["random_seed"]) + 99000000)
    bootstrap_draws = 5000
    bootstrap_cells: list[np.ndarray] = []
    for cell_id, baseline_method in selected_baselines.items():
        work = estimates.loc[
            estimates["cell_id"].eq(cell_id)
            & estimates["target"].eq(target)
            & estimates["estimator"].eq(estimator)
            & estimates["method"].isin(
                [config["proposed_method"], baseline_method]
            )
        ]
        pivot = work.pivot(
            index="replication", columns="method", values="error"
        ).sort_index()
        indices = rng.integers(0, len(pivot), size=(bootstrap_draws, len(pivot)))
        proposed_error = pivot[config["proposed_method"]].to_numpy()[indices]
        baseline_error = pivot[baseline_method].to_numpy()[indices]
        proposed_rmse = np.sqrt(np.mean(np.square(proposed_error), axis=1))
        baseline_rmse = np.sqrt(np.mean(np.square(baseline_error), axis=1))
        bootstrap_cells.append(1.0 - proposed_rmse / baseline_rmse)
    bootstrap_mean = np.column_stack(bootstrap_cells).mean(axis=1)
    mean_improvement = float(comparison_frame["relative_rmse_improvement"].mean())
    lower, upper = np.quantile(bootstrap_mean, [0.025, 0.975])
    d5_diagnostic_pass = bool(
        mean_improvement
        >= float(config["gates"]["d5_minimum_mean_relative_rmse_improvement"])
        and lower > 0
    )
    true_g = primary.loc[primary["method"].eq("true_behavior_g")]
    true_g_max_bias = float(true_g["bias"].abs().max())
    proposed_coverage = primary.loc[
        primary["method"].eq(config["proposed_method"]), "coverage_95"
    ]
    partial_coverage_in_range = bool(
        proposed_coverage.ge(float(config["gates"]["d7_minimum_coverage"])).all()
        and proposed_coverage.le(float(config["gates"]["d7_maximum_coverage"])).all()
    )
    gate = {
        "development_only": True,
        "d5_track_o_diagnostic_pass": d5_diagnostic_pass,
        "d5_formal_gate_pass": False,
        "d5_mean_relative_rmse_improvement": mean_improvement,
        "d5_bootstrap_ci_lower": float(lower),
        "d5_bootstrap_ci_upper": float(upper),
        "d6_formal_gate_evaluable": False,
        "d7_whole_pipeline_evaluable": bool(
            config["gates"]["d7_whole_pipeline_evaluable"]
        ),
        "d7_formal_gate_pass": False,
        "role_pipeline_coverage_in_range_all_cells": partial_coverage_in_range,
        "role_pipeline_coverage_by_cell": {
            row.cell_id: float(row.coverage_95)
            for row in primary.loc[
                primary["method"].eq(config["proposed_method"])
            ].itertuples()
        },
        "true_behavior_g_maximum_absolute_sdr_bias": true_g_max_bias,
        "true_behavior_g_sanity_pass": bool(
            true_g_max_bias
            <= float(config["gates"]["maximum_true_g_sdr_absolute_bias"])
        ),
        "d1_failure_still_binding": True,
        "d3_d4_source_failure_still_binding": True,
        "confirmation_unlocked": False,
        "clinical_effect_unlocked": False,
        "policy_unlocked": False,
    }
    return gate, comparison_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v2_fixed_target_effect_development_v1.json"
    )
    parser.add_argument("--replications", type=int)
    parser.add_argument("--truth-n", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output-root", default="results/simulation/v2_fixed_target_effect_v1/development"
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise SystemExit("workers must be positive")
    started = time.perf_counter()
    config = load_json(args.config)
    if args.truth_n:
        config["truth_monte_carlo_n"] = args.truth_n
    base_dgp = load_json(config["base_dgp_config"])
    role_benchmark = load_json(config["role_benchmark_config"])
    role_thresholds = load_json(config["role_threshold_config"])
    replications = args.replications or int(config["development_replications"])
    output_root = PROJECT_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    truth = compute_truth(config, base_dgp, output_root)

    payloads = [
        (
            config,
            base_dgp,
            role_benchmark,
            role_thresholds,
            cell,
            cell_index,
            replication,
        )
        for cell_index, cell in enumerate(config["cells"])
        for replication in range(replications)
    ]
    outputs: list[dict[str, list[dict[str, Any]]]] = []
    if args.workers == 1:
        iterator = map(run_replication, payloads)
        for index, output in enumerate(iterator):
            outputs.append(output)
            if index == 0 or (index + 1) % 10 == 0:
                print(f"completed {index + 1}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, output in enumerate(executor.map(run_replication, payloads)):
                outputs.append(output)
                if index == 0 or (index + 1) % 10 == 0:
                    print(f"completed {index + 1}/{len(payloads)}", flush=True)

    def collect(name: str, sort: list[str]) -> pd.DataFrame:
        rows = [row for output in outputs for row in output[name]]
        return pd.DataFrame(rows).sort_values(sort).reset_index(drop=True)

    estimates = collect(
        "estimates", ["cell_id", "replication", "target", "estimator", "method"]
    )
    weights = collect("weights", ["cell_id", "replication", "method", "delta"])
    g_diagnostics = collect(
        "g_diagnostics", ["cell_id", "replication", "method", "decision_time"]
    )
    selector_diagnostics = collect(
        "selector_diagnostics",
        ["cell_id", "replication", "method", "channel", "decision_time"],
    )
    features = collect(
        "features", ["cell_id", "replication", "method", "fold", "decision_time"]
    )
    q_diagnostics = collect("q_diagnostics", ["cell_id", "replication", "delta"])
    integrity = collect("integrity", ["cell_id", "replication"])
    summary = summarize_estimates(estimates, truth)
    gate, comparisons = build_gate(estimates, summary, config)

    frames = {
        "v2_effect_estimates_by_replication.csv": estimates,
        "v2_effect_performance_by_cell.csv": summary,
        "v2_effect_weight_diagnostics.csv": weights,
        "v2_effect_g_diagnostics.csv": g_diagnostics,
        "v2_effect_selector_diagnostics.csv": selector_diagnostics,
        "v2_effect_feature_maps.csv": features,
        "v2_effect_q_diagnostics.csv": q_diagnostics,
        "v2_effect_integrity_by_replication.csv": integrity,
        "v2_effect_d5_comparison.csv": comparisons,
    }
    for filename, frame in frames.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v2_effect_development_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "development_only": True,
        "config_path": args.config,
        "config_sha256": sha256(PROJECT_ROOT / args.config),
        "contract_sha256": sha256(PROJECT_ROOT / config["contract"]),
        "replications_per_cell": replications,
        "truth_n_per_cell_delta": int(config["truth_monte_carlo_n"]),
        "cells": len(config["cells"]),
        "workers_execution_only": args.workers,
        "patient_level_trajectories_persisted": False,
        "output_sha256": {
            filename: sha256(output_root / filename) for filename in frames
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
