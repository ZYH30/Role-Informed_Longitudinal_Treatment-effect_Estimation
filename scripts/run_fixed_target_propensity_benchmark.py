#!/usr/bin/env python3
"""Fixed-target benchmark for role-informed propensity and g/Q robustness."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import KFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_known_graph_incremental_benchmark import fit_q
from src.estimation.incremental_longitudinal import (
    effective_sample_size,
    mean_estimate,
    summarize_weight,
)
from src.roles.dynamic_role_learner import (
    RoleThresholds,
    learn_dynamic_roles,
    role_adjustment_features,
    role_recovery,
    stage_candidates,
    treatment_history,
)
from src.simulation.known_graph_dgp import (
    expit,
    incremental_probability,
    role_informed_q_features,
    simulate_longitudinal_dgp,
)


NORMAL_975 = 1.959963984540054


def load_json(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_probability(
    data: pd.DataFrame,
    stage: int,
    policy: dict[str, float],
    delta: float,
) -> np.ndarray:
    previous = (
        data[f"A{stage - 1}"].to_numpy(dtype=float)
        if stage > 0
        else np.zeros(len(data))
    )
    linear = (
        float(policy["intercept"])
        + float(policy["c"]) * data["C"].to_numpy()
        + float(policy["current_l"]) * data[f"L{stage}"].to_numpy()
        + float(policy["previous_a"]) * previous
    )
    reference = np.clip(
        expit(linear),
        float(policy["lower_bound"]),
        float(policy["upper_bound"]),
    )
    return incremental_probability(reference, delta)


def fixed_g_panels() -> dict[str, dict[int, list[str]] | None]:
    oracle = {
        stage: ["C"]
        + [f"L{index}" for index in range(stage + 1)]
        + treatment_history(stage)
        for stage in range(3)
    }
    return {
        "true_full_g": None,
        "oracle_adjustment": oracle,
        "instrument_enriched": {
            stage: oracle[stage] + [f"Z{index}" for index in range(stage + 1)]
            for stage in range(3)
        },
        "collider_enriched": {
            stage: oracle[stage] + [f"K{index}" for index in range(1, stage + 1)]
            for stage in range(3)
        },
        "all_observed": {
            stage: stage_candidates()[stage] + treatment_history(stage)
            for stage in range(3)
        },
        "confounder_omitted": {
            stage: [name for name in oracle[stage] if name != f"L{stage}"]
            for stage in range(3)
        },
    }


def fixed_q_panels() -> dict[str, dict[int, list[str]]]:
    oracle = role_informed_q_features()
    return {
        "oracle_q": oracle,
        "all_q": {
            stage: stage_candidates()[stage] + treatment_history(stage)
            for stage in range(3)
        },
        "confounder_omitted_q": {
            stage: [name for name in oracle[stage] if name != f"L{stage}"]
            for stage in range(3)
        },
    }


def verify_feature_map(feature_map: dict[int, list[str]]) -> None:
    for stage, features in feature_map.items():
        allowed = set(stage_candidates()[stage] + treatment_history(stage))
        if len(features) != len(set(features)) or not set(features).issubset(allowed):
            raise AssertionError(f"invalid history-only feature map at stage {stage}")


def fold_assignments(n: int, folds: int, seed: int) -> np.ndarray:
    assignment = np.full(n, -1, dtype=np.int8)
    # NumPy's legacy RandomState requires an unsigned 32-bit seed.  Preserve
    # the full experiment seed in metadata while mapping its deterministic
    # fold stream into the accepted namespace.
    random_state = int(seed) % (2**32)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fold, (_, valid) in enumerate(splitter.split(np.arange(n))):
        assignment[valid] = fold
    return assignment


def crossfit_propensities(
    data: pd.DataFrame,
    panels: dict[str, dict[int, list[str]] | None],
    assignments: np.ndarray,
    config: dict[str, object],
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    stages = int(config["stages"])
    predictions = {
        panel: np.full((len(data), stages), np.nan) for panel in panels
    }
    predictions["true_full_g"] = data[
        [f"g{stage}" for stage in range(stages)]
    ].to_numpy()
    bounds = config["fixed_benchmark"]["g_prediction_bounds"]
    for panel, feature_map in panels.items():
        if panel == "true_full_g":
            continue
        assert feature_map is not None
        verify_feature_map(feature_map)
        for fold_value in sorted(np.unique(assignments)):
            fold = int(fold_value)
            train = np.flatnonzero(assignments != fold)
            valid = np.flatnonzero(assignments == fold)
            for stage in range(stages):
                features = feature_map[stage]
                model = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=int(config["fixed_benchmark"]["g_n_estimators"]),
                    learning_rate=float(config["fixed_benchmark"]["g_learning_rate"]),
                    num_leaves=int(config["fixed_benchmark"]["g_num_leaves"]),
                    min_child_samples=int(
                        config["fixed_benchmark"]["g_min_child_samples"]
                    ),
                    max_bin=int(config["fixed_benchmark"]["g_max_bin"]),
                    force_col_wise=True,
                    reg_lambda=1.0,
                    random_state=seed + 1000 * fold + 100 * stage,
                    n_jobs=4,
                    verbosity=-1,
                )
                model.fit(data.iloc[train][features], data.iloc[train][f"A{stage}"])
                prediction = model.predict_proba(data.iloc[valid][features])[:, 1]
                predictions[panel][valid, stage] = np.clip(
                    prediction, float(bounds[0]), float(bounds[1])
                )
    diagnostic_rows: list[dict[str, object]] = []
    for panel, values in predictions.items():
        if np.isnan(values).any():
            raise AssertionError(f"missing cross-fit propensity for {panel}")
        for stage in range(stages):
            action = data[f"A{stage}"].to_numpy(dtype=int)
            probability = np.clip(values[:, stage], 1e-12, 1 - 1e-12)
            diagnostic_rows.append(
                {
                    "g_panel": panel,
                    "decision_time": stage,
                    "log_loss": log_loss(action, probability, labels=[0, 1]),
                    "brier": brier_score_loss(action, probability),
                    "observed_rate": float(action.mean()),
                    "predicted_rate": float(probability.mean()),
                    "calibration_in_the_large": float(probability.mean() - action.mean()),
                }
            )
    return predictions, diagnostic_rows


def crossfit_q_components(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    dgp_config: dict[str, object],
    policy: dict[str, float],
    deltas: list[float],
    seed: int,
) -> dict[float, dict[str, np.ndarray]]:
    verify_feature_map(feature_map)
    n = len(data)
    stages = int(dgp_config["stages"])
    output = {
        delta: {
            "integrated": np.full((n, stages), np.nan),
            "qobs": np.full((n, stages), np.nan),
            "q_squared_error": np.full((n, stages), np.nan),
        }
        for delta in deltas
    }
    y = data["Y"].to_numpy(dtype=float)
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        for delta in deltas:
            pseudo_train = y[train].copy()
            pseudo_valid = y[valid].copy()
            for stage in reversed(range(stages)):
                action_train = data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
                action_valid = data.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
                prediction_train, prediction_valid = fit_q(
                    data.iloc[train][feature_map[stage]],
                    action_train,
                    pseudo_train,
                    data.iloc[valid][feature_map[stage]],
                    action_valid,
                    dgp_config,
                    seed + 1000 * fold + 100 * int(round(delta * 10)) + stage,
                )
                q_train = fixed_probability(data.iloc[train], stage, policy, delta)
                q_valid = fixed_probability(data.iloc[valid], stage, policy, delta)
                integrated_train = (
                    (1 - q_train) * prediction_train["q0"]
                    + q_train * prediction_train["q1"]
                )
                integrated_valid = (
                    (1 - q_valid) * prediction_valid["q0"]
                    + q_valid * prediction_valid["q1"]
                )
                output[delta]["integrated"][valid, stage] = integrated_valid
                output[delta]["qobs"][valid, stage] = prediction_valid["qobs"]
                output[delta]["q_squared_error"][valid, stage] = np.square(
                    pseudo_valid - prediction_valid["qobs"]
                )
                pseudo_train = np.clip(integrated_train, 0.0, 1.0)
                pseudo_valid = np.clip(integrated_valid, 0.0, 1.0)
    for delta in deltas:
        for name in ("integrated", "qobs", "q_squared_error"):
            if np.isnan(output[delta][name]).any():
                raise AssertionError(f"missing cross-fit Q component: {name}")
    return output


def compute_truth(
    dgp_config: dict[str, object],
    fixed_config: dict[str, object],
    truth_n: int,
    output_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    policy = fixed_config["fixed_policy"]
    rows: list[dict[str, object]] = []
    moment_rows: list[dict[str, object]] = []
    seed = int(dgp_config["random_seed"]) + 70000000
    for index, delta in enumerate(fixed_config["deltas"]):
        data = simulate_longitudinal_dgp(
            truth_n,
            seed + index,
            dgp_config,
            float(dgp_config["positivity_strengths"]["standard"]),
            intervention="fixed_stochastic",
            delta=float(delta),
            sample_outcome=False,
            fixed_policy=policy,
        )
        outcome_probability = data["outcome_probability"].to_numpy()
        rows.append(
            {
                "target": f"psi_fixed_delta_{float(delta):g}",
                "delta": float(delta),
                "truth": float(outcome_probability.mean()),
                "mc_se": float(outcome_probability.std() / np.sqrt(truth_n)),
                "n": truth_n,
            }
        )
        for stage in range(int(dgp_config["stages"])):
            for variable in (f"A{stage}", f"L{stage + 1}"):
                moment_rows.append(
                    {
                        "delta": float(delta),
                        "decision_time": stage,
                        "variable": variable,
                        "truth": float(data[variable].mean()),
                        "n": truth_n,
                    }
                )
    truth = pd.DataFrame(rows)
    low = truth.loc[truth["delta"].eq(min(fixed_config["deltas"])), "truth"].iloc[0]
    high = truth.loc[truth["delta"].eq(max(fixed_config["deltas"])), "truth"].iloc[0]
    truth = pd.concat(
        [
            truth,
            pd.DataFrame(
                [
                    {
                        "target": "fixed_delta_2_minus_delta_0.5",
                        "delta": np.nan,
                        "truth": high - low,
                        "mc_se": np.nan,
                        "n": truth_n,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    moments = pd.DataFrame(moment_rows)
    truth.to_csv(output_root / "fixed_target_truth.csv", index=False)
    moments.to_csv(output_root / "fixed_target_moment_truth.csv", index=False)
    return truth, moments


def one_replication(
    data: pd.DataFrame,
    discovery_data: pd.DataFrame,
    positivity: str,
    replication: int,
    seed: int,
    dgp_config: dict[str, object],
    fixed_config: dict[str, object],
    role_config: dict[str, object],
    moment_truth: pd.DataFrame,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    folds = int(dgp_config["crossfit_folds"])
    assignments = fold_assignments(len(data), folds, seed + 77)
    thresholds = RoleThresholds(
        t_statistic=float(role_config["role_t_statistic"]),
        present_probability=float(role_config["role_present_probability"]),
        absent_probability=float(role_config["role_absent_probability"]),
        forced_probability=float(role_config["role_forced_probability"]),
    )
    g_panels = fixed_g_panels()
    role_rows: list[dict[str, object]] = []
    role_metric_rows: list[dict[str, object]] = []
    oracle_roles = pd.read_csv(role_config["oracle_roles_path"])
    for name, forced in (("learned_forced", True), ("learned_abstain", False)):
        roles = learn_dynamic_roles(
            discovery_data,
            bootstraps=int(role_config["role_bootstraps"]),
            seed=seed + int(role_config["discovery_seed_offset"]) + (1 if forced else 2),
            forced=forced,
            thresholds=thresholds,
        )
        g_panels[name] = role_adjustment_features(roles)
        _, metrics = role_recovery(roles, oracle_roles)
        role_metric_rows.append(
            {"positivity": positivity, "replication": replication, "mode": name, **metrics}
        )
        roles = roles.copy()
        roles.insert(0, "mode", name)
        roles.insert(0, "replication", replication)
        roles.insert(0, "positivity", positivity)
        role_rows.extend(roles.to_dict("records"))
    if list(g_panels) != list(fixed_config["g_panels"]):
        raise AssertionError("g panel order differs from frozen config")

    combined_config = dict(dgp_config)
    combined_config["fixed_benchmark"] = fixed_config
    g_predictions, g_diagnostics = crossfit_propensities(
        data, g_panels, assignments, combined_config, seed + 99
    )
    for row in g_diagnostics:
        row.update({"positivity": positivity, "replication": replication})

    policy = fixed_config["fixed_policy"]
    deltas = [float(value) for value in fixed_config["deltas"]]
    actions = data[[f"A{stage}" for stage in range(3)]].to_numpy(dtype=int)
    q_matrices = {
        delta: np.column_stack(
            [fixed_probability(data, stage, policy, delta) for stage in range(3)]
        )
        for delta in deltas
    }
    ratios: dict[tuple[str, float], np.ndarray] = {}
    weight_rows: list[dict[str, object]] = []
    moment_rows: list[dict[str, object]] = []
    for g_panel, propensity in g_predictions.items():
        for delta in deltas:
            q = q_matrices[delta]
            density_ratio = np.where(
                actions == 1,
                q / propensity,
                (1 - q) / (1 - propensity),
            )
            ratios[(g_panel, delta)] = density_ratio
            cumulative = np.cumprod(density_ratio, axis=1)
            diagnostic = summarize_weight(cumulative[:, -1])
            weight_rows.append(
                {
                    "positivity": positivity,
                    "replication": replication,
                    "g_panel": g_panel,
                    "delta": delta,
                    **diagnostic,
                }
            )
            for stage in range(3):
                for variable in (f"A{stage}", f"L{stage + 1}"):
                    estimate = float(
                        np.mean(cumulative[:, stage] * data[variable].to_numpy())
                    )
                    truth_value = moment_truth.loc[
                        moment_truth["delta"].eq(delta)
                        & moment_truth["decision_time"].eq(stage)
                        & moment_truth["variable"].eq(variable),
                        "truth",
                    ].iloc[0]
                    moment_rows.append(
                        {
                            "positivity": positivity,
                            "replication": replication,
                            "g_panel": g_panel,
                            "delta": delta,
                            "decision_time": stage,
                            "variable": variable,
                            "estimate": estimate,
                            "truth": truth_value,
                            "error": estimate - truth_value,
                        }
                    )

    q_panels = fixed_q_panels()
    if list(q_panels) != list(fixed_config["q_panels"]):
        raise AssertionError("Q panel order differs from frozen config")
    clusters = data["id"].to_numpy()
    y = data["Y"].to_numpy(dtype=float)
    contribution: dict[tuple[str, str, str, float], np.ndarray] = {}
    q_mse: dict[tuple[str, float], float] = {}
    for q_panel, feature_map in q_panels.items():
        components = crossfit_q_components(
            data,
            feature_map,
            assignments,
            dgp_config,
            policy,
            deltas,
            seed + 131,
        )
        for delta in deltas:
            q_mse[(q_panel, delta)] = float(
                components[delta]["q_squared_error"].mean()
            )
            contribution[("gcomp", "not_applicable", q_panel, delta)] = components[
                delta
            ]["integrated"][:, 0]
            for g_panel in g_panels:
                pseudo = y.copy()
                for stage in reversed(range(3)):
                    pseudo = components[delta]["integrated"][:, stage] + ratios[
                        (g_panel, delta)
                    ][:, stage] * (pseudo - components[delta]["qobs"][:, stage])
                contribution[("sdr", g_panel, q_panel, delta)] = pseudo
    for g_panel in g_panels:
        for delta in deltas:
            terminal_weight = ratios[(g_panel, delta)].prod(axis=1)
            contribution[("ipw_ht", g_panel, "not_applicable", delta)] = (
                terminal_weight * y
            )

    estimate_rows: list[dict[str, object]] = []
    for (estimator, g_panel, q_panel, delta), values in contribution.items():
        result = mean_estimate(values, clusters)
        estimate_rows.append(
            {
                "positivity": positivity,
                "replication": replication,
                "target": f"psi_fixed_delta_{delta:g}",
                "delta": delta,
                "estimator": estimator,
                "g_panel": g_panel,
                "q_panel": q_panel,
                **result,
                "q_working_mse": q_mse.get((q_panel, delta), np.nan),
            }
        )
    low, high = min(deltas), max(deltas)
    keys_without_delta = sorted(
        {(key[0], key[1], key[2]) for key in contribution}
    )
    for estimator, g_panel, q_panel in keys_without_delta:
        high_values = contribution[(estimator, g_panel, q_panel, high)]
        low_values = contribution[(estimator, g_panel, q_panel, low)]
        difference = high_values - low_values
        result = mean_estimate(difference, clusters)
        estimate_rows.append(
            {
                "positivity": positivity,
                "replication": replication,
                "target": "fixed_delta_2_minus_delta_0.5",
                "delta": np.nan,
                "estimator": estimator,
                "g_panel": g_panel,
                "q_panel": q_panel,
                **result,
                "q_working_mse": (
                    (q_mse[(q_panel, high)] + q_mse[(q_panel, low)]) / 2
                    if q_panel != "not_applicable"
                    else np.nan
                ),
            }
        )
    return estimate_rows, weight_rows, g_diagnostics, moment_rows, role_rows + role_metric_rows


def summarize_estimates(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    truth_map = truth.set_index("target")["truth"]
    data = estimates.copy()
    data["truth"] = data["target"].map(truth_map)
    data["covered"] = data["ci_lower"].le(data["truth"]) & data["ci_upper"].ge(
        data["truth"]
    )
    data["squared_error"] = np.square(data["estimate"] - data["truth"])
    return (
        data.groupby(
            ["positivity", "target", "estimator", "g_panel", "q_panel"],
            as_index=False,
        )
        .agg(
            truth=("truth", "first"),
            mean_estimate=("estimate", "mean"),
            bias=("estimate", lambda x: float(x.mean() - data.loc[x.index, "truth"].iloc[0])),
            empirical_sd=("estimate", "std"),
            rmse=("squared_error", lambda x: float(np.sqrt(x.mean()))),
            mean_se=("se", "mean"),
            coverage_95=("covered", "mean"),
            mean_q_working_mse=("q_working_mse", "mean"),
            replications=("estimate", "size"),
        )
    )


def summarize_weights(weights: pd.DataFrame) -> pd.DataFrame:
    return (
        weights.groupby(["positivity", "g_panel", "delta"], as_index=False)
        .agg(
            mean_ess_fraction=("ess_fraction", "mean"),
            minimum_ess_fraction=("ess_fraction", "min"),
            median_maximum_weight=("maximum", "median"),
            maximum_weight=("maximum", "max"),
            mean_top_1pct_weight_share=("top_1pct_weight_share", "mean"),
            replications=("replication", "size"),
        )
    )


def build_gate(
    estimates: pd.DataFrame,
    weights: pd.DataFrame,
    role_metrics: pd.DataFrame,
    config: dict[str, object],
) -> dict[str, object]:
    main = estimates.loc[
        estimates["target"].eq("fixed_delta_2_minus_delta_0.5")
        & estimates["estimator"].eq("sdr")
    ]
    true_reference = main.loc[
        main["g_panel"].eq("true_full_g") & main["q_panel"].eq("oracle_q")
    ]
    learned = main.loc[
        main["g_panel"].isin(["learned_forced", "learned_abstain"])
        & main["q_panel"].eq("oracle_q")
    ]
    bias_threshold = float(config["gates"]["maximum_sdr_absolute_bias"])
    reference_pass = bool(true_reference["bias"].abs().le(bias_threshold).all())
    learned_pass = bool(learned["bias"].abs().le(bias_threshold).all())
    ess_rows: list[dict[str, object]] = []
    ess_pass = True
    threshold = float(config["gates"]["minimum_learned_ess_improvement_vs_instrument"])
    for positivity in sorted(weights["positivity"].unique()):
        instrument = weights.loc[
            weights["positivity"].eq(positivity)
            & weights["g_panel"].eq("instrument_enriched"),
            "mean_ess_fraction",
        ].mean()
        for panel in ("learned_forced", "learned_abstain"):
            value = weights.loc[
                weights["positivity"].eq(positivity)
                & weights["g_panel"].eq(panel),
                "mean_ess_fraction",
            ].mean()
            improvement = float(value - instrument)
            passed = improvement >= threshold
            ess_pass = ess_pass and passed
            ess_rows.append(
                {
                    "positivity": positivity,
                    "panel": panel,
                    "mean_ess_improvement_vs_instrument": improvement,
                    "pass": passed,
                }
            )
    history_pass = bool(
        role_metrics["history_only_violations"].le(
            float(config["gates"]["maximum_history_only_violations"])
        ).all()
    )
    robustness_rows: list[dict[str, object]] = []
    robustness_pass = True
    for positivity in sorted(main["positivity"].unique()):
        subset = main.loc[main["positivity"].eq(positivity)]
        both = subset.loc[
            subset["g_panel"].eq("confounder_omitted")
            & subset["q_panel"].eq("confounder_omitted_q"),
            "rmse",
        ].iloc[0]
        single = [
            subset.loc[
                subset["g_panel"].eq("true_full_g")
                & subset["q_panel"].eq("confounder_omitted_q"),
                "rmse",
            ].iloc[0],
            subset.loc[
                subset["g_panel"].eq("confounder_omitted")
                & subset["q_panel"].eq("oracle_q"),
                "rmse",
            ].iloc[0],
        ]
        passed = bool(both > min(single))
        robustness_pass = robustness_pass and passed
        robustness_rows.append(
            {
                "positivity": positivity,
                "both_wrong_rmse": float(both),
                "best_single_component_rmse": float(min(single)),
                "pass": passed,
            }
        )
    return {
        "true_full_g_sdr_bias_gate_pass": reference_pass,
        "learned_sdr_bias_gate_pass": learned_pass,
        "learned_ess_gate_pass": bool(ess_pass),
        "history_only_gate_pass": history_pass,
        "robustness_separation_gate_pass": bool(robustness_pass),
        "all_fixed_target_gates_pass": bool(
            reference_pass and learned_pass and ess_pass and history_pass and robustness_pass
        ),
        "ess_comparisons": ess_rows,
        "robustness_comparisons": robustness_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/fixed_target_propensity_benchmark.json"
    )
    parser.add_argument("--replications", type=int)
    parser.add_argument("--benchmark-n", type=int)
    parser.add_argument("--discovery-n", type=int)
    parser.add_argument("--bootstraps", type=int)
    parser.add_argument("--truth-n", type=int)
    parser.add_argument(
        "--output-root", default="results/simulation/fixed_target_propensity_v1"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    fixed_config = load_json(args.config)
    dgp_config = load_json(fixed_config["known_graph_config"])
    role_config = load_json(fixed_config["dynamic_role_config"])
    if args.bootstraps is not None:
        role_config["role_bootstraps"] = args.bootstraps
    replications = args.replications or int(dgp_config["benchmark_replications"])
    benchmark_n = args.benchmark_n or int(dgp_config["benchmark_n"])
    discovery_n = args.discovery_n or int(role_config["discovery_n"])
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    truth, moment_truth = compute_truth(
        dgp_config,
        fixed_config,
        args.truth_n or int(fixed_config["truth_monte_carlo_n"]),
        output_root,
    )

    estimate_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    g_rows: list[dict[str, object]] = []
    moment_rows: list[dict[str, object]] = []
    role_assignment_rows: list[dict[str, object]] = []
    role_metric_rows: list[dict[str, object]] = []
    for strength_index, (positivity, strength) in enumerate(
        dgp_config["positivity_strengths"].items()
    ):
        for replication in range(replications):
            seed = int(dgp_config["random_seed"]) + 100000 * strength_index + 100 * replication
            data = simulate_longitudinal_dgp(
                benchmark_n, seed, dgp_config, float(strength), intervention="observational"
            )
            discovery = simulate_longitudinal_dgp(
                discovery_n,
                seed + int(role_config["discovery_seed_offset"]),
                dgp_config,
                float(strength),
                intervention="observational",
            )
            estimates, weights, diagnostics, moments, roles = one_replication(
                data,
                discovery,
                positivity,
                replication,
                seed,
                dgp_config,
                fixed_config,
                role_config,
                moment_truth,
            )
            estimate_rows.extend(estimates)
            weight_rows.extend(weights)
            g_rows.extend(diagnostics)
            moment_rows.extend(moments)
            for row in roles:
                if "macro_f1" in row:
                    role_metric_rows.append(row)
                else:
                    role_assignment_rows.append(row)
            if (replication + 1) % 10 == 0 or replication == 0:
                print(
                    f"positivity={positivity} completed {replication + 1}/{replications}",
                    flush=True,
                )

    estimates = pd.DataFrame(estimate_rows)
    weights = pd.DataFrame(weight_rows)
    g_diagnostics = pd.DataFrame(g_rows)
    moments = pd.DataFrame(moment_rows)
    role_assignments = pd.DataFrame(role_assignment_rows)
    role_metrics = pd.DataFrame(role_metric_rows)
    estimator_summary = summarize_estimates(estimates, truth)
    weight_summary = summarize_weights(weights)
    gate = build_gate(estimator_summary, weight_summary, role_metrics, fixed_config)

    estimates.to_csv(output_root / "replicate_estimates.csv", index=False)
    estimator_summary.to_csv(output_root / "estimator_performance_summary.csv", index=False)
    weights.to_csv(output_root / "weight_diagnostics_by_replication.csv", index=False)
    weight_summary.to_csv(output_root / "weight_diagnostics_summary.csv", index=False)
    g_diagnostics.to_csv(output_root / "propensity_diagnostics.csv", index=False)
    moments.to_csv(output_root / "weighted_moment_diagnostics.csv", index=False)
    role_assignments.to_csv(output_root / "learned_role_assignments.csv", index=False)
    role_metrics.to_csv(output_root / "role_recovery_by_replication.csv", index=False)
    (output_root / "fixed_target_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config": fixed_config,
        "effective_replications": replications,
        "effective_benchmark_n": benchmark_n,
        "effective_discovery_n": discovery_n,
        "effective_role_bootstraps": int(role_config["role_bootstraps"]),
        "target_invariant_to_g_panel": True,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(truth.to_string(index=False))
    print(weight_summary.to_string(index=False))
    print(
        estimator_summary.loc[
            estimator_summary["target"].eq("fixed_delta_2_minus_delta_0.5")
            & estimator_summary["estimator"].eq("sdr")
        ].to_string(index=False)
    )
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
