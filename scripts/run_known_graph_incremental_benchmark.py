#!/usr/bin/env python3
"""Known-truth validation of incremental IPW, g-computation, and SDR."""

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
from sklearn.model_selection import KFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.estimation.incremental_longitudinal import (
    cluster_influence_se,
    effective_sample_size,
    hajek_estimate,
    incremental_density_ratio,
    incremental_probability,
    mean_estimate,
)
from src.simulation.known_graph_dgp import (
    ordered_observed_columns,
    role_informed_q_features,
    simulate_longitudinal_dgp,
)


def load_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_truth(
    config: dict[str, object], truth_n: int, output_root: Path
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    seed = int(config["random_seed"]) + 900000
    for strength_index, (label, strength) in enumerate(
        config["positivity_strengths"].items()
    ):
        for delta_index, delta in enumerate(config["incremental_deltas"]):
            data = simulate_longitudinal_dgp(
                truth_n,
                seed + 1000 * strength_index + delta_index,
                config,
                float(strength),
                intervention="incremental",
                delta=float(delta),
                sample_outcome=False,
            )
            probability = data["outcome_probability"].to_numpy()
            rows.append(
                {
                    "positivity": label,
                    "target": f"psi_delta_{float(delta):g}",
                    "intervention": "incremental",
                    "delta": float(delta),
                    "truth": float(probability.mean()),
                    "mc_se": float(probability.std() / np.sqrt(truth_n)),
                    "n": truth_n,
                }
            )
            del data
        for static_index, intervention in enumerate(("never", "always")):
            data = simulate_longitudinal_dgp(
                truth_n,
                seed + 1000 * strength_index + 100 + static_index,
                config,
                float(strength),
                intervention=intervention,
                sample_outcome=False,
            )
            probability = data["outcome_probability"].to_numpy()
            rows.append(
                {
                    "positivity": label,
                    "target": f"psi_{intervention}",
                    "intervention": intervention,
                    "delta": np.nan,
                    "truth": float(probability.mean()),
                    "mc_se": float(probability.std() / np.sqrt(truth_n)),
                    "n": truth_n,
                }
            )
            del data
    truth = pd.DataFrame(rows)
    contrasts: list[dict[str, object]] = []
    for label, group in truth.groupby("positivity"):
        high = group.loc[group["target"].eq("psi_delta_2"), "truth"].iloc[0]
        low = group.loc[group["target"].eq("psi_delta_0.5"), "truth"].iloc[0]
        contrasts.append(
            {
                "positivity": label,
                "target": "delta_2_minus_delta_0.5",
                "intervention": "incremental_contrast",
                "delta": np.nan,
                "truth": high - low,
                "mc_se": np.nan,
                "n": truth_n,
            }
        )
    truth = pd.concat([truth, pd.DataFrame(contrasts)], ignore_index=True)
    output_root.mkdir(parents=True, exist_ok=True)
    truth.to_csv(output_root / "known_graph_truth.csv", index=False)
    return truth


def fit_q(
    train_x: pd.DataFrame,
    train_action: np.ndarray,
    train_target: np.ndarray,
    valid_x: pd.DataFrame,
    valid_action: np.ndarray,
    config: dict[str, object],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    design = train_x.copy()
    design["A_current"] = train_action
    model = lgb.LGBMRegressor(
        objective="regression_l2",
        n_estimators=int(config["q_n_estimators"]),
        learning_rate=float(config["q_learning_rate"]),
        num_leaves=15,
        min_child_samples=80,
        max_bin=31,
        force_col_wise=True,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(design, train_target)

    def predict(x: pd.DataFrame, action: np.ndarray) -> dict[str, np.ndarray]:
        design0 = x.copy()
        design0["A_current"] = 0
        design1 = x.copy()
        design1["A_current"] = 1
        q0 = model.predict(design0)
        q1 = model.predict(design1)
        return {"q0": q0, "q1": q1, "qobs": np.where(action == 1, q1, q0)}

    return predict(train_x, train_action), predict(valid_x, valid_action)


def crossfit_oracle_g(
    data: pd.DataFrame,
    config: dict[str, object],
    seed: int,
    q_feature_map: dict[int, list[str]] | None = None,
) -> dict[float, dict[str, np.ndarray]]:
    n = len(data)
    folds = int(config["crossfit_folds"])
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    assignments = np.full(n, -1, dtype=np.int8)
    for fold, (_, valid) in enumerate(splitter.split(data)):
        assignments[valid] = fold
    feature_map = q_feature_map or role_informed_q_features()
    stages = list(range(int(config["stages"])))
    deltas = [float(value) for value in config["incremental_deltas"]]
    output = {
        delta: {
            "gcomp": np.full(n, np.nan),
            "sdr": np.full(n, np.nan),
            "q_squared_error": np.full((n, int(config["stages"])), np.nan),
        }
        for delta in deltas
    }
    y = data["Y"].to_numpy(dtype=float)
    for fold in range(folds):
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        for delta in deltas:
            pseudo_train = y[train].copy()
            pseudo_valid_gcomp = y[valid].copy()
            pseudo_valid_sdr = y[valid].copy()
            for stage in reversed(stages):
                features = feature_map[stage]
                action_train = data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
                action_valid = data.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
                prediction_train, prediction_valid = fit_q(
                    data.iloc[train][features],
                    action_train,
                    pseudo_train,
                    data.iloc[valid][features],
                    action_valid,
                    config,
                    seed + 1000 * fold + 100 * int(round(delta * 10)) + stage,
                )
                g_train = data.iloc[train][f"g{stage}"].to_numpy()
                g_valid = data.iloc[valid][f"g{stage}"].to_numpy()
                q_train = incremental_probability(g_train, delta)
                q_valid = incremental_probability(g_valid, delta)
                integrated_train = (
                    (1 - q_train) * prediction_train["q0"]
                    + q_train * prediction_train["q1"]
                )
                integrated_valid = (
                    (1 - q_valid) * prediction_valid["q0"]
                    + q_valid * prediction_valid["q1"]
                )
                ratio_valid = incremental_density_ratio(action_valid, g_valid, delta)
                output[delta]["q_squared_error"][valid, stage] = np.square(
                    pseudo_valid_sdr - prediction_valid["qobs"]
                )
                pseudo_valid_sdr = integrated_valid + ratio_valid * (
                    pseudo_valid_sdr - prediction_valid["qobs"]
                )
                pseudo_train = np.clip(integrated_train, 0.0, 1.0)
                pseudo_valid_gcomp = np.clip(integrated_valid, 0.0, 1.0)
            output[delta]["gcomp"][valid] = pseudo_valid_gcomp
            output[delta]["sdr"][valid] = pseudo_valid_sdr
    for delta in deltas:
        action = data[[f"A{stage}" for stage in stages]].to_numpy(dtype=int)
        propensity = data[[f"g{stage}" for stage in stages]].to_numpy(dtype=float)
        ratios = incremental_density_ratio(action, propensity, delta)
        terminal_weight = ratios.prod(axis=1)
        output[delta]["ipw_ht"] = terminal_weight * y
        output[delta]["weight"] = terminal_weight
        hajek, influence = hajek_estimate(y, terminal_weight, data["id"].to_numpy())
        output[delta]["ipw_hajek_influence"] = influence
        output[delta]["ipw_hajek_estimate"] = np.full(n, hajek["estimate"])
        for method in ("gcomp", "sdr"):
            if np.isnan(output[delta][method]).any():
                raise AssertionError(f"cross-fitting left missing {method} values")
        if np.isnan(output[delta]["q_squared_error"]).any():
            raise AssertionError("cross-fitting left missing Q diagnostic values")
    return output


def deterministic_support(data: pd.DataFrame, stages: int) -> list[dict[str, object]]:
    actions = data[[f"A{stage}" for stage in range(stages)]].to_numpy(dtype=int)
    propensity = data[[f"g{stage}" for stage in range(stages)]].to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    for regime, target in (("always", 1), ("never", 0)):
        adherence = (actions == target).all(axis=1)
        observed_probability = np.where(actions == 1, propensity, 1 - propensity)
        weight = np.where(adherence, 1.0 / observed_probability.prod(axis=1), 0.0)
        positive = weight[weight > 0]
        rows.append(
            {
                "regime": regime,
                "adherence_fraction": float(adherence.mean()),
                "adherent_n": int(adherence.sum()),
                "ess": effective_sample_size(weight),
                "ess_fraction": effective_sample_size(weight) / len(weight),
                "positive_weight_p99": float(np.quantile(positive, 0.99)),
                "maximum": float(weight.max()),
            }
        )
    return rows


def one_replication(
    data: pd.DataFrame,
    config: dict[str, object],
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    output = crossfit_oracle_g(data, config, seed)
    clusters = data["id"].to_numpy()
    rows: list[dict[str, object]] = []
    delta_contributions: dict[tuple[str, float], np.ndarray] = {}
    for delta, estimates in output.items():
        for estimator in ("ipw_ht", "gcomp", "sdr"):
            values = estimates[estimator]
            result = mean_estimate(values, clusters)
            rows.append(
                {
                    "target": f"psi_delta_{delta:g}",
                    "estimator": estimator,
                    "estimate": result["estimate"],
                    "se": result["se"],
                    "ci_lower": result["ci_lower"],
                    "ci_upper": result["ci_upper"],
                    "ess_fraction": effective_sample_size(estimates["weight"]) / len(data),
                }
            )
            delta_contributions[(estimator, delta)] = values - values.mean()
        hajek_estimate_value = float(estimates["ipw_hajek_estimate"][0])
        hajek_influence = estimates["ipw_hajek_influence"]
        hajek_se = cluster_influence_se(hajek_influence, clusters)
        rows.append(
            {
                "target": f"psi_delta_{delta:g}",
                "estimator": "ipw_hajek",
                "estimate": hajek_estimate_value,
                "se": hajek_se,
                "ci_lower": hajek_estimate_value - 1.959963984540054 * hajek_se,
                "ci_upper": hajek_estimate_value + 1.959963984540054 * hajek_se,
                "ess_fraction": effective_sample_size(estimates["weight"]) / len(data),
            }
        )
        delta_contributions[("ipw_hajek", delta)] = hajek_influence
    low, high = min(output), max(output)
    for estimator in ("ipw_ht", "ipw_hajek", "gcomp", "sdr"):
        high_row = next(
            row
            for row in rows
            if row["target"] == f"psi_delta_{high:g}" and row["estimator"] == estimator
        )
        low_row = next(
            row
            for row in rows
            if row["target"] == f"psi_delta_{low:g}" and row["estimator"] == estimator
        )
        influence = (
            delta_contributions[(estimator, high)]
            - delta_contributions[(estimator, low)]
        )
        se = cluster_influence_se(influence, clusters)
        estimate = high_row["estimate"] - low_row["estimate"]
        rows.append(
            {
                "target": "delta_2_minus_delta_0.5",
                "estimator": estimator,
                "estimate": estimate,
                "se": se,
                "ci_lower": estimate - 1.959963984540054 * se,
                "ci_upper": estimate + 1.959963984540054 * se,
                "ess_fraction": min(high_row["ess_fraction"], low_row["ess_fraction"]),
            }
        )
    return rows, deterministic_support(data, int(config["stages"]))


def summarize_replications(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    truth_map = truth.set_index(["positivity", "target"])["truth"]
    estimates["truth"] = [
        truth_map.loc[(row.positivity, row.target)] for row in estimates.itertuples()
    ]
    estimates["covered"] = (
        estimates["ci_lower"].le(estimates["truth"])
        & estimates["ci_upper"].ge(estimates["truth"])
    )
    estimates["squared_error"] = np.square(estimates["estimate"] - estimates["truth"])
    return (
        estimates.groupby(["positivity", "target", "estimator"], as_index=False)
        .agg(
            truth=("truth", "first"),
            mean_estimate=("estimate", "mean"),
            bias=("estimate", lambda values: float(values.mean() - estimates.loc[values.index, "truth"].iloc[0])),
            empirical_sd=("estimate", "std"),
            rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
            mean_se=("se", "mean"),
            coverage_95=("covered", "mean"),
            mean_ess_fraction=("ess_fraction", "mean"),
            replications=("estimate", "size"),
        )
    )


def write_role_truth(path: Path) -> None:
    rows: list[dict[str, object]] = []
    for stage in range(3):
        required = ["C"] + [f"L{index}" for index in range(stage + 1)]
        history = [f"A{index}" for index in range(stage)]
        precision = ["S"]
        excluded = [f"Z{index}" for index in range(stage + 1)] + [
            f"K{index}" for index in range(1, stage + 1)
        ]
        for variable in required:
            rows.append({"decision_time": stage, "variable": variable, "role": "C"})
        for variable in history:
            rows.append(
                {"decision_time": stage, "variable": variable, "role": "treatment_history"}
            )
        for variable in precision:
            rows.append({"decision_time": stage, "variable": variable, "role": "S"})
        for variable in excluded:
            rows.append({"decision_time": stage, "variable": variable, "role": "E"})
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/known_graph_dgp.json")
    parser.add_argument("--truth-n", type=int)
    parser.add_argument("--replications", type=int)
    parser.add_argument("--benchmark-n", type=int)
    parser.add_argument("--output-root", default="results/simulation/known_graph_v1")
    parser.add_argument("--data-root", default="data/derived/simulation/known_graph_v1")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load_config(Path(args.config))
    truth_n = args.truth_n or int(config["truth_monte_carlo_n"])
    replications = args.replications or int(config["benchmark_replications"])
    benchmark_n = args.benchmark_n or int(config["benchmark_n"])
    output_root = Path(args.output_root)
    data_root = Path(args.data_root)
    output_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    truth = compute_truth(config, truth_n, output_root)

    standard_strength = float(config["positivity_strengths"]["standard"])
    ltmle_data = simulate_longitudinal_dgp(
        10000,
        int(config["random_seed"]) + 800000,
        config,
        standard_strength,
        intervention="observational",
    )
    ltmle_data[ordered_observed_columns()].to_csv(
        data_root / "ltmle_validation_observed.csv", index=False
    )
    write_role_truth(output_root / "oracle_roles.csv")

    estimate_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    for strength_index, (label, strength) in enumerate(
        config["positivity_strengths"].items()
    ):
        for replication in range(replications):
            seed = (
                int(config["random_seed"])
                + 100000 * strength_index
                + 100 * replication
            )
            data = simulate_longitudinal_dgp(
                benchmark_n,
                seed,
                config,
                float(strength),
                intervention="observational",
            )
            estimates, support = one_replication(data, config, seed + 77)
            for row in estimates:
                estimate_rows.append(
                    {"positivity": label, "replication": replication, **row}
                )
            for row in support:
                support_rows.append(
                    {"positivity": label, "replication": replication, **row}
                )
            if (replication + 1) % 10 == 0 or replication == 0:
                print(
                    f"positivity={label} completed {replication + 1}/{replications}",
                    flush=True,
                )
    estimates = pd.DataFrame(estimate_rows)
    support = pd.DataFrame(support_rows)
    summary = summarize_replications(estimates, truth)
    estimates.to_csv(output_root / "replicate_estimates.csv", index=False)
    support.to_csv(output_root / "deterministic_support_by_replication.csv", index=False)
    support_summary = (
        support.groupby(["positivity", "regime"], as_index=False)
        .agg(
            mean_adherence_fraction=("adherence_fraction", "mean"),
            minimum_adherent_n=("adherent_n", "min"),
            mean_ess_fraction=("ess_fraction", "mean"),
            minimum_ess_fraction=("ess_fraction", "min"),
            median_maximum_weight=("maximum", "median"),
            maximum_weight=("maximum", "max"),
        )
    )
    support_summary.to_csv(output_root / "deterministic_support_summary.csv", index=False)
    summary.to_csv(output_root / "estimator_performance_summary.csv", index=False)
    validation = summary.loc[summary["estimator"].isin(["ipw_ht", "sdr"])]
    gate = {
        "absolute_bias_threshold": 0.01,
        "max_oracle_ipw_sdr_absolute_bias": float(validation["bias"].abs().max()),
        "all_oracle_ipw_sdr_bias_pass": bool(validation["bias"].abs().le(0.01).all()),
        "replications": replications,
        "benchmark_n": benchmark_n,
    }
    (output_root / "estimator_validation_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config": config,
        "effective_truth_n": truth_n,
        "effective_replications": replications,
        "effective_benchmark_n": benchmark_n,
        "q_panel": role_informed_q_features(),
        "treatment_mechanism": "oracle true g",
        "ltmle_validation_data": str(data_root / "ltmle_validation_observed.csv"),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(truth.to_string(index=False))
    print(summary.to_string(index=False))
    print(support_summary.to_string(index=False))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
