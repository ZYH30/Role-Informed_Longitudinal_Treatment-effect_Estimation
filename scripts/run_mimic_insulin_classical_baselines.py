#!/usr/bin/env python3
"""Cross-fitted classical estimators for the frozen 6h/24h insulin estimand.

The primary outcome is pragmatic documented harm. ICU exit is represented by a
variable-length trajectory: a patient contributes treatment nodes only while in
the ICU, but every landmark entrant remains in the outcome target population.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_insulin_positivity import encode_features, feature_panels
from src.estimation.incremental_longitudinal import (
    NORMAL_975,
    cluster_influence_se,
    hajek_estimate,
    incremental_density_ratio,
    incremental_probability,
    mean_estimate,
    summarize_weight,
)


BASE_COLUMNS = [
    "row_id",
    "subject_id",
    "stay_id",
    "intime",
    "outtime",
    "deathtime",
    "decision_index",
    "decision_hour",
    "a_insulin_any",
    "y_next_glucose_n",
    "y_next_glucose_min",
]

TEMPORAL_CONTEXT = ["anchor_year_group", "first_careunit", "admission_type"]
TEMPORAL_CONTEXT_CATEGORICAL = [
    "gender",
    "anchor_year_group",
    "first_careunit",
    "admission_type",
]

FORBIDDEN_EXACT = {
    "outtime",
    "deathtime",
    "los",
    "los_hours",
    "hours_until_icu_exit",
    "full_action_interval_observed",
    "hospital_expire_flag",
    "icu_death",
}
FORBIDDEN_PREFIXES = ("y_", "a_")


def load_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_feature_panel(name: str) -> tuple[list[str], list[str]]:
    panels = feature_panels()
    if name == "clinical_temporal":
        features = panels["clinical_core"]["features"] + TEMPORAL_CONTEXT
        categorical = TEMPORAL_CONTEXT_CATEGORICAL
    elif name in panels:
        features = panels[name]["features"]
        categorical = panels[name]["categorical"]
    else:
        raise KeyError(f"unknown feature panel: {name}")
    features = list(dict.fromkeys(features))
    forbidden = [
        column
        for column in features
        if column in FORBIDDEN_EXACT or column.startswith(FORBIDDEN_PREFIXES)
    ]
    if forbidden:
        raise AssertionError(f"future/action/outcome leakage in features: {forbidden}")
    if any(column not in features for column in categorical):
        raise AssertionError("categorical feature missing from feature panel")
    return features, categorical


def load_analysis_data(
    panel_path: Path,
    cohort: str,
    decision_indices: list[int],
    analysis_end_hour: int,
    features: list[str],
    action_column: str = "a_insulin_any",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    schema = pl.read_parquet_schema(panel_path)
    if not action_column.startswith("a_insulin_"):
        raise ValueError(f"unsupported action column: {action_column}")
    base_columns = [
        action_column if column == "a_insulin_any" else column
        for column in BASE_COLUMNS
    ]
    required = list(dict.fromkeys(base_columns + [cohort] + features))
    missing = sorted(set(required) - set(schema))
    if missing:
        raise KeyError(f"panel missing required fields: {missing}")
    frame = (
        pl.scan_parquet(panel_path)
        .filter(pl.col(cohort) & pl.col("decision_index").is_in(decision_indices))
        .select(required)
        .collect(engine="streaming")
        .to_pandas()
        .sort_values(["stay_id", "decision_index"])
        .reset_index(drop=True)
    )
    if action_column != "a_insulin_any":
        frame = frame.rename(columns={action_column: "a_insulin_any"})
    if frame.duplicated(["stay_id", "decision_index"]).any():
        raise AssertionError("duplicate stay/decision rows")
    first = frame.loc[frame["decision_index"].eq(decision_indices[0])].copy()
    if first["stay_id"].duplicated().any():
        raise AssertionError("duplicate landmark stays")
    if set(first["stay_id"]) != set(frame["stay_id"]):
        raise AssertionError("a trajectory lacks the landmark decision")
    observed_indices = frame.groupby("stay_id", sort=False)["decision_index"].apply(list)
    if not observed_indices.map(
        lambda values: values == decision_indices[: len(values)]
    ).all():
        raise AssertionError("decision rows are not consecutive before ICU exit")

    hypo = (
        frame.groupby("stay_id", sort=False)["y_next_glucose_min"].min().lt(54).fillna(False)
    )
    landmark = first["intime"] + pd.to_timedelta(first["decision_hour"], unit="h")
    followup_end = first["intime"] + pd.to_timedelta(analysis_end_hour, unit="h")
    death = (
        first["deathtime"].notna()
        & first["deathtime"].ge(landmark)
        & first["deathtime"].le(followup_end)
    )
    first["documented_hypoglycemia_lt54"] = first["stay_id"].map(hypo).astype(bool)
    first["recorded_death_by_end"] = death.astype(bool)
    first["primary_outcome"] = (
        first["documented_hypoglycemia_lt54"] | first["recorded_death_by_end"]
    ).astype(np.int8)
    decision_count = frame.groupby("stay_id").size()
    glucose_count = frame.groupby("stay_id")["y_next_glucose_n"].apply(
        lambda values: int((values.fillna(0) > 0).sum())
    )
    action_count = frame.groupby("stay_id")["a_insulin_any"].sum()
    first["n_observed_decisions"] = first["stay_id"].map(decision_count).astype(np.int8)
    first["n_glucose_observed_windows"] = first["stay_id"].map(glucose_count).astype(np.int8)
    first["n_actions"] = first["stay_id"].map(action_count).astype(np.int8)
    outcome_map = first.set_index("stay_id")["primary_outcome"]
    frame["primary_outcome"] = frame["stay_id"].map(outcome_map).astype(np.int8)
    return frame, first.reset_index(drop=True)


def assign_group_folds(entry: pd.DataFrame, folds: int, seed: int) -> pd.Series:
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignment = np.full(len(entry), -1, dtype=np.int8)
    dummy = np.zeros((len(entry), 1), dtype=float)
    for fold, (_, valid) in enumerate(
        splitter.split(dummy, entry["primary_outcome"], groups=entry["subject_id"])
    ):
        assignment[valid] = fold
    if (assignment < 0).any():
        raise AssertionError("fold assignment incomplete")
    audit = entry.assign(fold_id=assignment).groupby("subject_id")["fold_id"].nunique()
    if int(audit.max()) != 1:
        raise AssertionError("subject crosses folds")
    return pd.Series(assignment, index=entry["stay_id"], name="fold_id")


def lgbm_common(config: dict[str, object], seed: int) -> dict[str, object]:
    return {
        "learning_rate": float(config["learning_rate"]),
        "num_leaves": int(config["num_leaves"]),
        "min_child_samples": int(config["min_child_samples"]),
        "max_bin": int(config.get("max_bin", 255)),
        "force_col_wise": bool(config.get("force_col_wise", True)),
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": int(config["n_jobs"]),
        "verbosity": -1,
    }


def fit_treatment_models(
    frame: pd.DataFrame,
    encoded: pd.DataFrame,
    train_fold_mask: np.ndarray,
    valid_fold_mask: np.ndarray,
    decision_indices: list[int],
    categorical_indices: list[int],
    config: dict[str, object],
    fold: int,
) -> tuple[dict[int, pd.Series], dict[int, pd.Series], list[dict[str, object]]]:
    train_predictions: dict[int, pd.Series] = {}
    valid_predictions: dict[int, pd.Series] = {}
    diagnostics: list[dict[str, object]] = []
    for stage in decision_indices:
        node_started = time.perf_counter()
        train_index = frame.index[train_fold_mask & frame["decision_index"].eq(stage)]
        valid_index = frame.index[valid_fold_mask & frame["decision_index"].eq(stage)]
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=int(config["n_estimators_g"]),
            **lgbm_common(config, int(config["seed"]) + 100 * fold + stage),
        )
        model.fit(
            encoded.loc[train_index],
            frame.loc[train_index, "a_insulin_any"],
            categorical_feature=categorical_indices,
        )
        train_g = model.predict_proba(encoded.loc[train_index])[:, 1]
        valid_g = model.predict_proba(encoded.loc[valid_index])[:, 1]
        train_predictions[stage] = pd.Series(train_g, index=train_index)
        valid_predictions[stage] = pd.Series(valid_g, index=valid_index)
        y_valid = frame.loc[valid_index, "a_insulin_any"].to_numpy(dtype=int)
        clipped = np.clip(valid_g, 1e-8, 1 - 1e-8)
        diagnostics.append(
            {
                "fold": fold,
                "node": "treatment_g",
                "decision_index": stage,
                "decision_hour": int(frame.loc[valid_index, "decision_hour"].iloc[0]),
                "delta": np.nan,
                "n_train": len(train_index),
                "n_valid": len(valid_index),
                "auc": float(roc_auc_score(y_valid, valid_g)),
                "brier_or_mse": float(brier_score_loss(y_valid, valid_g)),
                "logloss": float(log_loss(y_valid, clipped)),
                "prediction_min": float(valid_g.min()),
                "prediction_max": float(valid_g.max()),
            }
        )
        del model
        print(
            f"fold={fold} g stage={stage} completed in "
            f"{time.perf_counter() - node_started:.1f}s",
            flush=True,
        )
    return train_predictions, valid_predictions, diagnostics


def fit_q_model(
    x_train: pd.DataFrame,
    action_train: np.ndarray,
    target_train: np.ndarray,
    x_valid: pd.DataFrame,
    action_valid: np.ndarray,
    categorical_indices: list[int],
    config: dict[str, object],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], lgb.LGBMRegressor]:
    train_design = x_train.copy()
    train_design["a_insulin_any"] = action_train
    model = lgb.LGBMRegressor(
        objective="regression_l2",
        n_estimators=int(config["n_estimators_q"]),
        **lgbm_common(config, seed),
    )
    model.fit(train_design, target_train, categorical_feature=categorical_indices)

    def potential_predictions(x: pd.DataFrame, action: np.ndarray) -> dict[str, np.ndarray]:
        design0 = x.copy()
        design0["a_insulin_any"] = 0
        design1 = x.copy()
        design1["a_insulin_any"] = 1
        q0 = model.predict(design0)
        q1 = model.predict(design1)
        return {
            "q0": q0,
            "q1": q1,
            "qobs": np.where(action == 1, q1, q0),
        }

    return (
        potential_predictions(x_train, action_train),
        potential_predictions(x_valid, action_valid),
        model,
    )


def update_recursion(
    pseudo: pd.Series,
    stay_ids: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    predictions: dict[str, np.ndarray],
    delta: float,
    method: str,
) -> tuple[pd.Series, np.ndarray]:
    target = pseudo.reindex(stay_ids).to_numpy(dtype=float)
    q_action = incremental_probability(propensity, delta)
    integrated = (1.0 - q_action) * predictions["q0"] + q_action * predictions["q1"]
    if method == "gcomp":
        updated = np.clip(integrated, 0.0, 1.0)
    elif method == "sdr":
        ratio = incremental_density_ratio(action, propensity, delta)
        updated = integrated + ratio * (target - predictions["qobs"])
    else:
        raise ValueError(f"unknown recursion method: {method}")
    output = pseudo.copy()
    output.loc[stay_ids] = updated
    return output, target


def run_fold_recursions(
    frame: pd.DataFrame,
    entry: pd.DataFrame,
    encoded: pd.DataFrame,
    fold: int,
    decision_indices: list[int],
    deltas: list[float],
    categorical_indices: list[int],
    config: dict[str, object],
    outcome_column: str,
) -> tuple[
    dict[float, dict[str, pd.Series]],
    pd.Series,
    list[dict[str, object]],
    list[dict[str, object]],
]:
    train_fold_mask = frame["fold_id"].ne(fold).to_numpy()
    valid_fold_mask = frame["fold_id"].eq(fold).to_numpy()
    train_g, valid_g, diagnostics = fit_treatment_models(
        frame,
        encoded,
        train_fold_mask,
        valid_fold_mask,
        decision_indices,
        categorical_indices,
        config,
        fold,
    )
    train_entry = entry.loc[entry["fold_id"].ne(fold)]
    valid_entry = entry.loc[entry["fold_id"].eq(fold)]
    outputs: dict[float, dict[str, pd.Series]] = {}
    q_diagnostics: list[dict[str, object]] = []

    valid_g_all = pd.concat(valid_g.values()).sort_index()
    for delta in deltas:
        pseudo_train_gcomp = train_entry.set_index("stay_id")[outcome_column].astype(float)
        pseudo_valid_gcomp = valid_entry.set_index("stay_id")[outcome_column].astype(float)
        pseudo_valid_sdr = pseudo_valid_gcomp.copy()
        for stage in reversed(decision_indices):
            node_started = time.perf_counter()
            train_index = frame.index[train_fold_mask & frame["decision_index"].eq(stage)]
            valid_index = frame.index[valid_fold_mask & frame["decision_index"].eq(stage)]
            train_stays = frame.loc[train_index, "stay_id"].to_numpy()
            valid_stays = frame.loc[valid_index, "stay_id"].to_numpy()
            action_train = frame.loc[train_index, "a_insulin_any"].to_numpy(dtype=int)
            action_valid = frame.loc[valid_index, "a_insulin_any"].to_numpy(dtype=int)
            target_train = pseudo_train_gcomp.reindex(train_stays).to_numpy(dtype=float)
            predictions_train, predictions_valid, model = fit_q_model(
                encoded.loc[train_index],
                action_train,
                target_train,
                encoded.loc[valid_index],
                action_valid,
                categorical_indices,
                config,
                int(config["seed"])
                + 1000 * fold
                + 100 * int(round(delta * 10))
                + stage,
            )
            pseudo_train_gcomp, _ = update_recursion(
                pseudo_train_gcomp,
                train_stays,
                action_train,
                train_g[stage].to_numpy(),
                predictions_train,
                delta,
                "gcomp",
            )
            pseudo_valid_sdr, _ = update_recursion(
                pseudo_valid_sdr,
                valid_stays,
                action_valid,
                valid_g[stage].to_numpy(),
                predictions_valid,
                delta,
                "sdr",
            )
            pseudo_valid_gcomp, target_valid = update_recursion(
                pseudo_valid_gcomp,
                valid_stays,
                action_valid,
                valid_g[stage].to_numpy(),
                predictions_valid,
                delta,
                "gcomp",
            )
            q_diagnostics.append(
                {
                    "fold": fold,
                    "node": "outcome_q_iterated",
                    "decision_index": stage,
                    "decision_hour": int(frame.loc[valid_index, "decision_hour"].iloc[0]),
                    "delta": delta,
                    "n_train": len(train_index),
                    "n_valid": len(valid_index),
                    "auc": np.nan,
                    "brier_or_mse": float(
                        mean_squared_error(target_valid, predictions_valid["qobs"])
                    ),
                    "logloss": np.nan,
                    "prediction_min": float(predictions_valid["qobs"].min()),
                    "prediction_max": float(predictions_valid["qobs"].max()),
                }
            )
            del model, predictions_train, predictions_valid
            gc.collect()
            print(
                f"fold={fold} q delta={delta:g} stage={stage} completed in "
                f"{time.perf_counter() - node_started:.1f}s",
                flush=True,
            )
        outputs[delta] = {
            "gcomp": pseudo_valid_gcomp,
            "sdr": pseudo_valid_sdr,
        }
    diagnostics.extend(q_diagnostics)
    return outputs, valid_g_all, diagnostics, q_diagnostics


def estimate_row(
    feature_panel: str,
    estimator: str,
    delta: float,
    values: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, object]:
    result = mean_estimate(values, clusters)
    return {
        "feature_panel": feature_panel,
        "estimator": estimator,
        "delta": delta,
        "n": len(values),
        "n_subjects": int(pd.Series(clusters).nunique()),
        "inference_status": (
            "descriptive_fixed_nuisance_only"
            if estimator == "gcomp"
            else "crossfit_working_cluster_influence"
        ),
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/classical_baselines.json")
    parser.add_argument("--feature-panel")
    parser.add_argument("--n-estimators-g", type=int)
    parser.add_argument("--n-estimators-q", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--action-column",
        choices=["a_insulin_any", "a_insulin_iv"],
        help="Observed binary action; internally aliased to the established estimator interface.",
    )
    parser.add_argument(
        "--outcome-column",
        choices=[
            "primary_outcome",
            "documented_hypoglycemia_lt54",
            "recorded_death_by_end",
        ],
        default="primary_outcome",
    )
    parser.add_argument("--output-root", default="results/classical_baselines")
    parser.add_argument(
        "--private-root", default="results/private/classical_baselines"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    config = load_config(Path(args.config))
    if args.n_estimators_g is not None:
        config["n_estimators_g"] = args.n_estimators_g
    if args.n_estimators_q is not None:
        config["n_estimators_q"] = args.n_estimators_q
    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    feature_panel = args.feature_panel or str(config["feature_panel"])
    outcome_column = args.outcome_column
    action_column = args.action_column or str(config.get("action_column", "a_insulin_any"))
    features, categorical = resolve_feature_panel(feature_panel)
    panel_path = Path(str(config["panel"]))
    decision_indices = [int(value) for value in config["decision_indices"]]
    deltas = [float(value) for value in config["deltas"]]
    frame, entry = load_analysis_data(
        panel_path,
        str(config["cohort"]),
        decision_indices,
        int(config["analysis_end_hour"]),
        features,
        action_column,
    )
    print(
        f"loaded {len(entry)} landmark stays and {len(frame)} at-risk rows in "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )
    fold_by_stay = assign_group_folds(entry, int(config["folds"]), int(config["seed"]))
    entry["fold_id"] = entry["stay_id"].map(fold_by_stay).astype(np.int8)
    frame["fold_id"] = frame["stay_id"].map(fold_by_stay).astype(np.int8)
    encoded = encode_features(frame, features, categorical)
    categorical_indices = [encoded.columns.get_loc(column) for column in categorical]
    print(
        f"encoded {len(features)} history-only features; starting cross-fitting",
        flush=True,
    )

    contribution = entry[
        [
            "stay_id",
            "subject_id",
            "fold_id",
            "primary_outcome",
            "documented_hypoglycemia_lt54",
            "recorded_death_by_end",
            "n_observed_decisions",
            "n_glucose_observed_windows",
            "n_actions",
        ]
    ].copy()
    all_g = pd.Series(np.nan, index=frame.index, dtype=float)
    nuisance_rows: list[dict[str, object]] = []
    fold_value_rows: list[dict[str, object]] = []
    recursion_by_delta = {
        delta: {
            "gcomp": pd.Series(np.nan, index=entry["stay_id"], dtype=float),
            "sdr": pd.Series(np.nan, index=entry["stay_id"], dtype=float),
        }
        for delta in deltas
    }
    for fold in range(int(config["folds"])):
        print(f"starting fold {fold + 1}/{int(config['folds'])}", flush=True)
        outputs, valid_g, diagnostics, _ = run_fold_recursions(
            frame,
            entry,
            encoded,
            fold,
            decision_indices,
            deltas,
            categorical_indices,
            config,
            outcome_column,
        )
        all_g.loc[valid_g.index] = valid_g
        nuisance_rows.extend(diagnostics)
        for delta in deltas:
            for method in ("gcomp", "sdr"):
                recursion_by_delta[delta][method].loc[outputs[delta][method].index] = outputs[
                    delta
                ][method]
                fold_value_rows.append(
                    {
                        "feature_panel": feature_panel,
                        "fold": fold,
                        "estimator": method,
                        "delta": delta,
                        "estimate": float(outputs[delta][method].mean()),
                        "n": len(outputs[delta][method]),
                    }
                )
        print(f"completed fold {fold + 1}/{int(config['folds'])}", flush=True)
    if all_g.isna().any():
        raise AssertionError("cross-fitted treatment propensities are incomplete")

    frame["crossfit_propensity"] = all_g
    entry_indexed = entry.set_index("stay_id")
    y = entry_indexed[outcome_column].to_numpy(dtype=float)
    clusters = entry_indexed["subject_id"].to_numpy()
    estimate_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    estimator_influence: dict[tuple[str, float], np.ndarray] = {}

    observed = mean_estimate(y, clusters)
    observed_row = {
        "feature_panel": feature_panel,
        "estimator": "observed_natural_risk",
        "delta": 1.0,
        "n": len(y),
        "n_subjects": int(pd.Series(clusters).nunique()),
        "inference_status": "clustered_binomial_descriptive",
        **observed,
    }
    estimate_rows.append(observed_row)

    for delta in deltas:
        frame[f"incremental_ratio_delta_{delta:g}"] = incremental_density_ratio(
            frame["a_insulin_any"].to_numpy(),
            frame["crossfit_propensity"].to_numpy(),
            delta,
        )
        terminal_weight = (
            frame.groupby("stay_id", sort=False)[f"incremental_ratio_delta_{delta:g}"]
            .prod()
            .reindex(entry_indexed.index)
            .to_numpy()
        )
        contribution[f"ipw_weight_delta_{delta:g}"] = contribution["stay_id"].map(
            pd.Series(terminal_weight, index=entry_indexed.index)
        )
        weight_rows.append(
            {
                "feature_panel": feature_panel,
                "delta": delta,
                **summarize_weight(terminal_weight),
            }
        )
        ht_values = terminal_weight * y
        estimate_rows.append(
            estimate_row(feature_panel, "incremental_ipw_ht", delta, ht_values, clusters)
        )
        estimator_influence[("incremental_ipw_ht", delta)] = (
            ht_values - ht_values.mean()
        )
        hajek, hajek_influence = hajek_estimate(y, terminal_weight, clusters)
        estimate_rows.append(
            {
                "feature_panel": feature_panel,
                "estimator": "incremental_ipw_hajek",
                "delta": delta,
                "n": len(y),
                "n_subjects": int(pd.Series(clusters).nunique()),
                "inference_status": "crossfit_working_cluster_influence",
                **hajek,
            }
        )
        estimator_influence[("incremental_ipw_hajek", delta)] = hajek_influence
        fold_values = entry_indexed.assign(weight=terminal_weight).groupby("fold_id")
        for fold, group in fold_values:
            fold_value_rows.extend(
                [
                    {
                        "feature_panel": feature_panel,
                        "fold": int(fold),
                        "estimator": "incremental_ipw_ht",
                        "delta": delta,
                        "estimate": float(np.mean(group["weight"] * group[outcome_column])),
                        "n": len(group),
                    },
                    {
                        "feature_panel": feature_panel,
                        "fold": int(fold),
                        "estimator": "incremental_ipw_hajek",
                        "delta": delta,
                        "estimate": float(
                            np.sum(group["weight"] * group[outcome_column])
                            / np.sum(group["weight"])
                        ),
                        "n": len(group),
                    },
                ]
            )
        for method in ("gcomp", "sdr"):
            values = recursion_by_delta[delta][method].reindex(entry_indexed.index).to_numpy()
            if np.isnan(values).any():
                raise AssertionError(f"missing {method} cross-fitted contribution")
            contribution[f"{method}_pseudo_delta_{delta:g}"] = contribution["stay_id"].map(
                pd.Series(values, index=entry_indexed.index)
            )
            estimate_rows.append(
                estimate_row(feature_panel, method, delta, values, clusters)
            )
            estimator_influence[(method, delta)] = values - values.mean()

    estimates = pd.DataFrame(estimate_rows)
    contrast_rows: list[dict[str, object]] = []
    low_delta, high_delta = min(deltas), max(deltas)
    for estimator in ("incremental_ipw_ht", "incremental_ipw_hajek", "gcomp", "sdr"):
        high = estimates.loc[
            estimates["estimator"].eq(estimator) & estimates["delta"].eq(high_delta),
            "estimate",
        ].iloc[0]
        low = estimates.loc[
            estimates["estimator"].eq(estimator) & estimates["delta"].eq(low_delta),
            "estimate",
        ].iloc[0]
        influence = (
            estimator_influence[(estimator, high_delta)]
            - estimator_influence[(estimator, low_delta)]
        )
        se = cluster_influence_se(influence, clusters)
        difference = float(high - low)
        contrast_rows.append(
            {
                "feature_panel": feature_panel,
                "estimator": estimator,
                "contrast": f"delta_{high_delta:g}_minus_delta_{low_delta:g}",
                "scale": "risk_difference",
                "inference_status": (
                    "descriptive_fixed_nuisance_only"
                    if estimator == "gcomp"
                    else "crossfit_working_cluster_influence"
                ),
                "estimate": difference,
                "se": se,
                "ci_lower": difference - NORMAL_975 * se,
                "ci_upper": difference + NORMAL_975 * se,
            }
        )
        if low > 0 and high > 0:
            log_influence = (
                estimator_influence[(estimator, high_delta)] / high
                - estimator_influence[(estimator, low_delta)] / low
            )
            log_se = cluster_influence_se(log_influence, clusters)
            ratio = float(high / low)
            contrast_rows.append(
                {
                    "feature_panel": feature_panel,
                    "estimator": estimator,
                    "contrast": f"delta_{high_delta:g}_vs_delta_{low_delta:g}",
                    "scale": "risk_ratio",
                    "inference_status": (
                        "descriptive_fixed_nuisance_only"
                        if estimator == "gcomp"
                        else "crossfit_working_cluster_influence"
                    ),
                    "estimate": ratio,
                    "se": log_se,
                    "ci_lower": float(np.exp(np.log(ratio) - NORMAL_975 * log_se)),
                    "ci_upper": float(np.exp(np.log(ratio) + NORMAL_975 * log_se)),
                }
            )
    contrasts = pd.DataFrame(contrast_rows)

    natural = estimates.loc[
        estimates["delta"].eq(1.0)
        & estimates["estimator"].isin(["incremental_ipw_ht", "gcomp", "sdr"])
    ].copy()
    natural["absolute_drift"] = (natural["estimate"] - y.mean()).abs()
    primary_differences = contrasts.loc[contrasts["scale"].eq("risk_difference")]
    gates = config["preliminary_gates"]
    min_ess = min(row["ess_fraction"] for row in weight_rows)
    treatment_diagnostics = pd.DataFrame(nuisance_rows)
    treatment_diagnostics = treatment_diagnostics.loc[
        treatment_diagnostics["node"].eq("treatment_g")
    ]
    max_treatment_logloss = float(treatment_diagnostics["logloss"].max())
    max_treatment_brier = float(treatment_diagnostics["brier_or_mse"].max())
    max_natural_drift = float(natural["absolute_drift"].max())
    estimator_range = float(
        primary_differences["estimate"].max() - primary_differences["estimate"].min()
    )
    exact_delta_one = estimates.loc[
        estimates["estimator"].eq("incremental_ipw_ht") & estimates["delta"].eq(1.0),
        "estimate",
    ].iloc[0]
    if abs(exact_delta_one - y.mean()) > 1e-12:
        raise AssertionError("delta=1 IPW does not reproduce the observed risk")
    gate_payload = {
        "feature_panel": feature_panel,
        "minimum_incremental_terminal_ess_fraction": min_ess,
        "maximum_treatment_crossfit_logloss": max_treatment_logloss,
        "maximum_treatment_crossfit_brier": max_treatment_brier,
        "maximum_natural_course_absolute_drift": max_natural_drift,
        "primary_contrast_estimator_range": estimator_range,
        "thresholds": gates,
        "checks": {
            "incremental_weight_ess": min_ess
            >= float(gates["minimum_incremental_terminal_ess_fraction"]),
            "treatment_logloss": max_treatment_logloss
            <= float(gates["maximum_treatment_crossfit_logloss"]),
            "treatment_brier": max_treatment_brier
            <= float(gates["maximum_treatment_crossfit_brier"]),
            "natural_course": max_natural_drift
            <= float(gates["maximum_natural_course_absolute_drift"]),
            "estimator_agreement": estimator_range
            <= float(gates["maximum_primary_contrast_estimator_range"]),
            "delta_one_ipw_exact": True,
        },
    }
    gate_payload["preliminary_phase_b_gate"] = (
        "pass" if all(gate_payload["checks"].values()) else "investigate_before_role_learning"
    )

    outcome_summary = {
        "analysis_outcome": outcome_column,
        "analysis_outcome_n": int(entry[outcome_column].sum()),
        "analysis_outcome_rate": float(entry[outcome_column].mean()),
        "n_stays": int(len(entry)),
        "n_subjects": int(entry["subject_id"].nunique()),
        "primary_outcome_n": int(entry["primary_outcome"].sum()),
        "primary_outcome_rate": float(entry["primary_outcome"].mean()),
        "documented_hypoglycemia_lt54_n": int(
            entry["documented_hypoglycemia_lt54"].sum()
        ),
        "documented_hypoglycemia_lt54_rate": float(
            entry["documented_hypoglycemia_lt54"].mean()
        ),
        "recorded_death_by_hour24_n": int(entry["recorded_death_by_end"].sum()),
        "recorded_death_by_hour24_rate": float(entry["recorded_death_by_end"].mean()),
        "decision_count_distribution": {
            str(int(key)): int(value)
            for key, value in entry["n_observed_decisions"].value_counts().sort_index().items()
        },
        "action_count_distribution": {
            str(int(key)): int(value)
            for key, value in entry["n_actions"].value_counts().sort_index().items()
        },
    }

    output_root = Path(args.output_root)
    private_root = Path(args.private_root)
    output_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    artifact_tag = (
        feature_panel
        if outcome_column == "primary_outcome"
        else f"{feature_panel}_{outcome_column}"
    )
    estimates["outcome"] = outcome_column
    contrasts["outcome"] = outcome_column
    estimates.to_csv(output_root / f"estimates_{artifact_tag}.csv", index=False)
    contrasts.to_csv(output_root / f"contrasts_{artifact_tag}.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(
        output_root / f"incremental_weight_diagnostics_{artifact_tag}.csv", index=False
    )
    pd.DataFrame(nuisance_rows).to_csv(
        output_root / f"nuisance_diagnostics_{artifact_tag}.csv", index=False
    )
    pd.DataFrame(fold_value_rows).to_csv(
        output_root / f"fold_estimates_{artifact_tag}.csv", index=False
    )
    contribution.to_parquet(
        private_root / f"crossfit_contributions_{artifact_tag}.parquet", index=False
    )
    (output_root / f"cohort_outcome_summary_{artifact_tag}.json").write_text(
        json.dumps(outcome_summary, indent=2), encoding="utf-8"
    )
    (output_root / f"preliminary_gate_{artifact_tag}.json").write_text(
        json.dumps(gate_payload, indent=2), encoding="utf-8"
    )
    manifest = {
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config": config,
        "feature_panel": feature_panel,
        "outcome": outcome_column,
        "action_column": action_column,
        "features": features,
        "categorical_features": categorical,
        "outcome_blind_feature_selection": True,
        "fold_unit": "subject_id",
        "icu_exit_handling": "absorbing variable-length trajectory",
        "sdr_algorithm": "cross-fitted longitudinal AIPW recursion using the iterated g-computation Q chain",
        "patient_level_outputs": str(
            private_root / f"crossfit_contributions_{artifact_tag}.parquet"
        ),
    }
    (output_root / f"run_manifest_{artifact_tag}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(outcome_summary, indent=2))
    print(estimates.to_string(index=False))
    print(contrasts.loc[contrasts["scale"].eq("risk_difference")].to_string(index=False))
    print(json.dumps(gate_payload, indent=2))


if __name__ == "__main__":
    main()
