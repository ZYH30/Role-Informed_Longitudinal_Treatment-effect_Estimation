#!/usr/bin/env python3
"""Hospital-grouped target-only incremental-effect analysis for eICU strict IV insulin."""

from __future__ import annotations

import argparse
import gc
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
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_insulin_positivity import encode_features
from scripts.run_mimic_insulin_classical_baselines import fit_q_model, lgbm_common
from src.estimation.incremental_longitudinal import (
    NORMAL_975,
    cluster_influence_se,
    hajek_estimate,
    incremental_density_ratio,
    incremental_probability,
    mean_estimate,
    summarize_weight,
)


KEY_COLUMNS = ["stay_key", "healthsystem_key", "patient_key", "hospital_key"]
STRUCTURE_COLUMNS = [
    "decision_index",
    "decision_hour",
    "a_iv_event",
    "prior_positive_state",
]
ESTIMATORS = ["incremental_ipw_ht", "incremental_ipw_hajek", "gcomp", "sdr"]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_analysis_data(
    config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_path = PROJECT_ROOT / str(config["panel"])
    if sha256_file(panel_path) != str(config["panel_sha256"]):
        raise AssertionError("panel hash mismatch")
    columns = list(
        dict.fromkeys(
            KEY_COLUMNS
            + STRUCTURE_COLUMNS
            + list(config["features"])
            + list(config["outcomes"])
        )
    )
    frame = pd.read_parquet(panel_path, columns=columns)
    if frame.duplicated(["stay_key", "decision_index"]).any():
        raise AssertionError("duplicate stay-stage rows")
    fold_map_path = PROJECT_ROOT / str(config["hospital_fold_map"])
    fold_map = pd.read_parquet(fold_map_path)
    if fold_map["hospital_key"].duplicated().any():
        raise AssertionError("duplicate hospital fold rows")
    frame = frame.merge(
        fold_map[["hospital_key", "component_key", "fold_id"]],
        on="hospital_key",
        how="left",
        validate="many_to_one",
    )
    if frame["fold_id"].isna().any():
        raise AssertionError("missing fold assignment")
    frame["fold_id"] = frame["fold_id"].astype(np.int8)
    frame["a_iv_event"] = frame["a_iv_event"].astype(np.int8)
    frame["prior_positive_state"] = frame["prior_positive_state"].astype(bool)
    for outcome in config["outcomes"]:
        frame[outcome] = frame[outcome].astype(np.int8)
    frame = frame.sort_values(["stay_key", "decision_index"]).reset_index(drop=True)
    entry = frame.loc[
        frame["decision_index"].eq(min(config["decision_indices"]))
    ].copy()
    if entry["stay_key"].duplicated().any():
        raise AssertionError("duplicate landmark stays")
    for key in ("hospital_key", "patient_key", "healthsystem_key"):
        if int(entry.groupby(key, observed=True)["fold_id"].nunique().max()) != 1:
            raise AssertionError(f"{key} crosses folds")
    return frame, entry, fold_map


def _classification_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=float)
    clipped = np.clip(prediction, 1e-8, 1.0 - 1e-8)
    return {
        "auc": float(roc_auc_score(y, prediction)) if len(np.unique(y)) == 2 else np.nan,
        "brier": float(brier_score_loss(y, prediction)),
        "logloss": float(log_loss(y, clipped, labels=[0, 1])),
        "calibration_gap": float(prediction.mean() - y.mean()),
        "observed_rate": float(y.mean()),
        "predicted_rate": float(prediction.mean()),
        "prediction_min": float(prediction.min()),
        "prediction_max": float(prediction.max()),
    }


def fit_propensity_models(
    frame: pd.DataFrame,
    encoded: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[
    dict[int, dict[str, dict[int, pd.Series]]],
    pd.Series,
    pd.Series,
    pd.DataFrame,
]:
    fold_payload: dict[int, dict[str, dict[int, pd.Series]]] = {}
    crossfit_state = pd.Series(np.nan, index=frame.index, dtype=float)
    crossfit_pooled = pd.Series(np.nan, index=frame.index, dtype=float)
    diagnostics: list[dict[str, Any]] = []
    categorical_indices = [
        encoded.columns.get_loc(column) for column in config["categorical_features"]
    ]
    for fold in range(int(config["folds"])):
        train_fold = frame["fold_id"].ne(fold)
        valid_fold = frame["fold_id"].eq(fold)
        fold_payload[fold] = {"train": {}, "valid": {}}
        for stage in config["decision_indices"]:
            stage = int(stage)
            stage_train = train_fold & frame["decision_index"].eq(stage)
            stage_valid = valid_fold & frame["decision_index"].eq(stage)
            pooled_model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=int(config["n_estimators_g"]),
                **lgbm_common(config, int(config["seed"]) + 10000 * fold + 100 * stage),
            )
            pooled_model.fit(
                encoded.loc[stage_train],
                frame.loc[stage_train, "a_iv_event"],
                categorical_feature=categorical_indices,
            )
            pooled_prediction = pooled_model.predict_proba(encoded.loc[stage_valid])[:, 1]
            crossfit_pooled.loc[frame.index[stage_valid]] = pooled_prediction
            y_pooled = frame.loc[stage_valid, "a_iv_event"].to_numpy(dtype=int)
            diagnostics.append(
                {
                    "model": "pooled",
                    "fold": fold,
                    "decision_index": stage,
                    "prior_positive_state": "all",
                    "n_train": int(stage_train.sum()),
                    "n_valid": int(stage_valid.sum()),
                    **_classification_metrics(y_pooled, pooled_prediction),
                }
            )
            for state in (False, True):
                state_train = stage_train & frame["prior_positive_state"].eq(state)
                state_valid = stage_valid & frame["prior_positive_state"].eq(state)
                y_train = frame.loc[state_train, "a_iv_event"].to_numpy(dtype=int)
                y_valid = frame.loc[state_valid, "a_iv_event"].to_numpy(dtype=int)
                if len(np.unique(y_train)) != 2 or len(np.unique(y_valid)) != 2:
                    raise AssertionError(
                        f"empty state/action cell fold={fold} stage={stage} state={state}"
                    )
                model = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=int(config["n_estimators_g"]),
                    **lgbm_common(
                        config,
                        int(config["seed"])
                        + 10000 * fold
                        + 100 * stage
                        + int(state),
                    ),
                )
                model.fit(
                    encoded.loc[state_train],
                    frame.loc[state_train, "a_iv_event"],
                    categorical_feature=categorical_indices,
                )
                train_prediction = model.predict_proba(encoded.loc[state_train])[:, 1]
                valid_prediction = model.predict_proba(encoded.loc[state_valid])[:, 1]
                crossfit_state.loc[frame.index[state_valid]] = valid_prediction
                diagnostics.append(
                    {
                        "model": "state_stratified",
                        "fold": fold,
                        "decision_index": stage,
                        "prior_positive_state": str(state).lower(),
                        "n_train": int(state_train.sum()),
                        "n_valid": int(state_valid.sum()),
                        **_classification_metrics(y_valid, valid_prediction),
                    }
                )
                train_series = fold_payload[fold]["train"].setdefault(
                    stage, pd.Series(dtype=float)
                )
                valid_series = fold_payload[fold]["valid"].setdefault(
                    stage, pd.Series(dtype=float)
                )
                fold_payload[fold]["train"][stage] = pd.concat(
                    [train_series, pd.Series(train_prediction, index=frame.index[state_train])]
                ).sort_index()
                fold_payload[fold]["valid"][stage] = pd.concat(
                    [valid_series, pd.Series(valid_prediction, index=frame.index[state_valid])]
                ).sort_index()
                pooled_state_prediction = pooled_prediction[
                    frame.loc[stage_valid, "prior_positive_state"].to_numpy() == state
                ]
                diagnostics.append(
                    {
                        "model": "pooled_state_slice",
                        "fold": fold,
                        "decision_index": stage,
                        "prior_positive_state": str(state).lower(),
                        "n_train": int(stage_train.sum()),
                        "n_valid": int(state_valid.sum()),
                        **_classification_metrics(y_valid, pooled_state_prediction),
                    }
                )
                del model
            del pooled_model
        print(f"propensity fold {fold + 1}/{config['folds']} complete", flush=True)
    if crossfit_state.isna().any() or crossfit_pooled.isna().any():
        raise AssertionError("cross-fitted propensity is incomplete")
    return fold_payload, crossfit_state, crossfit_pooled, pd.DataFrame(diagnostics)


def update_recursion(
    pseudo: pd.Series,
    stay_keys: np.ndarray,
    action: np.ndarray,
    propensity: np.ndarray,
    predictions: dict[str, np.ndarray],
    delta: float,
    method: str,
) -> tuple[pd.Series, np.ndarray]:
    target = pseudo.reindex(stay_keys).to_numpy(dtype=float)
    shifted = incremental_probability(propensity, delta)
    integrated = (1.0 - shifted) * predictions["q0"] + shifted * predictions["q1"]
    if method == "gcomp":
        updated = np.clip(integrated, 0.0, 1.0)
    elif method == "sdr":
        ratio = incremental_density_ratio(action, propensity, delta)
        updated = integrated + ratio * (target - predictions["qobs"])
    else:
        raise ValueError(f"unknown recursion method: {method}")
    output = pseudo.copy()
    output.loc[stay_keys] = updated
    return output, target


def run_fold_outcome_recursions(
    frame: pd.DataFrame,
    entry: pd.DataFrame,
    encoded: pd.DataFrame,
    fold: int,
    outcome: str,
    propensity: dict[str, dict[int, pd.Series]],
    config: dict[str, Any],
) -> tuple[dict[float, dict[str, pd.Series]], list[dict[str, Any]]]:
    train_fold = frame["fold_id"].ne(fold)
    valid_fold = frame["fold_id"].eq(fold)
    train_entry = entry.loc[entry["fold_id"].ne(fold)]
    valid_entry = entry.loc[entry["fold_id"].eq(fold)]
    categorical_indices = [
        encoded.columns.get_loc(column) for column in config["categorical_features"]
    ]
    outputs: dict[float, dict[str, pd.Series]] = {}
    diagnostics: list[dict[str, Any]] = []
    for delta in config["deltas"]:
        delta = float(delta)
        pseudo_train_gcomp = train_entry.set_index("stay_key")[outcome].astype(float)
        pseudo_valid_gcomp = valid_entry.set_index("stay_key")[outcome].astype(float)
        pseudo_valid_sdr = pseudo_valid_gcomp.copy()
        for stage in reversed(config["decision_indices"]):
            stage = int(stage)
            train_index = frame.index[train_fold & frame["decision_index"].eq(stage)]
            valid_index = frame.index[valid_fold & frame["decision_index"].eq(stage)]
            train_stays = frame.loc[train_index, "stay_key"].to_numpy()
            valid_stays = frame.loc[valid_index, "stay_key"].to_numpy()
            action_train = frame.loc[train_index, "a_iv_event"].to_numpy(dtype=int)
            action_valid = frame.loc[valid_index, "a_iv_event"].to_numpy(dtype=int)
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
                + 100000 * fold
                + 10000 * list(config["outcomes"]).index(outcome)
                + 100 * int(round(delta * 10))
                + stage,
            )
            train_g = propensity["train"][stage].reindex(train_index).to_numpy()
            valid_g = propensity["valid"][stage].reindex(valid_index).to_numpy()
            if np.isnan(train_g).any() or np.isnan(valid_g).any():
                raise AssertionError("state-stratified fold propensity is incomplete")
            pseudo_train_gcomp, _ = update_recursion(
                pseudo_train_gcomp,
                train_stays,
                action_train,
                train_g,
                predictions_train,
                delta,
                "gcomp",
            )
            pseudo_valid_sdr, _ = update_recursion(
                pseudo_valid_sdr,
                valid_stays,
                action_valid,
                valid_g,
                predictions_valid,
                delta,
                "sdr",
            )
            pseudo_valid_gcomp, target_valid = update_recursion(
                pseudo_valid_gcomp,
                valid_stays,
                action_valid,
                valid_g,
                predictions_valid,
                delta,
                "gcomp",
            )
            diagnostics.append(
                {
                    "fold": fold,
                    "outcome": outcome,
                    "delta": delta,
                    "decision_index": stage,
                    "n_train": int(len(train_index)),
                    "n_valid": int(len(valid_index)),
                    "mse": float(mean_squared_error(target_valid, predictions_valid["qobs"])),
                    "prediction_min": float(predictions_valid["qobs"].min()),
                    "prediction_max": float(predictions_valid["qobs"].max()),
                }
            )
            del model, predictions_train, predictions_valid
            gc.collect()
        outputs[delta] = {"gcomp": pseudo_valid_gcomp, "sdr": pseudo_valid_sdr}
    return outputs, diagnostics


def estimator_row(
    outcome: str,
    estimator: str,
    delta: float,
    values: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "estimator": estimator,
        "delta": delta,
        "n": int(len(values)),
        "n_hospitals": int(pd.Series(clusters).nunique()),
        "inference_status": (
            "descriptive_fixed_nuisance_only"
            if estimator == "gcomp"
            else "crossfit_working_hospital_cluster_influence"
        ),
        **mean_estimate(values, clusters),
    }


def contrast_rows(
    outcome: str,
    estimates: pd.DataFrame,
    influences: dict[tuple[str, float], np.ndarray],
    clusters: np.ndarray,
    deltas: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    low, high = min(deltas), max(deltas)
    for estimator in ESTIMATORS:
        high_value = float(
            estimates.loc[
                estimates["estimator"].eq(estimator) & estimates["delta"].eq(high),
                "estimate",
            ].iloc[0]
        )
        low_value = float(
            estimates.loc[
                estimates["estimator"].eq(estimator) & estimates["delta"].eq(low),
                "estimate",
            ].iloc[0]
        )
        influence = influences[(estimator, high)] - influences[(estimator, low)]
        se = cluster_influence_se(influence, clusters)
        difference = high_value - low_value
        inference = (
            "descriptive_fixed_nuisance_only"
            if estimator == "gcomp"
            else "crossfit_working_hospital_cluster_influence"
        )
        rows.append(
            {
                "outcome": outcome,
                "estimator": estimator,
                "contrast": f"delta_{high:g}_minus_delta_{low:g}",
                "scale": "risk_difference",
                "inference_status": inference,
                "estimate": difference,
                "se": se,
                "ci_lower": difference - NORMAL_975 * se,
                "ci_upper": difference + NORMAL_975 * se,
            }
        )
        if low_value > 0 and high_value > 0:
            log_influence = (
                influences[(estimator, high)] / high_value
                - influences[(estimator, low)] / low_value
            )
            log_se = cluster_influence_se(log_influence, clusters)
            ratio = high_value / low_value
            rows.append(
                {
                    "outcome": outcome,
                    "estimator": estimator,
                    "contrast": f"delta_{high:g}_vs_delta_{low:g}",
                    "scale": "risk_ratio",
                    "inference_status": inference,
                    "estimate": ratio,
                    "se": log_se,
                    "ci_lower": float(np.exp(np.log(ratio) - NORMAL_975 * log_se)),
                    "ci_upper": float(np.exp(np.log(ratio) + NORMAL_975 * log_se)),
                }
            )
    return rows


def run(config_path: Path) -> dict[str, Any]:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    config = load_json(config_path)
    frame, entry, fold_map = load_analysis_data(config)
    encoded = encode_features(
        frame, list(config["features"]), list(config["categorical_features"])
    ).astype(str(config["model_matrix_dtype"]))
    fold_propensity, state_g, pooled_g, propensity_diagnostics = fit_propensity_models(
        frame, encoded, config
    )
    frame["crossfit_state_propensity"] = state_g
    frame["crossfit_pooled_propensity"] = pooled_g

    recursion: dict[str, dict[float, dict[str, pd.Series]]] = {
        outcome: {
            float(delta): {
                "gcomp": pd.Series(np.nan, index=entry["stay_key"], dtype=float),
                "sdr": pd.Series(np.nan, index=entry["stay_key"], dtype=float),
            }
            for delta in config["deltas"]
        }
        for outcome in config["outcomes"]
    }
    q_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for fold in range(int(config["folds"])):
        for outcome in config["outcomes"]:
            outputs, diagnostics = run_fold_outcome_recursions(
                frame,
                entry,
                encoded,
                fold,
                str(outcome),
                fold_propensity[fold],
                config,
            )
            q_rows.extend(diagnostics)
            for delta in config["deltas"]:
                delta = float(delta)
                for method in ("gcomp", "sdr"):
                    values = outputs[delta][method]
                    recursion[str(outcome)][delta][method].loc[values.index] = values
                    fold_rows.append(
                        {
                            "outcome": str(outcome),
                            "fold": fold,
                            "estimator": method,
                            "delta": delta,
                            "estimate": float(values.mean()),
                            "n": int(len(values)),
                        }
                    )
            print(
                f"fold {fold + 1}/{config['folds']} outcome {outcome} complete",
                flush=True,
            )

    entry_indexed = entry.set_index("stay_key")
    clusters = entry_indexed["hospital_key"].to_numpy()
    contribution = entry[
        KEY_COLUMNS + ["fold_id"] + list(config["outcomes"])
    ].copy()
    nuisance_private = frame[
        KEY_COLUMNS
        + [
            "decision_index",
            "fold_id",
            "prior_positive_state",
            "a_iv_event",
            "crossfit_state_propensity",
            "crossfit_pooled_propensity",
        ]
    ].copy()

    weight_rows: list[dict[str, Any]] = []
    terminal_weights: dict[float, np.ndarray] = {}
    for delta in config["deltas"]:
        delta = float(delta)
        ratio = incremental_density_ratio(
            frame["a_iv_event"].to_numpy(dtype=int),
            frame["crossfit_state_propensity"].to_numpy(dtype=float),
            delta,
        )
        terminal = (
            pd.Series(ratio, index=frame.index)
            .groupby(frame["stay_key"], sort=False)
            .prod()
            .reindex(entry_indexed.index)
            .to_numpy()
        )
        terminal_weights[delta] = terminal
        contribution[f"ipw_weight_delta_{delta:g}"] = contribution["stay_key"].map(
            pd.Series(terminal, index=entry_indexed.index)
        )
        weight_rows.append(
            {
                "propensity_model": "state_stratified",
                "delta": delta,
                **summarize_weight(terminal),
            }
        )

    estimate_rows: list[dict[str, Any]] = []
    all_contrasts: list[dict[str, Any]] = []
    delta_one_errors: dict[str, float] = {}
    natural_drifts: dict[str, float] = {}
    estimator_ranges: dict[str, float] = {}
    for outcome in config["outcomes"]:
        outcome = str(outcome)
        y = entry_indexed[outcome].to_numpy(dtype=float)
        observed = mean_estimate(y, clusters)
        estimate_rows.append(
            {
                "outcome": outcome,
                "estimator": "observed_natural_risk",
                "delta": 1.0,
                "n": int(len(y)),
                "n_hospitals": int(pd.Series(clusters).nunique()),
                "inference_status": "hospital_clustered_descriptive",
                **observed,
            }
        )
        influences: dict[tuple[str, float], np.ndarray] = {}
        for delta in config["deltas"]:
            delta = float(delta)
            terminal = terminal_weights[delta]
            ht_values = terminal * y
            estimate_rows.append(
                estimator_row(
                    outcome, "incremental_ipw_ht", delta, ht_values, clusters
                )
            )
            influences[("incremental_ipw_ht", delta)] = ht_values - ht_values.mean()
            hajek, hajek_influence = hajek_estimate(y, terminal, clusters)
            estimate_rows.append(
                {
                    "outcome": outcome,
                    "estimator": "incremental_ipw_hajek",
                    "delta": delta,
                    "n": int(len(y)),
                    "n_hospitals": int(pd.Series(clusters).nunique()),
                    "inference_status": "crossfit_working_hospital_cluster_influence",
                    **hajek,
                }
            )
            influences[("incremental_ipw_hajek", delta)] = hajek_influence
            fold_frame = entry_indexed[["fold_id", outcome]].copy()
            fold_frame["weight"] = terminal
            for fold, group in fold_frame.groupby("fold_id", observed=True):
                fold_rows.extend(
                    [
                        {
                            "outcome": outcome,
                            "fold": int(fold),
                            "estimator": "incremental_ipw_ht",
                            "delta": delta,
                            "estimate": float(
                                np.mean(group["weight"] * group[outcome])
                            ),
                            "n": int(len(group)),
                        },
                        {
                            "outcome": outcome,
                            "fold": int(fold),
                            "estimator": "incremental_ipw_hajek",
                            "delta": delta,
                            "estimate": float(
                                np.sum(group["weight"] * group[outcome])
                                / np.sum(group["weight"])
                            ),
                            "n": int(len(group)),
                        },
                    ]
                )
            for method in ("gcomp", "sdr"):
                values = recursion[outcome][delta][method].reindex(
                    entry_indexed.index
                ).to_numpy()
                if np.isnan(values).any() or np.any(~np.isfinite(values)):
                    raise AssertionError(f"nonfinite {outcome} {method} delta={delta}")
                contribution[f"{outcome}__{method}__delta_{delta:g}"] = contribution[
                    "stay_key"
                ].map(pd.Series(values, index=entry_indexed.index))
                estimate_rows.append(
                    estimator_row(outcome, method, delta, values, clusters)
                )
                influences[(method, delta)] = values - values.mean()
        outcome_estimates = pd.DataFrame(estimate_rows)
        outcome_estimates = outcome_estimates.loc[
            outcome_estimates["outcome"].eq(outcome)
        ]
        rows = contrast_rows(
            outcome,
            outcome_estimates,
            influences,
            clusters,
            [float(value) for value in config["deltas"]],
        )
        all_contrasts.extend(rows)
        observed_risk = float(y.mean())
        delta_one = outcome_estimates.loc[
            outcome_estimates["delta"].eq(1.0)
            & outcome_estimates["estimator"].eq("incremental_ipw_ht"),
            "estimate",
        ].iloc[0]
        delta_one_errors[outcome] = abs(float(delta_one) - observed_risk)
        natural = outcome_estimates.loc[
            outcome_estimates["delta"].eq(1.0)
            & outcome_estimates["estimator"].isin(["gcomp", "sdr"]),
            "estimate",
        ]
        natural_drifts[outcome] = float((natural - observed_risk).abs().max())
        rd = pd.DataFrame(rows).loc[lambda x: x["scale"].eq("risk_difference")]
        estimator_ranges[outcome] = float(rd["estimate"].max() - rd["estimate"].min())
        for fold, group in entry_indexed.assign(
            weight=terminal_weights[1.0]
        ).groupby("fold_id", observed=True):
            fold_rows.append(
                {
                    "outcome": outcome,
                    "fold": int(fold),
                    "estimator": "observed_natural_risk",
                    "delta": 1.0,
                    "estimate": float(group[outcome].mean()),
                    "n": int(len(group)),
                }
            )

    estimates = pd.DataFrame(estimate_rows)
    contrasts = pd.DataFrame(all_contrasts)
    weights = pd.DataFrame(weight_rows)
    q_diagnostics = pd.DataFrame(q_rows)
    fold_estimates = pd.DataFrame(fold_rows)

    comparison_rows = propensity_diagnostics.loc[
        propensity_diagnostics["model"].isin(["state_stratified", "pooled_state_slice"])
    ].copy()
    comparison = (
        comparison_rows.groupby("model", observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "valid_rows": int(group["n_valid"].sum()),
                    "weighted_logloss": float(
                        np.average(group["logloss"], weights=group["n_valid"])
                    ),
                    "weighted_brier": float(
                        np.average(group["brier"], weights=group["n_valid"])
                    ),
                    "weighted_absolute_calibration_gap": float(
                        np.average(group["calibration_gap"].abs(), weights=group["n_valid"])
                    ),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    comparison_lookup = comparison.set_index("model")
    propensity_comparison = {
        "state_stratified": comparison_lookup.loc["state_stratified"].to_dict(),
        "pooled_state_slice": comparison_lookup.loc["pooled_state_slice"].to_dict(),
        "state_to_pooled_logloss_ratio": float(
            comparison_lookup.loc["state_stratified", "weighted_logloss"]
            / comparison_lookup.loc["pooled_state_slice", "weighted_logloss"]
        ),
        "state_to_pooled_brier_ratio": float(
            comparison_lookup.loc["state_stratified", "weighted_brier"]
            / comparison_lookup.loc["pooled_state_slice", "weighted_brier"]
        ),
        "comparison_is_outcome_free": True,
        "main_effect_propensity": "state_stratified",
    }

    thresholds = config["diagnostic_thresholds"]
    max_state_logloss = float(
        propensity_diagnostics.loc[
            propensity_diagnostics["model"].eq("state_stratified"), "logloss"
        ].max()
    )
    max_state_brier = float(
        propensity_diagnostics.loc[
            propensity_diagnostics["model"].eq("state_stratified"), "brier"
        ].max()
    )
    minimum_ess = float(weights["ess_fraction"].min())
    maximum_top_share = float(weights["top_1pct_weight_share"].max())
    diagnostic_checks = {
        "all_estimates_finite": bool(
            np.isfinite(estimates[["estimate", "se", "ci_lower", "ci_upper"]]).all().all()
        ),
        "all_contrasts_finite": bool(
            np.isfinite(contrasts[["estimate", "se", "ci_lower", "ci_upper"]]).all().all()
        ),
        "delta_one_ipw_exact": max(delta_one_errors.values()) <= 1e-12,
        "incremental_weight_ess": minimum_ess
        >= float(thresholds["minimum_incremental_terminal_ess_fraction"]),
        "weight_concentration": maximum_top_share
        <= float(thresholds["maximum_top_one_percent_weight_share"]),
        "treatment_logloss": max_state_logloss
        <= float(thresholds["maximum_treatment_logloss"]),
        "treatment_brier": max_state_brier
        <= float(thresholds["maximum_treatment_brier"]),
        "natural_course": max(natural_drifts.values())
        <= float(thresholds["maximum_natural_course_absolute_drift"]),
        "estimator_agreement": max(estimator_ranges.values())
        <= float(thresholds["maximum_primary_contrast_estimator_range"]),
        "source_borrowing_absent": not bool(config["source_borrowing_enabled"]),
    }
    diagnostic = {
        "minimum_terminal_incremental_ess_fraction": minimum_ess,
        "maximum_top_one_percent_weight_share": maximum_top_share,
        "maximum_state_stratified_logloss": max_state_logloss,
        "maximum_state_stratified_brier": max_state_brier,
        "delta_one_ipw_absolute_errors": delta_one_errors,
        "natural_course_absolute_drifts": natural_drifts,
        "contrast_estimator_ranges": estimator_ranges,
        "thresholds": thresholds,
        "checks": diagnostic_checks,
        "all_diagnostic_thresholds_pass": all(diagnostic_checks.values()),
        "hard_integrity_failure": not all(
            diagnostic_checks[key]
            for key in [
                "all_estimates_finite",
                "all_contrasts_finite",
                "delta_one_ipw_exact",
                "incremental_weight_ess",
                "weight_concentration",
                "source_borrowing_absent",
            ]
        ),
        "clinical_effect_interpretation_gate_open": False,
        "policy_gate_open": False,
    }
    integrity = {
        "panel_rows": int(len(frame)),
        "landmark_stays": int(len(entry)),
        "hospitals": int(entry["hospital_key"].nunique()),
        "folds": int(entry["fold_id"].nunique()),
        "propensity_prediction_rows": int(len(nuisance_private)),
        "propensity_nonfinite": int(
            (~np.isfinite(nuisance_private["crossfit_state_propensity"])).sum()
        ),
        "duplicate_stay_stage": int(
            nuisance_private.duplicated(["stay_key", "decision_index"]).sum()
        ),
        "hospital_fold_overlap": int(
            (entry.groupby("hospital_key")["fold_id"].nunique() > 1).sum()
        ),
        "patient_fold_overlap": int(
            (entry.groupby("patient_key")["fold_id"].nunique() > 1).sum()
        ),
        "healthsystem_fold_overlap": int(
            (entry.groupby("healthsystem_key")["fold_id"].nunique() > 1).sum()
        ),
        "source_rows_used": 0,
        "all_outputs_finite": diagnostic_checks["all_estimates_finite"]
        and diagnostic_checks["all_contrasts_finite"],
        "all_integrity_checks_pass": diagnostic_checks["all_estimates_finite"]
        and diagnostic_checks["all_contrasts_finite"]
        and diagnostic_checks["delta_one_ipw_exact"]
        and int((entry.groupby("hospital_key")["fold_id"].nunique() > 1).sum()) == 0
        and int((entry.groupby("patient_key")["fold_id"].nunique() > 1).sum()) == 0
        and int((entry.groupby("healthsystem_key")["fold_id"].nunique() > 1).sum()) == 0,
    }

    output = PROJECT_ROOT / str(config["output_directory"])
    private = PROJECT_ROOT / str(config["private_directory"])
    output.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(output / "estimates.csv", index=False)
    contrasts.to_csv(output / "contrasts.csv", index=False)
    weights.to_csv(output / "incremental_weight_diagnostics.csv", index=False)
    propensity_diagnostics.to_csv(output / "propensity_diagnostics.csv", index=False)
    q_diagnostics.to_csv(output / "q_diagnostics.csv", index=False)
    fold_estimates.to_csv(output / "fold_estimates.csv", index=False)
    (output / "propensity_comparison.json").write_text(
        json.dumps(propensity_comparison, indent=2), encoding="utf-8"
    )
    (output / "diagnostic_gate.json").write_text(
        json.dumps(diagnostic, indent=2), encoding="utf-8"
    )
    (output / "integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    nuisance_path = private / "crossfit_propensity.parquet"
    contribution_path = private / "crossfit_contributions.parquet"
    nuisance_private.to_parquet(nuisance_path, index=False)
    contribution.to_parquet(contribution_path, index=False)
    manifest = {
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "config_sha256": sha256_file(config_path),
        "panel_sha256": sha256_file(PROJECT_ROOT / str(config["panel"])),
        "hospital_fold_map_sha256": sha256_file(
            PROJECT_ROOT / str(config["hospital_fold_map"])
        ),
        "crossfit_propensity_sha256": sha256_file(nuisance_path),
        "crossfit_contributions_sha256": sha256_file(contribution_path),
        "fold_group": str(config["fold_group"]),
        "features": list(config["features"]),
        "outcomes": list(config["outcomes"]),
        "source_borrowing_enabled": False,
        "primary_scientific_estimator": str(config["primary_scientific_estimator"]),
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = {
        "integrity": integrity,
        "propensity_comparison": propensity_comparison,
        "diagnostic": diagnostic,
        "primary_sdr_risk_differences": contrasts.loc[
            contrasts["estimator"].eq("sdr") & contrasts["scale"].eq("risk_difference")
        ][["outcome", "estimate", "se", "ci_lower", "ci_upper"]].to_dict("records"),
        "manifest": manifest,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eicu_strict_iv_target_only_v1.json")
    args = parser.parse_args()
    run(PROJECT_ROOT / args.config)


if __name__ == "__main__":
    main()
