#!/usr/bin/env python3
"""Cross-fitted treatment-positivity and cumulative-weight audit.

No outcome column is used. Folds are grouped by subject so repeat admissions and
decision rows from one patient never cross the train/validation boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


CATEGORICAL_CORE = ["gender"]
CATEGORICAL_CONTEXT = [
    "gender",
    "first_careunit",
    "admission_type",
    "race",
    "insurance",
    "anchor_year_group",
]

GLUCOSE_FEATURES = [
    "decision_index",
    "anchor_age",
    "gender",
    "prior_diabetes",
    "entry_glucose_last",
    "entry_prior_insulin",
    "h_glucose_recent_n",
    "h_glucose_recent_mean",
    "h_glucose_recent_min",
    "h_glucose_recent_max",
    "h_glucose_recent_last",
    "h_glucose_24h_n",
    "h_glucose_24h_mean",
    "h_glucose_24h_min",
    "h_glucose_24h_max",
    "h_glucose_last",
    "h_glucose_time_since_hours",
    "h_insulin_any_recent",
    "h_insulin_active_at_start_recent",
    "h_insulin_iv_recent",
    "h_insulin_non_iv_recent",
    "h_insulin_tpn_recent",
    "h_cumulative_insulin_intervals",
]

CLINICAL_CONCEPTS = [
    "creatinine",
    "potassium",
    "lactate",
    "heart_rate",
    "mean_arterial_pressure",
    "respiratory_rate",
    "spo2",
    "urine_output",
]

CLINICAL_OTHER = [
    "prior_sepsis",
    "prior_heart_failure",
    "prior_chronic_kidney_disease",
    "h_pressor_any_recent",
    "h_ventilation_any_recent",
    "h_enteral_nutrition_any_recent",
    "h_parenteral_nutrition_any_recent",
    "h_dextrose_metabolic_any_recent",
    "h_dextrose_carrier_any_recent",
    "h_enteral_nutrition_hours_recent",
    "h_parenteral_nutrition_hours_recent",
    "h_dextrose_metabolic_hours_recent",
    "h_dextrose_carrier_hours_recent",
    "h_cumulative_pressor_intervals",
    "h_cumulative_ventilation_intervals",
    "h_systemic_steroid_recent_count",
    "h_systemic_steroid_24h_count",
]


def concept_features(concept: str, expanded: bool) -> list[str]:
    base = [
        f"h_{concept}_last",
        f"h_{concept}_time_since_hours",
        f"h_{concept}_missing",
        f"h_{concept}_recent_n",
        f"h_{concept}_recent_mean",
        f"h_{concept}_recent_min",
        f"h_{concept}_recent_max",
    ]
    if expanded:
        base.extend(
            [
                f"h_{concept}_recent_last",
                f"h_{concept}_24h_n",
                f"h_{concept}_24h_mean",
                f"h_{concept}_24h_min",
                f"h_{concept}_24h_max",
            ]
        )
    return base


def feature_panels() -> dict[str, dict[str, list[str]]]:
    clinical_core = GLUCOSE_FEATURES + CLINICAL_OTHER
    for concept in CLINICAL_CONCEPTS:
        clinical_core.extend(concept_features(concept, expanded=False))
    context = clinical_core + [
        "first_careunit",
        "admission_type",
        "race",
        "insurance",
        "anchor_year_group",
        "subject_admission_number",
        "h_inputevents_insulin_any_recent",
        "h_emar_insulin_any_recent",
    ]
    for concept in CLINICAL_CONCEPTS:
        for feature in concept_features(concept, expanded=True):
            if feature not in context:
                context.append(feature)
    return {
        "glucose_history": {
            "features": list(dict.fromkeys(GLUCOSE_FEATURES)),
            "categorical": CATEGORICAL_CORE,
        },
        "clinical_core": {
            "features": list(dict.fromkeys(clinical_core)),
            "categorical": CATEGORICAL_CORE,
        },
        "clinical_plus_context": {
            "features": list(dict.fromkeys(context)),
            "categorical": CATEGORICAL_CONTEXT,
        },
    }


def encode_features(
    frame: pd.DataFrame, features: list[str], categorical: list[str]
) -> pd.DataFrame:
    output = frame[features].copy()
    for column in categorical:
        values = output[column].fillna("__MISSING__").astype(str)
        output[column] = pd.Categorical(values).codes.astype(np.int32)
    for column in output.columns:
        if column not in categorical:
            output[column] = pd.to_numeric(output[column], errors="coerce")
    return output.replace([np.inf, -np.inf], np.nan)


def crossfit_propensity(
    frame: pd.DataFrame,
    features: list[str],
    categorical: list[str],
    folds: int,
    seed: int,
    n_estimators: int,
    max_train_rows: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    x = encode_features(frame, features, categorical)
    y = frame["a_insulin_any"].to_numpy(dtype=np.int8)
    groups = frame["subject_id"].to_numpy()
    split = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    propensity = np.full(len(frame), np.nan, dtype=float)
    fold_id = np.full(len(frame), -1, dtype=np.int8)
    fold_rows: list[dict[str, object]] = []
    categorical_indices = [x.columns.get_loc(c) for c in categorical]
    for fold, (train, valid) in enumerate(split.split(x, y, groups=groups)):
        fit_rows = train
        if max_train_rows > 0 and len(train) > max_train_rows:
            rng = np.random.default_rng(seed + 1000 + fold)
            fit_rows = np.sort(rng.choice(train, size=max_train_rows, replace=False))
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=250,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=seed + fold,
            n_jobs=8,
            verbosity=-1,
        )
        model.fit(
            x.iloc[fit_rows],
            y[fit_rows],
            categorical_feature=categorical_indices,
        )
        prediction = model.predict_proba(x.iloc[valid])[:, 1]
        propensity[valid] = prediction
        fold_id[valid] = fold
        fold_rows.append(
            {
                "fold": fold,
                "n_train": len(train),
                "n_fit": len(fit_rows),
                "n_valid": len(valid),
                "n_train_subjects": int(np.unique(groups[train]).size),
                "n_valid_subjects": int(np.unique(groups[valid]).size),
                "train_action_rate": float(y[train].mean()),
                "valid_action_rate": float(y[valid].mean()),
            }
        )
    if np.isnan(propensity).any() or (fold_id < 0).any():
        raise AssertionError("cross-fitting left rows without predictions")
    return propensity, fold_id, fold_rows


def crossfit_numerator(
    frame: pd.DataFrame, fold_id: np.ndarray, smoothing: float = 10.0
) -> np.ndarray:
    output = np.full(len(frame), np.nan, dtype=float)
    for fold in np.unique(fold_id):
        train = fold_id != fold
        valid = fold_id == fold
        train_frame = frame.loc[
            train, ["decision_index", "h_insulin_any_recent", "a_insulin_any"]
        ].copy()
        grouped = train_frame.groupby(
            ["decision_index", "h_insulin_any_recent"], observed=True
        )["a_insulin_any"].agg(["sum", "count"])
        grouped["probability"] = (grouped["sum"] + smoothing / 2) / (
            grouped["count"] + smoothing
        )
        by_time = train_frame.groupby("decision_index")["a_insulin_any"].mean()
        keys = list(
            zip(
                frame.loc[valid, "decision_index"].astype(int),
                frame.loc[valid, "h_insulin_any_recent"].astype(int),
            )
        )
        prediction = []
        for time_index, previous_action in keys:
            key = (time_index, previous_action)
            if key in grouped.index:
                prediction.append(float(grouped.loc[key, "probability"]))
            elif time_index in by_time.index:
                prediction.append(float(by_time.loc[time_index]))
            else:
                prediction.append(float(train_frame["a_insulin_any"].mean()))
        output[valid] = prediction
    return output


def summarize_model(
    y: np.ndarray,
    propensity: np.ndarray,
    grid: int,
    panel_name: str,
    cohort_name: str,
) -> dict[str, object]:
    clipped = np.clip(propensity, 1e-6, 1 - 1e-6)
    return {
        "grid_hours": grid,
        "feature_panel": panel_name,
        "cohort": cohort_name,
        "n_rows": len(y),
        "n_action": int(y.sum()),
        "action_rate": float(y.mean()),
        "crossfit_auc": float(roc_auc_score(y, propensity)),
        "crossfit_brier": float(brier_score_loss(y, propensity)),
        "crossfit_logloss": float(log_loss(y, clipped)),
    }


def summarize_per_time(
    frame: pd.DataFrame,
    propensity: np.ndarray,
    grid: int,
    panel_name: str,
    cohort_name: str,
) -> pd.DataFrame:
    audit = frame[["decision_index", "decision_hour", "a_insulin_any"]].copy()
    audit["propensity"] = propensity
    action = audit["a_insulin_any"].to_numpy(dtype=np.int8)
    audit["observed_probability"] = np.where(action == 1, propensity, 1 - propensity)
    rows: list[dict[str, object]] = []
    for (time_index, hour), group in audit.groupby(["decision_index", "decision_hour"]):
        treated = group.loc[group["a_insulin_any"] == 1, "propensity"]
        untreated = group.loc[group["a_insulin_any"] == 0, "propensity"]
        observed = group["observed_probability"]
        rows.append(
            {
                "grid_hours": grid,
                "feature_panel": panel_name,
                "cohort": cohort_name,
                "decision_index": int(time_index),
                "decision_hour": int(hour),
                "n": len(group),
                "n_action": len(treated),
                "n_no_action": len(untreated),
                "action_rate": float(group["a_insulin_any"].mean()),
                "propensity_p01": float(group["propensity"].quantile(0.01)),
                "propensity_p50": float(group["propensity"].quantile(0.50)),
                "propensity_p99": float(group["propensity"].quantile(0.99)),
                "treated_propensity_p01": float(treated.quantile(0.01)),
                "treated_propensity_p50": float(treated.quantile(0.50)),
                "untreated_propensity_p50": float(untreated.quantile(0.50)),
                "untreated_propensity_p99": float(untreated.quantile(0.99)),
                "observed_probability_lt_001": float((observed < 0.01).mean()),
                "observed_probability_lt_005": float((observed < 0.05).mean()),
                "propensity_outside_001_099": float(
                    ((group["propensity"] < 0.01) | (group["propensity"] > 0.99)).mean()
                ),
                "propensity_outside_005_095": float(
                    ((group["propensity"] < 0.05) | (group["propensity"] > 0.95)).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def weight_diagnostics(
    frame: pd.DataFrame,
    denominator: np.ndarray,
    numerator: np.ndarray,
    grid: int,
    panel_name: str,
    cohort_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    action = frame["a_insulin_any"].to_numpy(dtype=np.int8)
    den_raw = np.clip(denominator, 1e-6, 1 - 1e-6)
    num = np.clip(numerator, 1e-6, 1 - 1e-6)
    den_truncated = np.clip(denominator, 0.01, 0.99)
    observed_num = np.where(action == 1, num, 1 - num)
    observed_den_raw = np.where(action == 1, den_raw, 1 - den_raw)
    observed_den_truncated = np.where(action == 1, den_truncated, 1 - den_truncated)
    weighted = frame[["row_id", "stay_id", "decision_index", "decision_hour", "a_insulin_any"]].copy()
    weighted["denominator_propensity"] = denominator
    weighted["numerator_propensity"] = numerator
    weighted["stabilized_increment_raw"] = observed_num / observed_den_raw
    weighted["stabilized_increment_ps_truncated"] = observed_num / observed_den_truncated
    weighted = weighted.sort_values(["stay_id", "decision_index"])
    weighted["cum_stabilized_weight_raw"] = weighted.groupby("stay_id")[
        "stabilized_increment_raw"
    ].cumprod()
    weighted["cum_stabilized_weight_ps_truncated"] = weighted.groupby("stay_id")[
        "stabilized_increment_ps_truncated"
    ].cumprod()

    rows: list[dict[str, object]] = []
    for (time_index, hour), group in weighted.groupby(["decision_index", "decision_hour"]):
        for version, column in [
            ("raw", "cum_stabilized_weight_raw"),
            ("propensity_001_099", "cum_stabilized_weight_ps_truncated"),
        ]:
            values = group[column].to_numpy(dtype=float)
            ess = float(values.sum() ** 2 / np.square(values).sum())
            rows.append(
                {
                    "grid_hours": grid,
                    "feature_panel": panel_name,
                    "cohort": cohort_name,
                    "decision_index": int(time_index),
                    "decision_hour": int(hour),
                    "weight_version": version,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values)),
                    "p01": float(np.quantile(values, 0.01)),
                    "p50": float(np.quantile(values, 0.50)),
                    "p95": float(np.quantile(values, 0.95)),
                    "p99": float(np.quantile(values, 0.99)),
                    "maximum": float(np.max(values)),
                    "ess": ess,
                    "ess_fraction": ess / len(values),
                }
            )
    return pd.DataFrame(rows), weighted


def calibration_table(
    frame: pd.DataFrame,
    propensity: np.ndarray,
    grid: int,
    panel_name: str,
    cohort_name: str,
) -> pd.DataFrame:
    audit = frame[["a_insulin_any"]].copy()
    audit["propensity"] = propensity
    audit["bin"] = pd.qcut(
        audit["propensity"], q=10, labels=False, duplicates="drop"
    )
    output = (
        audit.groupby("bin", observed=True)
        .agg(
            n=("a_insulin_any", "size"),
            predicted=("propensity", "mean"),
            observed=("a_insulin_any", "mean"),
            propensity_min=("propensity", "min"),
            propensity_max=("propensity", "max"),
        )
        .reset_index()
    )
    output.insert(0, "cohort", cohort_name)
    output.insert(0, "feature_panel", panel_name)
    output.insert(0, "grid_hours", grid)
    return output


def grid_gate(per_time: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    core = per_time.loc[per_time["feature_panel"].eq("clinical_core")]
    core_weights = weights.loc[
        weights["feature_panel"].eq("clinical_core")
        & weights["weight_version"].eq("propensity_001_099")
    ]
    for grid, group in core.groupby("grid_hours"):
        w = core_weights.loc[core_weights["grid_hours"].eq(grid)]
        min_arm = int(group[["n_action", "n_no_action"]].min(axis=1).min())
        worst_obs_001 = float(group["observed_probability_lt_001"].max())
        worst_obs_005 = float(group["observed_probability_lt_005"].max())
        min_ess = float(w["ess_fraction"].min())
        last_ess = float(w.sort_values("decision_index")["ess_fraction"].iloc[-1])
        if min_arm >= 500 and worst_obs_001 <= 0.01 and min_ess >= 0.20:
            status = "pass_treatment_positivity_gate"
        elif min_arm >= 200 and worst_obs_001 <= 0.05 and min_ess >= 0.10:
            status = "caution_requires_truncation_and_sensitivity"
        else:
            status = "stop_or_redefine_action_cohort_grid"
        rows.append(
            {
                "grid_hours": grid,
                "feature_panel": "clinical_core",
                "min_per_time_arm_n": min_arm,
                "worst_observed_probability_lt_001": worst_obs_001,
                "worst_observed_probability_lt_005": worst_obs_005,
                "minimum_truncated_weight_ess_fraction": min_ess,
                "last_time_truncated_weight_ess_fraction": last_ess,
                "treatment_positivity_gate": status,
                "note": "This gate covers treatment support only; censoring, outcome observation, and clinical action validity remain separate gates.",
            }
        )
    return pd.DataFrame(rows)


def load_analysis_frame(path: Path, cohort_column: str, required: list[str]) -> pd.DataFrame:
    available = pl.read_parquet_schema(path)
    missing = sorted(set(required) - set(available))
    if missing:
        raise KeyError(f"panel missing required columns: {missing}")
    return (
        pl.scan_parquet(path)
        .filter(pl.col(cohort_column))
        .select(required)
        .collect(engine="streaming")
        .to_pandas()
    )


def upsert_csv(frame: pd.DataFrame, path: Path, keys: list[str]) -> None:
    if frame.empty:
        return
    if path.exists():
        previous = pd.read_csv(path)
        frame = pd.concat([previous, frame], ignore_index=True, sort=False)
    frame = frame.drop_duplicates(keys, keep="last").sort_values(keys)
    frame.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panel-template",
        default="data/derived/insulin_longitudinal/mimic_insulin_panel_{grid}h_48h.parquet",
    )
    parser.add_argument("--grids", nargs="+", type=int, default=[4, 6, 12])
    parser.add_argument("--cohort", default="cohort_glycemic_management")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--n-estimators", type=int, default=160)
    parser.add_argument("--max-train-rows", type=int, default=150000)
    parser.add_argument(
        "--feature-panels",
        nargs="+",
        choices=["glucose_history", "clinical_core", "clinical_plus_context"],
    )
    parser.add_argument("--output-root", default="results/positivity")
    parser.add_argument("--private-root", default="results/private/positivity")
    args = parser.parse_args()

    panels = feature_panels()
    if args.feature_panels:
        panels = {name: panels[name] for name in args.feature_panels}
    identifiers = [
        "row_id",
        "subject_id",
        "stay_id",
        "decision_index",
        "decision_hour",
        "a_insulin_any",
        args.cohort,
    ]
    feature_union = list(
        dict.fromkeys(
            feature
            for panel in panels.values()
            for feature in panel["features"]
        )
    )
    required = list(dict.fromkeys(identifiers + feature_union))
    output_root = Path(args.output_root)
    private_root = Path(args.private_root)
    output_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)

    model_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    per_time_frames: list[pd.DataFrame] = []
    weight_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    for grid in args.grids:
        path = Path(args.panel_template.format(grid=grid))
        frame = load_analysis_frame(path, args.cohort, required)
        for panel_name, specification in panels.items():
            features = specification["features"]
            categorical = specification["categorical"]
            propensity, fold_id, folds = crossfit_propensity(
                frame,
                features,
                categorical,
                args.folds,
                args.seed + grid,
                args.n_estimators,
                args.max_train_rows,
            )
            numerator = crossfit_numerator(frame, fold_id)
            y = frame["a_insulin_any"].to_numpy(dtype=np.int8)
            model_rows.append(
                summarize_model(y, propensity, grid, panel_name, args.cohort)
            )
            for row in folds:
                fold_rows.append(
                    {
                        "grid_hours": grid,
                        "feature_panel": panel_name,
                        "cohort": args.cohort,
                        **row,
                    }
                )
            per_time_frames.append(
                summarize_per_time(frame, propensity, grid, panel_name, args.cohort)
            )
            diagnostics, private = weight_diagnostics(
                frame, propensity, numerator, grid, panel_name, args.cohort
            )
            weight_frames.append(diagnostics)
            calibration_frames.append(
                calibration_table(frame, propensity, grid, panel_name, args.cohort)
            )
            private["fold_id"] = fold_id
            private.to_parquet(
                private_root / f"crossfit_weights_{grid}h_{panel_name}.parquet",
                index=False,
            )
            print(
                f"grid={grid} panel={panel_name} rows={len(frame)} "
                f"auc={model_rows[-1]['crossfit_auc']:.4f}"
            )

    models = pd.DataFrame(model_rows)
    folds = pd.DataFrame(fold_rows)
    per_time = pd.concat(per_time_frames, ignore_index=True)
    weights = pd.concat(weight_frames, ignore_index=True)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    gate = grid_gate(per_time, weights)
    upsert_csv(
        models,
        output_root / "propensity_model_performance.csv",
        ["grid_hours", "feature_panel", "cohort"],
    )
    upsert_csv(
        folds,
        output_root / "crossfit_fold_audit.csv",
        ["grid_hours", "feature_panel", "cohort", "fold"],
    )
    upsert_csv(
        per_time,
        output_root / "propensity_per_time.csv",
        ["grid_hours", "feature_panel", "cohort", "decision_index"],
    )
    upsert_csv(
        weights,
        output_root / "cumulative_weight_diagnostics.csv",
        ["grid_hours", "feature_panel", "cohort", "decision_index", "weight_version"],
    )
    upsert_csv(
        calibration,
        output_root / "propensity_calibration.csv",
        ["grid_hours", "feature_panel", "cohort", "bin"],
    )
    upsert_csv(
        gate,
        output_root / "grid_treatment_positivity_gate.csv",
        ["grid_hours", "feature_panel"],
    )
    manifest = {
        "outcome_blind": True,
        "action": "a_insulin_any",
        "cohort": args.cohort,
        "fold_unit": "subject_id",
        "n_folds": args.folds,
        "random_seed": args.seed,
        "n_estimators_for_latest_run": args.n_estimators,
        "max_training_rows_per_fold_for_latest_run": args.max_train_rows,
        "feature_panels": panels,
        "explicitly_forbidden_from_propensity": [
            "all y_* columns",
            "full_action_interval_observed",
            "hours_until_icu_exit",
            "outtime/los/dischtime/deathtime/dod",
            "hospital_expire_flag/icu_death/discharge_location",
            "current-admission discharge_coded_* diagnoses",
        ],
        "weight_numerator": "cross-fitted smoothed P(A_t | decision_index, previous-interval insulin)",
        "weight_denominator": "cross-fitted LightGBM P(A_t | H_t), no class reweighting",
        "gate": "treatment support only; it cannot approve censoring or outcome-observation assumptions",
    }
    (output_root / "feature_and_weight_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(gate.to_string(index=False))


if __name__ == "__main__":
    main()
