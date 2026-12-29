#!/usr/bin/env python3
"""Estimate discovery/calibration concept-block signals without assigning roles."""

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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_dynamic_role_readiness import add_outcomes, load_panel
from src.configuration import load_json_with_extends


CATEGORICAL_FEATURES = {
    "anchor_year_group",
    "gender",
    "first_careunit",
    "admission_type",
}
BASELINE_BLOCKS = {
    "baseline_demographics",
    "baseline_comorbidity",
}


def load_json(path: Path) -> dict[str, object]:
    return load_json_with_extends(path)


def unique_features(config: dict[str, object]) -> list[str]:
    output: list[str] = []
    for values in config["fixed_history_channels"].values():
        output.extend(values)
    for values in config["candidate_blocks"].values():
        output.extend(values)
    return list(dict.fromkeys(output))


def add_derived_labels(
    frame: pd.DataFrame, entry: pd.DataFrame, config: dict[str, object]
) -> pd.DataFrame:
    output = frame.copy()
    outcome = entry.set_index("stay_id")["primary_outcome"]
    output["primary_outcome"] = output["stay_id"].map(outcome).astype(np.int8)
    last_stage = max(config["decision_indices"])
    next_keys = output[["stay_id", "decision_index"]].copy()
    next_keys["decision_index"] = next_keys["decision_index"] - 1
    next_keys["next_decision_exists"] = True
    output = output.merge(
        next_keys,
        on=["stay_id", "decision_index"],
        how="left",
        validate="one_to_one",
    )
    output["next_decision_exists"] = (
        output["next_decision_exists"].astype("boolean").fillna(False).astype(bool)
    )
    output["retained_or_interval_observed"] = np.where(
        output["decision_index"].eq(last_stage),
        output["full_action_interval_observed"],
        output["next_decision_exists"],
    ).astype(np.int8)
    output["next_glucose_observed"] = (
        output["y_next_glucose_n"].fillna(0).gt(0).astype(np.int8)
    )
    return output


def category_maps(frame: pd.DataFrame, features: list[str]) -> dict[str, dict[str, int]]:
    mappings: dict[str, dict[str, int]] = {}
    for feature in features:
        source_name = feature.split("__", maxsplit=1)[-1]
        if source_name not in CATEGORICAL_FEATURES:
            continue
        values = frame[feature].fillna("__MISSING__").astype(str)
        mappings[feature] = {
            value: index for index, value in enumerate(sorted(values.unique()))
        }
    return mappings


def encode(
    frame: pd.DataFrame,
    features: list[str],
    mappings: dict[str, dict[str, int]],
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for feature in features:
        if feature in mappings:
            columns[feature] = (
                frame[feature]
                .fillna("__MISSING__")
                .astype(str)
                .map(mappings[feature])
                .fillna(-1)
                .astype(np.int32)
            )
        else:
            columns[feature] = pd.to_numeric(frame[feature], errors="coerce")
    output = pd.DataFrame(columns, index=frame.index)
    return output.replace([np.inf, -np.inf], np.nan)


def model_parameters(config: dict[str, object], seed: int, n_estimators: int) -> dict[str, object]:
    discovery = config["discovery"]
    return {
        "n_estimators": n_estimators,
        "learning_rate": float(discovery["learning_rate"]),
        "num_leaves": int(discovery["num_leaves"]),
        "min_child_samples": int(discovery["min_child_samples"]),
        "force_col_wise": True,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": 8,
        "verbosity": -1,
    }


def fit_predict_design(
    train_design: pd.DataFrame,
    train_label: np.ndarray,
    evaluate_design: pd.DataFrame,
    target_type: str,
    categorical_indices: list[int],
    config: dict[str, object],
    seed: int,
    n_estimators: int,
) -> np.ndarray:
    parameters = model_parameters(config, seed, n_estimators)
    if target_type == "binary":
        y_train = train_label.astype(np.int8)
        if np.unique(y_train).size != 2:
            raise AssertionError("single-class binary training label")
        model = lgb.LGBMClassifier(objective="binary", **parameters)
        model.fit(
            train_design,
            y_train,
            categorical_feature=categorical_indices,
        )
        prediction = model.predict_proba(evaluate_design)[:, 1]
    elif target_type == "regression":
        y_train = train_label.astype(float)
        model = lgb.LGBMRegressor(objective="regression", **parameters)
        model.fit(
            train_design,
            y_train,
            categorical_feature=categorical_indices,
        )
        prediction = model.predict(evaluate_design)
    else:
        raise ValueError(f"unknown target type: {target_type}")
    if not np.isfinite(prediction).all():
        raise AssertionError("non-finite predictions")
    return prediction


def crossfit_and_calibration_predictions(
    discovery: pd.DataFrame,
    calibration: pd.DataFrame,
    panels: dict[str, list[str]],
    label: str,
    target_type: str,
    config: dict[str, object],
    seed: int,
    n_estimators: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    all_features = list(dict.fromkeys(feature for values in panels.values() for feature in values))
    mappings = category_maps(discovery, all_features)
    discovery_design = encode(discovery, all_features, mappings)
    calibration_design = encode(calibration, all_features, mappings)
    folds = int(config["discovery"]["folds"])
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_indices = list(
        splitter.split(
            discovery,
            discovery[label],
            groups=discovery["subject_id"],
        )
    )
    oof = {panel: np.full(len(discovery), np.nan) for panel in panels}
    transported: dict[str, np.ndarray] = {}
    for panel_index, (panel, features) in enumerate(panels.items()):
        categorical_indices = [
            features.index(feature) for feature in features if feature in mappings
        ]
        for fold, (train_index, valid_index) in enumerate(fold_indices):
            oof[panel][valid_index] = fit_predict_design(
                discovery_design.iloc[train_index][features],
                discovery.iloc[train_index][label].to_numpy(),
                discovery_design.iloc[valid_index][features],
                target_type,
                categorical_indices,
                config,
                seed + 1000 * fold,
                n_estimators,
            )
        if np.isnan(oof[panel]).any():
            raise AssertionError(f"missing OOF predictions: {panel}")
        transported[panel] = fit_predict_design(
            discovery_design[features],
            discovery[label].to_numpy(),
            calibration_design[features],
            target_type,
            categorical_indices,
            config,
            seed + 90000,
            n_estimators,
        )
    return oof, transported


def binary_loss(y: np.ndarray, prediction: np.ndarray, bounds: list[float]) -> np.ndarray:
    probability = np.clip(prediction, float(bounds[0]), float(bounds[1]))
    return -(y * np.log(probability) + (1 - y) * np.log(1 - probability))


def row_loss(
    frame: pd.DataFrame,
    label: str,
    prediction: np.ndarray,
    target_type: str,
    bounds: list[float],
) -> np.ndarray:
    y = frame[label].to_numpy(dtype=float)
    if target_type == "binary":
        return binary_loss(y, prediction, bounds)
    return np.square(y - prediction)


def cluster_bootstrap_difference(
    difference: np.ndarray,
    clusters: np.ndarray,
    bootstraps: int,
    seed: int,
) -> dict[str, float]:
    work = pd.DataFrame({"cluster": clusters, "difference": difference})
    grouped = work.groupby("cluster", sort=False)["difference"].agg(["sum", "size"])
    sums = grouped["sum"].to_numpy(dtype=float)
    sizes = grouped["size"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    values = np.empty(bootstraps, dtype=float)
    for index in range(bootstraps):
        sampled = rng.integers(0, len(grouped), size=len(grouped))
        values[index] = sums[sampled].sum() / sizes[sampled].sum()
    return {
        "bootstrap_se": float(values.std(ddof=1)),
        "bootstrap_ci_lower": float(np.quantile(values, 0.025)),
        "bootstrap_ci_upper": float(np.quantile(values, 0.975)),
        "bootstrap_probability_positive": float((values > 0).mean()),
    }


def performance_row(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    target: str,
    label: str,
    target_type: str,
    evaluation_sample: str,
    stage: int,
    bounds: list[float],
) -> dict[str, object]:
    y = frame[label].to_numpy(dtype=float)
    loss = row_loss(frame, label, prediction, target_type, bounds)
    row: dict[str, object] = {
        "evaluation_sample": evaluation_sample,
        "decision_index": stage,
        "target": target,
        "target_type": target_type,
        "rows": len(frame),
        "subjects": frame["subject_id"].nunique(),
        "mean_loss": float(loss.mean()),
        "outcome_mean": float(y.mean()),
        "prediction_mean": float(prediction.mean()),
    }
    if target_type == "binary":
        probability = np.clip(prediction, float(bounds[0]), float(bounds[1]))
        row.update(
            {
                "brier": brier_score_loss(y.astype(int), probability),
                "auc": roc_auc_score(y.astype(int), probability),
                "rmse": np.nan,
            }
        )
    else:
        row.update(
            {
                "brier": np.nan,
                "auc": np.nan,
                "rmse": float(np.sqrt(loss.mean())),
            }
        )
    return row


def target_frames(
    discovery: pd.DataFrame,
    calibration: pd.DataFrame,
    target_specification: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, str, dict[str, float] | None]:
    label = str(target_specification["label"])
    target_type = str(target_specification["type"])
    discovery_target = discovery.copy()
    calibration_target = calibration.copy()
    scaling: dict[str, float] | None = None
    if target_type == "regression":
        discovery_target = discovery_target.loc[discovery_target[label].notna()].copy()
        calibration_target = calibration_target.loc[
            calibration_target[label].notna()
        ].copy()
        mean = float(discovery_target[label].mean())
        sd = float(discovery_target[label].std())
        if not np.isfinite(sd) or sd <= 0:
            raise AssertionError(f"invalid discovery outcome scale for {label}")
        discovery_target[label] = (discovery_target[label] - mean) / sd
        calibration_target[label] = (calibration_target[label] - mean) / sd
        scaling = {"discovery_mean": mean, "discovery_sd": sd}
    if discovery_target.empty or calibration_target.empty:
        raise AssertionError(f"empty target sample: {label}")
    return discovery_target, calibration_target, label, scaling


def block_signal_rows(
    discovery: pd.DataFrame,
    calibration: pd.DataFrame,
    config: dict[str, object],
    stages: list[int],
    targets: list[str],
    n_estimators: int,
    bootstraps: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    fixed = [
        feature
        for values in config["fixed_history_channels"].values()
        for feature in values
    ]
    blocks = config["candidate_blocks"]
    full = list(dict.fromkeys(fixed + [feature for values in blocks.values() for feature in values]))
    specifications = config["block_signal_protocol"]["targets"]
    action_label = str(specifications["treatment"]["label"])
    bounds = config["block_signal_protocol"]["binary_probability_bounds_for_loss"]
    seed_base = int(config["discovery"]["seed"])
    signal_rows: list[dict[str, object]] = []
    performance_rows: list[dict[str, object]] = []
    scaling_rows: list[dict[str, object]] = []
    for stage in stages:
        stage_discovery = discovery.loc[discovery["decision_index"].eq(stage)].copy()
        stage_calibration = calibration.loc[
            calibration["decision_index"].eq(stage)
        ].copy()
        for target_index, target in enumerate(targets):
            specification = specifications[target]
            discovery_target, calibration_target, label, scaling = target_frames(
                stage_discovery, stage_calibration, specification
            )
            features = full.copy()
            if bool(specification["include_current_action_as_predictor"]):
                features.append(action_label)
            panels = {"full": features}
            for block, block_features in blocks.items():
                panels[f"drop__{block}"] = [
                    feature for feature in features if feature not in set(block_features)
                ]
            seed = seed_base + 100000 * stage + 10000 * target_index
            oof, transported = crossfit_and_calibration_predictions(
                discovery_target,
                calibration_target,
                panels,
                label,
                str(specification["type"]),
                config,
                seed,
                n_estimators,
            )
            if scaling is not None:
                scaling_rows.append(
                    {
                        "decision_index": stage,
                        "target": target,
                        **scaling,
                        "discovery_rows": len(discovery_target),
                        "calibration_rows": len(calibration_target),
                    }
                )
            for evaluation_index, (sample, frame, predictions) in enumerate(
                [
                    ("discovery_oof", discovery_target, oof),
                    ("calibration", calibration_target, transported),
                ]
            ):
                full_loss = row_loss(
                    frame,
                    label,
                    predictions["full"],
                    str(specification["type"]),
                    bounds,
                )
                performance_rows.append(
                    performance_row(
                        frame,
                        predictions["full"],
                        target,
                        label,
                        str(specification["type"]),
                        sample,
                        stage,
                        bounds,
                    )
                )
                for block_index, block in enumerate(blocks):
                    drop_loss = row_loss(
                        frame,
                        label,
                        predictions[f"drop__{block}"],
                        str(specification["type"]),
                        bounds,
                    )
                    difference = drop_loss - full_loss
                    signal_rows.append(
                        {
                            "evaluation_sample": sample,
                            "decision_index": stage,
                            "target": target,
                            "target_type": str(specification["type"]),
                            "block": block,
                            "rows": len(frame),
                            "subjects": frame["subject_id"].nunique(),
                            "full_loss": float(full_loss.mean()),
                            "drop_loss": float(drop_loss.mean()),
                            "delta_loss": float(difference.mean()),
                            **cluster_bootstrap_difference(
                                difference,
                                frame["subject_id"].to_numpy(),
                                bootstraps,
                                seed + 1000 * evaluation_index + block_index,
                            ),
                        }
                    )
            print(
                f"block signals stage={stage} target={target} complete",
                flush=True,
            )
    return signal_rows, performance_rows, scaling_rows


def prior_action_trace_rows(
    discovery: pd.DataFrame,
    calibration: pd.DataFrame,
    config: dict[str, object],
    stages: list[int],
    n_estimators: int,
    bootstraps: int,
) -> list[dict[str, object]]:
    fixed = [
        feature
        for values in config["fixed_history_channels"].values()
        for feature in values
    ]
    blocks = config["candidate_blocks"]
    full = list(dict.fromkeys(fixed + [feature for values in blocks.values() for feature in values]))
    dynamic_blocks = {
        block: features for block, features in blocks.items() if block not in BASELINE_BLOCKS
    }
    bounds = config["block_signal_protocol"]["binary_probability_bounds_for_loss"]
    action_label = str(
        config["block_signal_protocol"]["targets"]["treatment"]["label"]
    )
    seed_base = int(config["discovery"]["seed"]) + 700000
    rows: list[dict[str, object]] = []
    for stage in stages:
        if stage == min(config["decision_indices"]):
            continue

        def paired(source: pd.DataFrame) -> pd.DataFrame:
            previous = source.loc[source["decision_index"].eq(stage - 1), [
                "stay_id",
                "subject_id",
                action_label,
                *full,
            ]].copy()
            previous = previous.rename(
                columns={
                    action_label: "prior_action",
                    **{feature: f"prev__{feature}" for feature in full},
                }
            )
            current_features = list(
                dict.fromkeys(
                    feature for values in dynamic_blocks.values() for feature in values
                )
            )
            current = source.loc[source["decision_index"].eq(stage), [
                "stay_id",
                *current_features,
            ]].copy()
            current = current.rename(
                columns={feature: f"current__{feature}" for feature in current_features}
            )
            return previous.merge(current, on="stay_id", how="inner", validate="one_to_one")

        discovery_pair = paired(discovery)
        calibration_pair = paired(calibration)
        base_features = [f"prev__{feature}" for feature in full]
        panels = {"base_prior_history": base_features}
        for block, features in dynamic_blocks.items():
            panels[f"add__{block}"] = base_features + [
                f"current__{feature}" for feature in features
            ]
        seed = seed_base + 100000 * stage
        oof, transported = crossfit_and_calibration_predictions(
            discovery_pair,
            calibration_pair,
            panels,
            "prior_action",
            "binary",
            config,
            seed,
            n_estimators,
        )
        for evaluation_index, (sample, frame, predictions) in enumerate(
            [
                ("discovery_oof", discovery_pair, oof),
                ("calibration", calibration_pair, transported),
            ]
        ):
            base_loss = row_loss(
                frame,
                "prior_action",
                predictions["base_prior_history"],
                "binary",
                bounds,
            )
            for block_index, block in enumerate(dynamic_blocks):
                augmented_loss = row_loss(
                    frame,
                    "prior_action",
                    predictions[f"add__{block}"],
                    "binary",
                    bounds,
                )
                difference = base_loss - augmented_loss
                rows.append(
                    {
                        "evaluation_sample": sample,
                        "decision_index": stage,
                        "block": block,
                        "rows": len(frame),
                        "subjects": frame["subject_id"].nunique(),
                        "base_loss": float(base_loss.mean()),
                        "augmented_loss": float(augmented_loss.mean()),
                        "delta_loss": float(difference.mean()),
                        **cluster_bootstrap_difference(
                            difference,
                            frame["subject_id"].to_numpy(),
                            bootstraps,
                            seed + 1000 * evaluation_index + block_index,
                        ),
                    }
                )
        print(f"prior-action trace stage={stage} complete", flush=True)
    return rows


def integrity_audit(
    signals: pd.DataFrame,
    trace: pd.DataFrame,
    performance: pd.DataFrame,
    blocks: int,
    dynamic_blocks: int,
    stages: list[int],
    targets: list[str],
) -> dict[str, object]:
    expected_signal_rows = len(stages) * len(targets) * blocks * 2
    trace_stages = [stage for stage in stages if stage > 0]
    expected_trace_rows = len(trace_stages) * dynamic_blocks * 2
    expected_performance_rows = len(stages) * len(targets) * 2
    numeric_signal = [
        "full_loss",
        "drop_loss",
        "delta_loss",
        "bootstrap_se",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_probability_positive",
    ]
    numeric_trace = [
        "base_loss",
        "augmented_loss",
        "delta_loss",
        "bootstrap_se",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_probability_positive",
    ]
    checks = {
        "signal_rows": len(signals),
        "expected_signal_rows": expected_signal_rows,
        "signal_duplicate_keys": int(
            signals.duplicated(
                ["evaluation_sample", "decision_index", "target", "block"]
            ).sum()
        ),
        "signal_numeric_finite": bool(
            np.isfinite(signals[numeric_signal].to_numpy(dtype=float)).all()
        ),
        "trace_rows": len(trace),
        "expected_trace_rows": expected_trace_rows,
        "trace_duplicate_keys": int(
            trace.duplicated(
                ["evaluation_sample", "decision_index", "block"]
            ).sum()
        ),
        "trace_numeric_finite": bool(
            np.isfinite(trace[numeric_trace].to_numpy(dtype=float)).all()
        ),
        "performance_rows": len(performance),
        "expected_performance_rows": expected_performance_rows,
        "only_discovery_and_calibration_used": bool(
            set(signals["evaluation_sample"]) == {"discovery_oof", "calibration"}
            and set(trace["evaluation_sample"]) == {"discovery_oof", "calibration"}
        ),
        "roles_assigned": False,
    }
    checks["all_integrity_checks_pass"] = bool(
        checks["signal_rows"] == checks["expected_signal_rows"]
        and checks["signal_duplicate_keys"] == 0
        and checks["signal_numeric_finite"]
        and checks["trace_rows"] == checks["expected_trace_rows"]
        and checks["trace_duplicate_keys"] == 0
        and checks["trace_numeric_finite"]
        and checks["performance_rows"] == checks["expected_performance_rows"]
        and checks["only_discovery_and_calibration_used"]
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mimic_dynamic_role.json")
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/block_signal_calibration_v1",
    )
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--bootstraps", type=int)
    parser.add_argument("--decision-indices", nargs="*", type=int)
    parser.add_argument("--targets", nargs="*")
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config)
    config = load_json(config_path)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    frame, _ = load_panel(config)
    frame, entry = add_outcomes(frame, config)
    frame = add_derived_labels(frame, entry, config)
    discovery = frame.loc[frame["temporal_split"].eq("discovery")].copy()
    calibration = frame.loc[frame["temporal_split"].eq("calibration")].copy()
    if set(frame["temporal_split"].unique()) != {
        "discovery",
        "calibration",
        "validation",
        "test",
    }:
        raise AssertionError("unexpected temporal split labels")

    stages = args.decision_indices or list(config["decision_indices"])
    available_targets = list(config["block_signal_protocol"]["targets"])
    targets = args.targets or available_targets
    if not set(stages).issubset(config["decision_indices"]):
        raise ValueError("requested stage outside frozen decision indices")
    if not set(targets).issubset(available_targets):
        raise ValueError("requested target outside frozen signal protocol")
    n_estimators = args.n_estimators or int(config["discovery"]["n_estimators"])
    bootstraps = args.bootstraps or int(
        config["discovery"]["bootstrap_evaluation_resamples"]
    )

    signal_rows, performance_rows, scaling_rows = block_signal_rows(
        discovery,
        calibration,
        config,
        stages,
        targets,
        n_estimators,
        bootstraps,
    )
    trace_rows = prior_action_trace_rows(
        discovery,
        calibration,
        config,
        stages,
        n_estimators,
        bootstraps,
    )
    signals = pd.DataFrame(signal_rows)
    performance = pd.DataFrame(performance_rows)
    scaling = pd.DataFrame(scaling_rows)
    trace = pd.DataFrame(trace_rows)
    dynamic_blocks = len(set(config["candidate_blocks"]) - BASELINE_BLOCKS)
    audit = integrity_audit(
        signals,
        trace,
        performance,
        len(config["candidate_blocks"]),
        dynamic_blocks,
        stages,
        targets,
    )

    signals.to_csv(output_root / "block_relevance_signals.csv", index=False)
    performance.to_csv(output_root / "full_model_performance.csv", index=False)
    scaling.to_csv(output_root / "regression_outcome_scaling.csv", index=False)
    trace.to_csv(output_root / "prior_action_trace_signals.csv", index=False)
    (output_root / "signal_integrity_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config_path": str(config_path),
        "effective_n_estimators": n_estimators,
        "effective_bootstraps": bootstraps,
        "effective_decision_indices": stages,
        "effective_targets": targets,
        "discovery_rows": len(discovery),
        "calibration_rows": len(calibration),
        "validation_or_test_rows_used": 0,
        "roles_assigned": False,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    if not audit["all_integrity_checks_pass"]:
        raise SystemExit("block signal integrity audit failed")


if __name__ == "__main__":
    main()
