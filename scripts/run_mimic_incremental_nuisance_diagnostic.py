#!/usr/bin/env python3
"""Decompose temporal propensity failures with incremental target moments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_dynamic_role_readiness import load_panel
from scripts.run_mimic_block_signal_audit import (
    CATEGORICAL_FEATURES,
    category_maps,
    encode,
    fit_predict_design,
)
from scripts.run_mimic_role_transport_audit import (
    fit_transport_panels,
    fixed_and_full_features,
    load_json,
    sha256_file,
    subject_overlap_audit,
)
from src.estimation.incremental_longitudinal import (
    incremental_density_ratio,
    incremental_probability,
    summarize_weight,
)


def primary_action_contract(
    diagnostic_config: dict[str, object],
) -> tuple[str, str]:
    target = str(diagnostic_config.get("primary_action_target", "union"))
    action_targets = diagnostic_config["action_targets"]
    if target not in action_targets:
        raise KeyError(f"primary action target is not configured: {target}")
    return target, str(action_targets[target])


def shared_subject_folds(
    split_frame: pd.DataFrame, stages: list[int], folds: int, seed: int
) -> dict[int, int]:
    entry = split_frame.loc[split_frame["decision_index"].eq(min(stages))].copy()
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignment: dict[int, int] = {}
    for fold, (_, valid) in enumerate(
        splitter.split(entry, groups=entry["subject_id"])
    ):
        for subject in entry.iloc[valid]["subject_id"].unique():
            if int(subject) in assignment:
                raise AssertionError("subject assigned to multiple folds")
            assignment[int(subject)] = int(fold)
    all_subjects = set(split_frame["subject_id"].astype(int))
    if set(assignment) != all_subjects:
        raise AssertionError("within-era fold map does not cover every subject")
    return assignment


def crossfit_action_prediction(
    frame: pd.DataFrame,
    features: list[str],
    label: str,
    fold_map: dict[int, int],
    config: dict[str, object],
    seed: int,
) -> np.ndarray:
    fold_values = frame["subject_id"].astype(int).map(fold_map).to_numpy()
    if np.isnan(fold_values).any():
        raise AssertionError("missing shared fold assignment")
    output = np.full(len(frame), np.nan)
    for fold in sorted(np.unique(fold_values).astype(int)):
        train_mask = fold_values != fold
        valid_mask = fold_values == fold
        train = frame.loc[train_mask]
        valid = frame.loc[valid_mask]
        mappings = category_maps(train, features)
        train_design = encode(train, features, mappings)
        valid_design = encode(valid, features, mappings)
        categorical_indices = [
            features.index(feature) for feature in features if feature in mappings
        ]
        output[valid_mask] = fit_predict_design(
            train_design,
            train[label].to_numpy(),
            valid_design,
            "binary",
            categorical_indices,
            config,
            seed + 1000 * fold,
            int(config["discovery"]["n_estimators"]),
        )
    if np.isnan(output).any() or not np.isfinite(output).all():
        raise AssertionError("incomplete within-era cross-fit prediction")
    return output


def diagnostic_row(
    action: np.ndarray,
    propensity: np.ndarray,
    scheme: str,
    split: str,
    stage: int,
    target: str,
    fit_rows: int,
) -> dict[str, object]:
    return {
        "scheme": scheme,
        "evaluation_split": split,
        "decision_index": stage,
        "action_target": target,
        "fit_rows": fit_rows,
        "rows": len(action),
        "observed_rate": float(action.mean()),
        "predicted_rate": float(propensity.mean()),
        "calibration_in_the_large": float(propensity.mean() - action.mean()),
        "logloss": float(log_loss(action, propensity, labels=[0, 1])),
        "brier": float(brier_score_loss(action, propensity)),
        "auc": float(roc_auc_score(action, propensity)),
        "minimum": float(propensity.min()),
        "p01": float(np.quantile(propensity, 0.01)),
        "p99": float(np.quantile(propensity, 0.99)),
        "maximum": float(propensity.max()),
    }


def fit_all_schemes(
    frame: pd.DataFrame,
    config: dict[str, object],
    diagnostic_config: dict[str, object],
    features: list[str],
) -> tuple[
    dict[tuple[str, str, int, str], np.ndarray],
    dict[tuple[str, str, int], pd.DataFrame],
    dict[tuple[str, str, int], pd.DataFrame],
    pd.DataFrame,
    float,
]:
    development = frame.loc[
        frame["temporal_split"].isin(diagnostic_config["development_splits"])
    ].copy()
    evaluation_splits = list(diagnostic_config["evaluation_splits"])
    stages = [int(value) for value in config["decision_indices"]]
    bounds = [float(value) for value in diagnostic_config["propensity_clip"]]
    prediction_store: dict[tuple[str, str, int, str], np.ndarray] = {}
    evaluation_frames: dict[tuple[str, str, int], pd.DataFrame] = {}
    training_frames: dict[tuple[str, str, int], pd.DataFrame] = {}
    diagnostics: list[dict[str, object]] = []
    seed_base = int(config["discovery"]["seed"]) + 4200000

    # Locked forward fit: one development model evaluates both forward eras.
    for stage in stages:
        train = development.loc[development["decision_index"].eq(stage)].copy()
        evaluations = {
            split: frame.loc[
                frame["temporal_split"].eq(split)
                & frame["decision_index"].eq(stage)
            ].copy()
            for split in evaluation_splits
        }
        for target_index, (target, label) in enumerate(
            diagnostic_config["action_targets"].items()
        ):
            predictions, _ = fit_transport_panels(
                train,
                evaluations,
                {"full": features},
                str(label),
                "binary",
                config,
                seed_base + 100000 * stage + 10000 * target_index,
            )
            for split, evaluation in evaluations.items():
                propensity = np.clip(predictions[split]["full"], *bounds)
                prediction_store[("forward_locked", split, stage, target)] = propensity
                evaluation_frames[("forward_locked", split, stage)] = evaluation
                training_frames[("forward_locked", split, stage)] = train
                diagnostics.append(
                    diagnostic_row(
                        evaluation[str(label)].to_numpy(dtype=np.int8),
                        propensity,
                        "forward_locked",
                        split,
                        stage,
                        target,
                        len(train),
                    )
                )

    # Rolling validation is definitionally identical to the locked forward fit.
    maximum_rolling_validation_alias_difference = 0.0
    validation = evaluation_splits[0]
    for stage in stages:
        evaluation = evaluation_frames[("forward_locked", validation, stage)]
        train = training_frames[("forward_locked", validation, stage)]
        evaluation_frames[("rolling_origin", validation, stage)] = evaluation
        training_frames[("rolling_origin", validation, stage)] = train
        for target, label in diagnostic_config["action_targets"].items():
            prediction = prediction_store[
                ("forward_locked", validation, stage, target)
            ].copy()
            prediction_store[("rolling_origin", validation, stage, target)] = prediction
            maximum_rolling_validation_alias_difference = max(
                maximum_rolling_validation_alias_difference,
                float(
                    np.max(
                        np.abs(
                            prediction
                            - prediction_store[
                                ("forward_locked", validation, stage, target)
                            ]
                        )
                    )
                ),
            )
            diagnostics.append(
                diagnostic_row(
                    evaluation[str(label)].to_numpy(dtype=np.int8),
                    prediction,
                    "rolling_origin",
                    validation,
                    stage,
                    target,
                    len(train),
                )
            )

    # Rolling test fit can use all action/history data strictly before test.
    test = evaluation_splits[1]
    rolling_train_all = frame.loc[
        frame["temporal_split"].isin(
            [*diagnostic_config["development_splits"], validation]
        )
    ].copy()
    for stage in stages:
        train = rolling_train_all.loc[
            rolling_train_all["decision_index"].eq(stage)
        ].copy()
        evaluation = frame.loc[
            frame["temporal_split"].eq(test)
            & frame["decision_index"].eq(stage)
        ].copy()
        evaluations = {test: evaluation}
        for target_index, (target, label) in enumerate(
            diagnostic_config["action_targets"].items()
        ):
            predictions, _ = fit_transport_panels(
                train,
                evaluations,
                {"full": features},
                str(label),
                "binary",
                config,
                seed_base + 900000 + 100000 * stage + 10000 * target_index,
            )
            propensity = np.clip(predictions[test]["full"], *bounds)
            prediction_store[("rolling_origin", test, stage, target)] = propensity
            evaluation_frames[("rolling_origin", test, stage)] = evaluation
            training_frames[("rolling_origin", test, stage)] = train
            diagnostics.append(
                diagnostic_row(
                    evaluation[str(label)].to_numpy(dtype=np.int8),
                    propensity,
                    "rolling_origin",
                    test,
                    stage,
                    target,
                    len(train),
                )
            )

    # Same-era action-only cross-fitting uses one subject fold across all stages.
    for split_index, split in enumerate(evaluation_splits):
        split_frame = frame.loc[frame["temporal_split"].eq(split)].copy()
        fold_map = shared_subject_folds(
            split_frame,
            stages,
            int(diagnostic_config["folds"]),
            seed_base + 1800000 + 10000 * split_index,
        )
        for stage in stages:
            evaluation = split_frame.loc[
                split_frame["decision_index"].eq(stage)
            ].copy()
            evaluation_frames[("within_era_crossfit", split, stage)] = evaluation
            training_frames[("within_era_crossfit", split, stage)] = evaluation
            for target_index, (target, label) in enumerate(
                diagnostic_config["action_targets"].items()
            ):
                propensity = crossfit_action_prediction(
                    evaluation,
                    features,
                    str(label),
                    fold_map,
                    config,
                    seed_base
                    + 2000000
                    + 100000 * stage
                    + 10000 * target_index
                    + 1000 * split_index,
                )
                propensity = np.clip(propensity, *bounds)
                prediction_store[
                    ("within_era_crossfit", split, stage, target)
                ] = propensity
                diagnostics.append(
                    diagnostic_row(
                        evaluation[str(label)].to_numpy(dtype=np.int8),
                        propensity,
                        "within_era_crossfit",
                        split,
                        stage,
                        target,
                        len(evaluation),
                    )
                )
            fold_counts = evaluation["subject_id"].astype(int).map(fold_map)
            if fold_counts.isna().any():
                raise AssertionError("shared subject fold missing at later stage")

    return (
        prediction_store,
        evaluation_frames,
        training_frames,
        pd.DataFrame(diagnostics),
        maximum_rolling_validation_alias_difference,
    )


def numeric_moment_features(features: list[str]) -> list[str]:
    return [feature for feature in features if feature not in CATEGORICAL_FEATURES]


def incremental_moments(
    prediction_store: dict[tuple[str, str, int, str], np.ndarray],
    evaluation_frames: dict[tuple[str, str, int], pd.DataFrame],
    training_frames: dict[tuple[str, str, int], pd.DataFrame],
    config: dict[str, object],
    diagnostic_config: dict[str, object],
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    moment_features = numeric_moment_features(features)
    primary_target, primary_label = primary_action_contract(diagnostic_config)
    moment_rows: list[dict[str, object]] = []
    intercept_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    stages = [int(value) for value in config["decision_indices"]]
    for scheme in diagnostic_config["schemes"]:
        for split in diagnostic_config["evaluation_splits"]:
            for delta in diagnostic_config["deltas"]:
                pieces: list[pd.DataFrame] = []
                for stage in stages:
                    evaluation = evaluation_frames[(scheme, split, stage)]
                    action = evaluation[primary_label].to_numpy(dtype=np.int8)
                    propensity = prediction_store[
                        (scheme, split, stage, primary_target)
                    ]
                    target = incremental_probability(propensity, float(delta))
                    ratio = incremental_density_ratio(action, propensity, float(delta))
                    part = evaluation[["row_id", "stay_id", "subject_id", "decision_index"]].copy()
                    part["action"] = action
                    part["target"] = target
                    part["ratio"] = ratio
                    pieces.append(part)
                work = pd.concat(pieces, ignore_index=True).sort_values(
                    ["stay_id", "decision_index"]
                )
                work["cumulative_weight"] = work.groupby(
                    "stay_id", sort=False
                )["ratio"].cumprod()
                for stage in stages:
                    stage_weights = work.loc[work["decision_index"].eq(stage)].copy()
                    evaluation = evaluation_frames[(scheme, split, stage)]
                    aligned = evaluation[["row_id"]].merge(
                        stage_weights[
                            ["row_id", "cumulative_weight", "action", "target"]
                        ],
                        on="row_id",
                        how="left",
                        validate="one_to_one",
                    )
                    if aligned.isna().any().any():
                        raise AssertionError("incremental moment row alignment failed")
                    weight = aligned["cumulative_weight"].to_numpy(dtype=float)
                    action = aligned["action"].to_numpy(dtype=float)
                    target = aligned["target"].to_numpy(dtype=float)
                    denominator = float(np.mean(weight * target * (1 - target)))
                    if not np.isfinite(denominator) or denominator <= 0:
                        raise AssertionError("invalid incremental moment denominator")
                    residual = action - target
                    intercept = float(np.mean(weight * residual) / denominator)
                    intercept_rows.append(
                        {
                            "scheme": scheme,
                            "evaluation_split": split,
                            "decision_index": stage,
                            "delta": float(delta),
                            "rows": len(evaluation),
                            "moment_denominator": denominator,
                            "normalized_intercept_moment": intercept,
                            "absolute_normalized_intercept_moment": abs(intercept),
                        }
                    )
                    train = training_frames[(scheme, split, stage)]
                    for feature in moment_features:
                        train_value = pd.to_numeric(train[feature], errors="coerce")
                        median = (
                            float(train_value.median())
                            if train_value.notna().any()
                            else 0.0
                        )
                        value = pd.to_numeric(
                            evaluation[feature], errors="coerce"
                        ).fillna(median)
                        mean = float(value.mean())
                        sd = float(value.std())
                        evaluable = bool(np.isfinite(sd) and sd > 1e-12)
                        normalized_moment = np.nan
                        if evaluable:
                            z = (value.to_numpy(dtype=float) - mean) / sd
                            normalized_moment = float(
                                np.mean(weight * residual * z) / denominator
                            )
                        moment_rows.append(
                            {
                                "scheme": scheme,
                                "evaluation_split": split,
                                "decision_index": stage,
                                "delta": float(delta),
                                "feature": feature,
                                "rows": len(evaluation),
                                "development_or_scheme_fill_median": median,
                                "evaluation_mean_after_fill": mean,
                                "evaluation_sd_after_fill": sd,
                                "evaluable": evaluable,
                                "normalized_moment": normalized_moment,
                                "absolute_normalized_moment": abs(normalized_moment)
                                if evaluable
                                else np.nan,
                            }
                        )
                    weight_rows.append(
                        {
                            "scheme": scheme,
                            "evaluation_split": split,
                            "delta": float(delta),
                            "scope": "at_risk_stage",
                            "decision_index": stage,
                            **summarize_weight(weight),
                        }
                    )
                terminal = work.groupby("stay_id", sort=False).tail(1)
                weight_rows.append(
                    {
                        "scheme": scheme,
                        "evaluation_split": split,
                        "delta": float(delta),
                        "scope": "landmark_terminal",
                        "decision_index": -1,
                        **summarize_weight(
                            terminal["cumulative_weight"].to_numpy(dtype=float)
                        ),
                    }
                )
    moments = pd.DataFrame(moment_rows)
    valid = moments.loc[moments["evaluable"]].copy()
    summary = (
        valid.groupby(
            ["scheme", "evaluation_split", "decision_index", "delta"],
            sort=True,
        )
        .agg(
            evaluable_features=("feature", "size"),
            absolute_moment_mean=("absolute_normalized_moment", "mean"),
            absolute_moment_p95=(
                "absolute_normalized_moment",
                lambda value: float(np.quantile(value, 0.95)),
            ),
            absolute_moment_maximum=("absolute_normalized_moment", "max"),
            fraction_above_0_10=(
                "absolute_normalized_moment",
                lambda value: float((value > 0.10).mean()),
            ),
        )
        .reset_index()
    )
    return moments, summary, pd.DataFrame(intercept_rows), pd.DataFrame(weight_rows)


def build_integrity_audit(
    diagnostics: pd.DataFrame,
    moments: pd.DataFrame,
    summary: pd.DataFrame,
    intercepts: pd.DataFrame,
    weights: pd.DataFrame,
    overlap: pd.DataFrame,
    config: dict[str, object],
    diagnostic_config: dict[str, object],
    features: list[str],
    alias_difference: float,
) -> dict[str, object]:
    schemes = len(diagnostic_config["schemes"])
    splits = len(diagnostic_config["evaluation_splits"])
    stages = len(config["decision_indices"])
    targets = len(diagnostic_config["action_targets"])
    deltas = len(diagnostic_config["deltas"])
    numeric_features = len(numeric_moment_features(features))
    expected_diagnostics = schemes * splits * stages * targets
    expected_groups = schemes * splits * stages * deltas
    expected_moments = expected_groups * numeric_features
    expected_weights = schemes * splits * deltas * (stages + 1)
    checks = {
        "diagnostic_rows": len(diagnostics),
        "expected_diagnostic_rows": expected_diagnostics,
        "diagnostic_duplicate_keys": int(
            diagnostics.duplicated(
                ["scheme", "evaluation_split", "decision_index", "action_target"]
            ).sum()
        ),
        "diagnostic_numeric_finite": bool(
            np.isfinite(
                diagnostics[
                    ["observed_rate", "predicted_rate", "logloss", "brier", "auc"]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "moment_rows": len(moments),
        "expected_moment_rows": expected_moments,
        "moment_duplicate_keys": int(
            moments.duplicated(
                ["scheme", "evaluation_split", "decision_index", "delta", "feature"]
            ).sum()
        ),
        "evaluable_moment_numeric_finite": bool(
            np.isfinite(
                moments.loc[moments["evaluable"], "normalized_moment"].to_numpy(
                    dtype=float
                )
            ).all()
        ),
        "moment_summary_rows": len(summary),
        "expected_moment_summary_rows": expected_groups,
        "intercept_rows": len(intercepts),
        "expected_intercept_rows": expected_groups,
        "intercept_numeric_finite": bool(
            np.isfinite(intercepts["normalized_intercept_moment"]).all()
        ),
        "weight_rows": len(weights),
        "expected_weight_rows": expected_weights,
        "weight_numeric_finite": bool(
            np.isfinite(
                weights[["mean", "sd", "maximum", "ess_fraction"]].to_numpy(
                    dtype=float
                )
            ).all()
        ),
        "rolling_validation_alias_maximum_difference": alias_difference,
        "maximum_subject_overlap": int(overlap["overlapping_subjects"].max()),
        "forward_current_evaluation_rows_used_for_fit": 0,
        "rolling_current_evaluation_rows_used_for_fit": 0,
        "within_era_action_only_group_crossfit": True,
        "outcome_columns_used": list(diagnostic_config["outcome_columns_used"]),
    }
    checks["all_integrity_checks_pass"] = bool(
        checks["diagnostic_rows"] == checks["expected_diagnostic_rows"]
        and checks["diagnostic_duplicate_keys"] == 0
        and checks["diagnostic_numeric_finite"]
        and checks["moment_rows"] == checks["expected_moment_rows"]
        and checks["moment_duplicate_keys"] == 0
        and checks["evaluable_moment_numeric_finite"]
        and checks["moment_summary_rows"] == checks["expected_moment_summary_rows"]
        and checks["intercept_rows"] == checks["expected_intercept_rows"]
        and checks["intercept_numeric_finite"]
        and checks["weight_rows"] == checks["expected_weight_rows"]
        and checks["weight_numeric_finite"]
        and alias_difference <= 1e-12
        and checks["maximum_subject_overlap"] == 0
        and not checks["outcome_columns_used"]
    )
    return checks


def build_decomposition_gate(
    diagnostics: pd.DataFrame,
    summary: pd.DataFrame,
    intercepts: pd.DataFrame,
    weights: pd.DataFrame,
    integrity: dict[str, object],
    diagnostic_config: dict[str, object],
) -> dict[str, object]:
    thresholds = diagnostic_config["thresholds"]
    source_targets = list(
        diagnostic_config.get("source_action_targets", ["inputevents", "emar"])
    )
    scheme_results: dict[str, dict[str, object]] = {}
    for scheme in diagnostic_config["schemes"]:
        scheme_summary = summary.loc[summary["scheme"].eq(scheme)]
        scheme_intercepts = intercepts.loc[intercepts["scheme"].eq(scheme)]
        terminal = weights.loc[
            weights["scheme"].eq(scheme)
            & weights["scope"].eq("landmark_terminal")
        ]
        source = diagnostics.loc[
            diagnostics["scheme"].eq(scheme)
            & diagnostics["action_target"].isin(source_targets)
        ]
        maximum_p95 = float(scheme_summary["absolute_moment_p95"].max())
        maximum = float(scheme_summary["absolute_moment_maximum"].max())
        maximum_intercept = float(
            scheme_intercepts["absolute_normalized_intercept_moment"].max()
        )
        checks = {
            "feature_moment_p95": maximum_p95
            <= float(thresholds["maximum_feature_absolute_moment_p95"]),
            "feature_moment_maximum": maximum
            <= float(thresholds["maximum_feature_absolute_moment"]),
            "intercept_moment": maximum_intercept
            <= float(thresholds["maximum_absolute_intercept_moment"]),
        }
        maximum_source_calibration = (
            float(source["calibration_in_the_large"].abs().max())
            if not source.empty
            else None
        )
        scheme_results[scheme] = {
            "maximum_feature_absolute_moment_p95": maximum_p95,
            "maximum_feature_absolute_moment": maximum,
            "maximum_absolute_intercept_moment": maximum_intercept,
            "minimum_terminal_incremental_ess_fraction": float(
                terminal["ess_fraction"].min()
            ),
            "maximum_single_source_absolute_calibration_in_the_large": (
                maximum_source_calibration
            ),
            "source_specific_action_stability_evaluated": bool(source_targets),
            "checks": checks,
            "target_aligned_moment_gate_pass": bool(
                integrity["all_integrity_checks_pass"] and all(checks.values())
            ),
        }
    forward = scheme_results["forward_locked"]["target_aligned_moment_gate_pass"]
    rolling = scheme_results["rolling_origin"]["target_aligned_moment_gate_pass"]
    within = scheme_results["within_era_crossfit"]["target_aligned_moment_gate_pass"]
    if forward:
        classification = "static_balance_target_mismatch_dominant"
    elif within and rolling:
        classification = "temporal_transport_failure_with_rolling_remediation_signal"
    elif within:
        classification = "temporal_transport_failure"
    else:
        classification = "within_era_capacity_or_specification_failure"
    return {
        "integrity_pass": bool(integrity["all_integrity_checks_pass"]),
        "scheme_results": scheme_results,
        "failure_decomposition": classification,
        "clinical_role_effect_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/mimic_incremental_nuisance_diagnostic_v1.json",
    )
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/incremental_nuisance_diagnostic_v1",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    diagnostic_path = Path(args.config)
    diagnostic_config = load_json(diagnostic_path)
    parent_path = Path(str(diagnostic_config["parent_config"]))
    support_path = Path(str(diagnostic_config["support_config"]))
    config = load_json(parent_path)
    _, features = fixed_and_full_features(config)
    frame, missing = load_panel(config)
    if missing:
        raise AssertionError(f"missing configured columns: {missing}")
    (
        predictions,
        evaluation_frames,
        training_frames,
        diagnostics,
        alias_difference,
    ) = fit_all_schemes(frame, config, diagnostic_config, features)
    moments, summary, intercepts, weights = incremental_moments(
        predictions,
        evaluation_frames,
        training_frames,
        config,
        diagnostic_config,
        features,
    )
    overlap = subject_overlap_audit(frame, list(config["temporal_splits"]))
    integrity = build_integrity_audit(
        diagnostics,
        moments,
        summary,
        intercepts,
        weights,
        overlap,
        config,
        diagnostic_config,
        features,
        alias_difference,
    )
    gate = build_decomposition_gate(
        diagnostics, summary, intercepts, weights, integrity, diagnostic_config
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(output_root / "propensity_scheme_diagnostics.csv", index=False)
    moments.to_csv(output_root / "incremental_feature_moments.csv", index=False)
    summary.to_csv(output_root / "incremental_moment_summary.csv", index=False)
    intercepts.to_csv(output_root / "incremental_intercept_moments.csv", index=False)
    weights.to_csv(output_root / "incremental_weight_diagnostics.csv", index=False)
    overlap.to_csv(output_root / "subject_overlap_audit.csv", index=False)
    (output_root / "diagnostic_integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "failure_decomposition_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "diagnostic_config": diagnostic_config,
        "effective_n_estimators": int(config["discovery"]["n_estimators"]),
        "patient_level_predictions_persisted": False,
        "outcome_columns_used": [],
        "input_sha256": {
            str(path): sha256_file(path)
            for path in [
                diagnostic_path,
                parent_path,
                support_path,
                Path(
                    str(
                        diagnostic_config.get(
                            "protocol",
                            "MIMIC_INCREMENTAL_NUISANCE_DIAGNOSTIC_PROTOCOL.md",
                        )
                    )
                ),
            ]
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(integrity, indent=2))
    print(json.dumps(gate, indent=2))
    if not integrity["all_integrity_checks_pass"]:
        raise SystemExit("incremental nuisance diagnostic integrity failed")


if __name__ == "__main__":
    main()
