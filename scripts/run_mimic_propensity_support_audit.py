#!/usr/bin/env python3
"""Forward propensity, weight-tail, and balance diagnostics for MIMIC roles."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_dynamic_role_readiness import load_panel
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
    support_config: dict[str, object],
) -> tuple[str, str]:
    target = str(support_config.get("primary_action_target", "union"))
    action_targets = support_config["action_targets"]
    if target not in action_targets:
        raise KeyError(f"primary action target is not configured: {target}")
    return target, str(action_targets[target])


def construct_panel_features(
    config: dict[str, object],
    support_config: dict[str, object],
    frozen_roles: pd.DataFrame,
) -> tuple[dict[str, dict[int, list[str]]], pd.DataFrame]:
    fixed, full = fixed_and_full_features(config)
    blocks = config["candidate_blocks"]
    roles = frozen_roles.set_index(["decision_index", "block"])
    panel_features: dict[str, dict[int, list[str]]] = {}
    manifest_rows: list[dict[str, object]] = []
    for panel, specification in support_config["panels"].items():
        stage_map: dict[int, list[str]] = {}
        for stage in config["decision_indices"]:
            if panel == "full_history_reference":
                selected_blocks = list(blocks)
            elif panel == "semantic_core":
                selected_blocks = list(specification["blocks"])
            elif panel == "learned_forced_C":
                selected_blocks = [
                    block
                    for block in blocks
                    if roles.loc[(stage, block), "empirical_role"] == "C"
                ]
            elif panel == "learned_abstain_safe":
                selected_blocks = [
                    block
                    for block in blocks
                    if roles.loc[(stage, block), "audited_role"] in {"C", "abstain"}
                ]
            else:
                raise KeyError(f"unknown frozen support panel: {panel}")
            unknown = sorted(set(selected_blocks) - set(blocks))
            if unknown:
                raise AssertionError(f"unknown semantic blocks in {panel}: {unknown}")
            features = list(
                dict.fromkeys(
                    fixed
                    + [
                        feature
                        for block in selected_blocks
                        for feature in blocks[block]
                    ]
                )
            )
            if panel == "full_history_reference" and features != full:
                raise AssertionError("full reference feature order changed")
            forbidden = [
                feature
                for feature in features
                if feature.startswith("y_") or feature.startswith("a_")
            ]
            if forbidden:
                raise AssertionError(f"future/current action leakage: {forbidden}")
            stage_map[int(stage)] = features
            for feature in features:
                block_name = next(
                    (
                        block
                        for block, block_features in blocks.items()
                        if feature in block_features
                    ),
                    None,
                )
                if block_name is None:
                    block_name = next(
                        channel
                        for channel, channel_features in config[
                            "fixed_history_channels"
                        ].items()
                        if feature in channel_features
                    )
                manifest_rows.append(
                    {
                        "panel": panel,
                        "decision_index": int(stage),
                        "feature": feature,
                        "source_block_or_channel": block_name,
                        "history_only_violation": 0,
                    }
                )
        panel_features[panel] = stage_map
    return panel_features, pd.DataFrame(manifest_rows)


def calibration_bin_rows(
    action: np.ndarray,
    propensity: np.ndarray,
    split: str,
    stage: int,
    target: str,
    panel: str,
    bins: int,
) -> list[dict[str, object]]:
    order = pd.Series(propensity).rank(method="first", pct=True).to_numpy()
    labels = np.minimum((order * bins).astype(int), bins - 1)
    rows: list[dict[str, object]] = []
    for label in sorted(np.unique(labels)):
        mask = labels == label
        rows.append(
            {
                "evaluation_split": split,
                "decision_index": stage,
                "action_target": target,
                "panel": panel,
                "calibration_bin": int(label),
                "rows": int(mask.sum()),
                "prediction_min": float(propensity[mask].min()),
                "prediction_max": float(propensity[mask].max()),
                "prediction_mean": float(propensity[mask].mean()),
                "observed_rate": float(action[mask].mean()),
            }
        )
    return rows


def fit_forward_propensities(
    frame: pd.DataFrame,
    config: dict[str, object],
    support_config: dict[str, object],
    panel_features: dict[str, dict[int, list[str]]],
) -> tuple[
    dict[tuple[str, int, str, str], np.ndarray],
    dict[tuple[str, int], pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    float,
]:
    development = frame.loc[
        frame["temporal_split"].isin(support_config["development_splits"])
    ].copy()
    evaluation_splits = list(support_config["evaluation_splits"])
    bounds = [float(value) for value in support_config["propensity_clip_for_diagnostics"]]
    prediction_store: dict[tuple[str, int, str, str], np.ndarray] = {}
    evaluation_frames: dict[tuple[str, int], pd.DataFrame] = {}
    diagnostics: list[dict[str, object]] = []
    bin_rows: list[dict[str, object]] = []
    maximum_alias_difference = 0.0
    seed_base = int(config["discovery"]["seed"]) + 3100000
    for stage in config["decision_indices"]:
        train = development.loc[development["decision_index"].eq(stage)].copy()
        evaluations = {
            split: frame.loc[
                frame["temporal_split"].eq(split)
                & frame["decision_index"].eq(stage)
            ].copy()
            for split in evaluation_splits
        }
        for split, evaluation in evaluations.items():
            evaluation_frames[(split, int(stage))] = evaluation
        stage_panels = {
            panel: features[int(stage)] for panel, features in panel_features.items()
        }
        signature_owner: dict[tuple[str, ...], str] = {}
        alias_owner: dict[str, str] = {}
        unique_panels: dict[str, list[str]] = {}
        for panel, features in stage_panels.items():
            signature = tuple(features)
            owner = signature_owner.setdefault(signature, panel)
            alias_owner[panel] = owner
            if owner == panel:
                unique_panels[panel] = features
        for target_index, (target, label) in enumerate(
            support_config["action_targets"].items()
        ):
            seed = seed_base + 100000 * int(stage) + 10000 * target_index
            raw_predictions, _ = fit_transport_panels(
                train,
                evaluations,
                unique_panels,
                str(label),
                "binary",
                config,
                seed,
            )
            for split, evaluation in evaluations.items():
                action = evaluation[str(label)].to_numpy(dtype=np.int8)
                for panel in stage_panels:
                    propensity = np.clip(
                        raw_predictions[split][alias_owner[panel]], bounds[0], bounds[1]
                    )
                    prediction_store[(split, int(stage), str(target), panel)] = propensity
                    if panel == "learned_abstain_safe":
                        reference = np.clip(
                            raw_predictions[split][
                                alias_owner["full_history_reference"]
                            ],
                            bounds[0],
                            bounds[1],
                        )
                        maximum_alias_difference = max(
                            maximum_alias_difference,
                            float(np.max(np.abs(propensity - reference))),
                        )
                    diagnostics.append(
                        {
                            "evaluation_split": split,
                            "decision_index": int(stage),
                            "action_target": str(target),
                            "panel": panel,
                            "development_rows": len(train),
                            "rows": len(evaluation),
                            "subjects": evaluation["subject_id"].nunique(),
                            "observed_rate": float(action.mean()),
                            "predicted_rate": float(propensity.mean()),
                            "calibration_in_the_large": float(
                                propensity.mean() - action.mean()
                            ),
                            "logloss": float(
                                log_loss(action, propensity, labels=[0, 1])
                            ),
                            "brier": float(brier_score_loss(action, propensity)),
                            "auc": float(roc_auc_score(action, propensity)),
                            "minimum": float(propensity.min()),
                            "p01": float(np.quantile(propensity, 0.01)),
                            "p05": float(np.quantile(propensity, 0.05)),
                            "p50": float(np.quantile(propensity, 0.50)),
                            "p95": float(np.quantile(propensity, 0.95)),
                            "p99": float(np.quantile(propensity, 0.99)),
                            "maximum": float(propensity.max()),
                            "fraction_below_0_01": float((propensity < 0.01).mean()),
                            "fraction_below_0_025": float((propensity < 0.025).mean()),
                            "fraction_above_0_975": float((propensity > 0.975).mean()),
                            "fraction_above_0_99": float((propensity > 0.99).mean()),
                        }
                    )
                    bin_rows.extend(
                        calibration_bin_rows(
                            action,
                            propensity,
                            split,
                            int(stage),
                            str(target),
                            panel,
                            int(support_config["calibration_bins"]),
                        )
                    )
            print(
                f"support propensity stage={stage} target={target} complete",
                flush=True,
            )
    return (
        prediction_store,
        evaluation_frames,
        pd.DataFrame(diagnostics),
        pd.DataFrame(bin_rows),
        maximum_alias_difference,
    )


def fixed_reference_density_ratio(
    action: np.ndarray,
    target_probability: np.ndarray,
    working_propensity: np.ndarray,
) -> np.ndarray:
    action = np.asarray(action, dtype=np.int8)
    target = np.asarray(target_probability, dtype=float)
    working = np.asarray(working_propensity, dtype=float)
    if np.any((action != 0) & (action != 1)):
        raise ValueError("action must be binary")
    if np.any(~np.isfinite(target)) or np.any((target < 0) | (target > 1)):
        raise ValueError("target probability must be finite and in [0,1]")
    if np.any(~np.isfinite(working)) or np.any((working <= 0) | (working >= 1)):
        raise ValueError("working propensity must be finite and strictly inside (0,1)")
    return np.where(action == 1, target / working, (1 - target) / (1 - working))


def weight_diagnostics(
    prediction_store: dict[tuple[str, int, str, str], np.ndarray],
    evaluation_frames: dict[tuple[str, int], pd.DataFrame],
    config: dict[str, object],
    support_config: dict[str, object],
    panel_features: dict[str, dict[int, list[str]]],
) -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, object]] = []
    maximum_reference_identity_error = 0.0
    primary_target, primary_label = primary_action_contract(support_config)
    for split in support_config["evaluation_splits"]:
        for panel in panel_features:
            for delta in support_config["deltas"]:
                pieces: dict[str, list[pd.DataFrame]] = {
                    "panel_defined_incremental": [],
                    "fixed_full_reference_q": [],
                }
                for stage in config["decision_indices"]:
                    evaluation = evaluation_frames[(split, int(stage))]
                    action = evaluation[primary_label].to_numpy(dtype=np.int8)
                    propensity = prediction_store[
                        (split, int(stage), primary_target, panel)
                    ]
                    reference = prediction_store[
                        (
                            split,
                            int(stage),
                            primary_target,
                            "full_history_reference",
                        )
                    ]
                    panel_ratio = incremental_density_ratio(
                        action, propensity, float(delta)
                    )
                    target_probability = incremental_probability(reference, float(delta))
                    reference_ratio = fixed_reference_density_ratio(
                        action, target_probability, propensity
                    )
                    if panel == "full_history_reference":
                        maximum_reference_identity_error = max(
                            maximum_reference_identity_error,
                            float(np.max(np.abs(panel_ratio - reference_ratio))),
                        )
                    base = evaluation[
                        ["stay_id", "subject_id", "decision_index"]
                    ].copy()
                    for ratio_type, ratio in [
                        ("panel_defined_incremental", panel_ratio),
                        ("fixed_full_reference_q", reference_ratio),
                    ]:
                        part = base.copy()
                        part["ratio"] = ratio
                        pieces[ratio_type].append(part)
                for ratio_type, parts in pieces.items():
                    work = pd.concat(parts, ignore_index=True).sort_values(
                        ["stay_id", "decision_index"]
                    )
                    work["cumulative_weight"] = work.groupby(
                        "stay_id", sort=False
                    )["ratio"].cumprod()
                    for stage, group in work.groupby("decision_index", sort=True):
                        rows.append(
                            {
                                "evaluation_split": split,
                                "panel": panel,
                                "delta": float(delta),
                                "ratio_type": ratio_type,
                                "scope": "at_risk_stage",
                                "decision_index": int(stage),
                                **summarize_weight(
                                    group["cumulative_weight"].to_numpy()
                                ),
                            }
                        )
                    terminal = work.groupby("stay_id", sort=False).tail(1)
                    rows.append(
                        {
                            "evaluation_split": split,
                            "panel": panel,
                            "delta": float(delta),
                            "ratio_type": ratio_type,
                            "scope": "landmark_terminal",
                            "decision_index": -1,
                            **summarize_weight(
                                terminal["cumulative_weight"].to_numpy()
                            ),
                        }
                    )
    return pd.DataFrame(rows), maximum_reference_identity_error


def audit_feature_map(
    config: dict[str, object], support_config: dict[str, object]
) -> dict[str, str]:
    excluded = set(support_config["balance"]["exclude_categorical_features"])
    mapping: dict[str, str] = {}
    for channel, features in config["fixed_history_channels"].items():
        for feature in features:
            if feature not in excluded:
                mapping.setdefault(feature, str(channel))
    for block, features in config["candidate_blocks"].items():
        for feature in features:
            if feature not in excluded:
                mapping.setdefault(feature, str(block))
    return mapping


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("invalid balance weight total")
    return float(np.sum(values * weights) / total)


def balance_diagnostics(
    frame: pd.DataFrame,
    prediction_store: dict[tuple[str, int, str, str], np.ndarray],
    evaluation_frames: dict[tuple[str, int], pd.DataFrame],
    config: dict[str, object],
    support_config: dict[str, object],
    panel_features: dict[str, dict[int, list[str]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_map = audit_feature_map(config, support_config)
    primary_target, primary_label = primary_action_contract(support_config)
    development = frame.loc[
        frame["temporal_split"].isin(support_config["development_splits"])
    ].copy()
    rows: list[dict[str, object]] = []
    for split in support_config["evaluation_splits"]:
        for stage in config["decision_indices"]:
            train = development.loc[development["decision_index"].eq(stage)]
            evaluation = evaluation_frames[(split, int(stage))]
            action = evaluation[primary_label].to_numpy(dtype=np.int8)
            prevalence = float(action.mean())
            for feature, block in feature_map.items():
                train_values = pd.to_numeric(train[feature], errors="coerce")
                median = float(train_values.median()) if train_values.notna().any() else 0.0
                values_series = pd.to_numeric(
                    evaluation[feature], errors="coerce"
                )
                missing_fraction = float(values_series.isna().mean())
                values = values_series.fillna(median).to_numpy(dtype=float)
                value0 = values[action == 0]
                value1 = values[action == 1]
                pooled_sd = float(
                    np.sqrt((value0.var(ddof=1) + value1.var(ddof=1)) / 2)
                )
                evaluable = bool(np.isfinite(pooled_sd) and pooled_sd > 1e-12)
                unweighted_smd = (
                    float((value1.mean() - value0.mean()) / pooled_sd)
                    if evaluable
                    else np.nan
                )
                for panel in panel_features:
                    propensity = prediction_store[
                        (split, int(stage), primary_target, panel)
                    ]
                    weights = np.where(
                        action == 1,
                        prevalence / propensity,
                        (1 - prevalence) / (1 - propensity),
                    )
                    weighted_smd = np.nan
                    if evaluable:
                        mean1 = weighted_mean(
                            values[action == 1], weights[action == 1]
                        )
                        mean0 = weighted_mean(
                            values[action == 0], weights[action == 0]
                        )
                        weighted_smd = (mean1 - mean0) / pooled_sd
                    rows.append(
                        {
                            "evaluation_split": split,
                            "decision_index": int(stage),
                            "panel": panel,
                            "block_or_channel": block,
                            "feature": feature,
                            "rows": len(evaluation),
                            "missing_fraction": missing_fraction,
                            "development_fill_median": median,
                            "pooled_unweighted_sd": pooled_sd,
                            "evaluable": evaluable,
                            "unweighted_smd": unweighted_smd,
                            "weighted_smd": weighted_smd,
                            "absolute_unweighted_smd": abs(unweighted_smd)
                            if evaluable
                            else np.nan,
                            "absolute_weighted_smd": abs(weighted_smd)
                            if evaluable
                            else np.nan,
                        }
                    )
    balance = pd.DataFrame(rows)
    valid = balance.loc[balance["evaluable"]].copy()
    summary = (
        valid.groupby(
            ["evaluation_split", "decision_index", "panel"], sort=True
        )
        .agg(
            evaluable_features=("feature", "size"),
            unweighted_absolute_smd_mean=("absolute_unweighted_smd", "mean"),
            unweighted_absolute_smd_p95=(
                "absolute_unweighted_smd",
                lambda value: float(np.quantile(value, 0.95)),
            ),
            unweighted_absolute_smd_maximum=("absolute_unweighted_smd", "max"),
            weighted_absolute_smd_mean=("absolute_weighted_smd", "mean"),
            weighted_absolute_smd_p95=(
                "absolute_weighted_smd",
                lambda value: float(np.quantile(value, 0.95)),
            ),
            weighted_absolute_smd_maximum=("absolute_weighted_smd", "max"),
            weighted_fraction_above_0_10=(
                "absolute_weighted_smd",
                lambda value: float((value > 0.10).mean()),
            ),
        )
        .reset_index()
    )
    return balance, summary


def build_integrity_audit(
    diagnostics: pd.DataFrame,
    weights: pd.DataFrame,
    balance: pd.DataFrame,
    balance_summary: pd.DataFrame,
    feature_manifest: pd.DataFrame,
    overlap: pd.DataFrame,
    config: dict[str, object],
    support_config: dict[str, object],
    alias_difference: float,
    reference_identity_error: float,
) -> dict[str, object]:
    evaluations = len(support_config["evaluation_splits"])
    stages = len(config["decision_indices"])
    actions = len(support_config["action_targets"])
    panels = len(support_config["panels"])
    deltas = len(support_config["deltas"])
    features = len(audit_feature_map(config, support_config))
    expected_diagnostics = evaluations * stages * actions * panels
    expected_weights = evaluations * panels * deltas * 2 * (stages + 1)
    expected_balance = evaluations * stages * panels * features
    expected_balance_summary = evaluations * stages * panels
    checks = {
        "diagnostic_rows": len(diagnostics),
        "expected_diagnostic_rows": expected_diagnostics,
        "diagnostic_duplicate_keys": int(
            diagnostics.duplicated(
                ["evaluation_split", "decision_index", "action_target", "panel"]
            ).sum()
        ),
        "diagnostic_numeric_finite": bool(
            np.isfinite(
                diagnostics[
                    [
                        "observed_rate",
                        "predicted_rate",
                        "logloss",
                        "brier",
                        "auc",
                        "minimum",
                        "maximum",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "weight_rows": len(weights),
        "expected_weight_rows": expected_weights,
        "weight_duplicate_keys": int(
            weights.duplicated(
                [
                    "evaluation_split",
                    "panel",
                    "delta",
                    "ratio_type",
                    "scope",
                    "decision_index",
                ]
            ).sum()
        ),
        "weight_numeric_finite": bool(
            np.isfinite(
                weights[
                    ["mean", "sd", "minimum", "maximum", "ess", "ess_fraction"]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "balance_rows": len(balance),
        "expected_balance_rows": expected_balance,
        "balance_summary_rows": len(balance_summary),
        "expected_balance_summary_rows": expected_balance_summary,
        "evaluable_balance_numeric_finite": bool(
            np.isfinite(
                balance.loc[
                    balance["evaluable"], ["unweighted_smd", "weighted_smd"]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "history_only_violations": int(
            feature_manifest["history_only_violation"].sum()
        ),
        "maximum_subject_overlap": int(overlap["overlapping_subjects"].max()),
        "learned_abstain_full_prediction_maximum_difference": alias_difference,
        "full_panel_fixed_reference_ratio_maximum_identity_error": (
            reference_identity_error
        ),
        "outcome_columns_used": list(support_config["outcome_columns_used"]),
        "validation_or_test_rows_used_for_fit": 0,
    }
    checks["all_integrity_checks_pass"] = bool(
        checks["diagnostic_rows"] == checks["expected_diagnostic_rows"]
        and checks["diagnostic_duplicate_keys"] == 0
        and checks["diagnostic_numeric_finite"]
        and checks["weight_rows"] == checks["expected_weight_rows"]
        and checks["weight_duplicate_keys"] == 0
        and checks["weight_numeric_finite"]
        and checks["balance_rows"] == checks["expected_balance_rows"]
        and checks["balance_summary_rows"]
        == checks["expected_balance_summary_rows"]
        and checks["evaluable_balance_numeric_finite"]
        and checks["history_only_violations"] == 0
        and checks["maximum_subject_overlap"] == 0
        and alias_difference <= 1e-12
        and reference_identity_error <= 1e-12
        and not checks["outcome_columns_used"]
    )
    return checks


def build_support_gate(
    diagnostics: pd.DataFrame,
    weights: pd.DataFrame,
    balance_summary: pd.DataFrame,
    integrity: dict[str, object],
    support_config: dict[str, object],
) -> dict[str, object]:
    thresholds = support_config["gates"]
    primary_target, _ = primary_action_contract(support_config)
    full = diagnostics.loc[
        diagnostics["panel"].eq("full_history_reference")
        & diagnostics["action_target"].eq(primary_target)
    ]
    terminal = weights.loc[
        weights["panel"].eq("full_history_reference")
        & weights["ratio_type"].eq("panel_defined_incremental")
        & weights["scope"].eq("landmark_terminal")
    ]
    full_balance = balance_summary.loc[
        balance_summary["panel"].eq("full_history_reference")
    ]
    source_targets = list(
        support_config.get("source_action_targets", ["inputevents", "emar"])
    )
    source = diagnostics.loc[
        diagnostics["panel"].eq("full_history_reference")
        & diagnostics["action_target"].isin(source_targets)
    ]
    max_logloss = float(full["logloss"].max())
    max_brier = float(full["brier"].max())
    min_ess = float(terminal["ess_fraction"].min())
    max_balance_p95 = float(full_balance["weighted_absolute_smd_p95"].max())
    max_balance = float(full_balance["weighted_absolute_smd_maximum"].max())
    max_source_calibration = (
        float(source["calibration_in_the_large"].abs().max())
        if not source.empty
        else None
    )
    balance_thresholds = support_config["balance"]
    primary_checks = {
        "forward_logloss": max_logloss
        <= float(thresholds["maximum_full_reference_union_logloss"]),
        "forward_brier": max_brier
        <= float(thresholds["maximum_full_reference_union_brier"]),
        "terminal_incremental_ess": min_ess
        >= float(
            thresholds["minimum_full_reference_terminal_incremental_ess_fraction"]
        ),
        "weighted_balance_p95": max_balance_p95
        <= float(balance_thresholds["absolute_smd_p95_threshold"]),
        "weighted_balance_maximum": max_balance
        <= float(balance_thresholds["absolute_smd_maximum_threshold"]),
    }
    source_qualifier = bool(
        max_source_calibration is None
        or max_source_calibration
        <= float(thresholds["maximum_single_source_absolute_calibration_in_the_large"])
    )
    gate = {
        "integrity_pass": bool(integrity["all_integrity_checks_pass"]),
        "primary_action_target": primary_target,
        "maximum_full_reference_union_logloss": max_logloss,
        "maximum_full_reference_union_brier": max_brier,
        "minimum_full_reference_terminal_incremental_ess_fraction": min_ess,
        "maximum_full_reference_weighted_absolute_smd_p95": max_balance_p95,
        "maximum_full_reference_weighted_absolute_smd": max_balance,
        "maximum_single_source_absolute_calibration_in_the_large": (
            max_source_calibration
        ),
        "source_specific_action_stability_evaluated": bool(source_targets),
        "primary_union_checks": primary_checks,
        "primary_union_support_gate_pass": bool(
            integrity["all_integrity_checks_pass"]
            and all(primary_checks.values())
        ),
        "action_source_measurement_stability_qualifier_pass": bool(
            source_qualifier
        ),
        "clinical_role_effect_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }
    return gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/mimic_propensity_support_v1.json"
    )
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/propensity_support_v1",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    support_path = Path(args.config)
    support_config = load_json(support_path)
    parent_path = Path(str(support_config["parent_config"]))
    roles_path = Path(str(support_config["calibrated_roles"]))
    config = load_json(parent_path)
    frozen_roles = pd.read_csv(roles_path)
    frame, missing = load_panel(config)
    if missing:
        raise AssertionError(f"missing configured columns: {missing}")
    panel_features, feature_manifest = construct_panel_features(
        config, support_config, frozen_roles
    )
    (
        prediction_store,
        evaluation_frames,
        diagnostics,
        calibration_bins,
        alias_difference,
    ) = fit_forward_propensities(frame, config, support_config, panel_features)
    weights, reference_identity_error = weight_diagnostics(
        prediction_store,
        evaluation_frames,
        config,
        support_config,
        panel_features,
    )
    balance, balance_summary = balance_diagnostics(
        frame,
        prediction_store,
        evaluation_frames,
        config,
        support_config,
        panel_features,
    )
    overlap = subject_overlap_audit(frame, list(config["temporal_splits"]))
    integrity = build_integrity_audit(
        diagnostics,
        weights,
        balance,
        balance_summary,
        feature_manifest,
        overlap,
        config,
        support_config,
        alias_difference,
        reference_identity_error,
    )
    gate = build_support_gate(
        diagnostics, weights, balance_summary, integrity, support_config
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(output_root / "propensity_forward_diagnostics.csv", index=False)
    calibration_bins.to_csv(output_root / "propensity_calibration_bins.csv", index=False)
    weights.to_csv(output_root / "incremental_weight_diagnostics.csv", index=False)
    balance.to_csv(output_root / "feature_balance_diagnostics.csv", index=False)
    balance_summary.to_csv(output_root / "balance_summary.csv", index=False)
    feature_manifest.to_csv(output_root / "panel_feature_manifest.csv", index=False)
    overlap.to_csv(output_root / "subject_overlap_audit.csv", index=False)
    (output_root / "support_integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "support_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "support_config": support_config,
        "effective_n_estimators": int(config["discovery"]["n_estimators"]),
        "development_rows": int(
            frame["temporal_split"]
            .isin(support_config["development_splits"])
            .sum()
        ),
        "evaluation_rows": {
            split: int(frame["temporal_split"].eq(split).sum())
            for split in support_config["evaluation_splits"]
        },
        "validation_or_test_rows_used_for_fit": 0,
        "outcome_columns_used": [],
        "patient_level_predictions_persisted": False,
        "input_sha256": {
            str(path): sha256_file(path)
            for path in [
                support_path,
                parent_path,
                roles_path,
                Path(
                    str(
                        support_config.get(
                            "protocol", "MIMIC_PROPENSITY_SUPPORT_PROTOCOL.md"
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
        raise SystemExit("MIMIC propensity support integrity audit failed")


if __name__ == "__main__":
    main()
