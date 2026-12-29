#!/usr/bin/env python3
"""Run the once-frozen MIMIC validation/test dynamic-role transport audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_dynamic_role_readiness import add_outcomes, load_panel
from scripts.calibrate_mimic_dynamic_roles import empirical_role, future_status
from scripts.run_mimic_block_signal_audit import (
    BASELINE_BLOCKS,
    add_derived_labels,
    category_maps,
    cluster_bootstrap_difference,
    encode,
    fit_predict_design,
    performance_row,
    row_loss,
)
from src.configuration import load_json_with_extends


MAIN_TARGETS = (
    "treatment",
    "terminal_harm",
    "next_glucose",
    "next_glucose_observed",
    "retention",
)


def load_json(path: Path) -> dict[str, object]:
    return load_json_with_extends(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixed_and_full_features(
    config: dict[str, object],
) -> tuple[list[str], list[str]]:
    fixed = [
        feature
        for values in config["fixed_history_channels"].values()
        for feature in values
    ]
    candidates = [
        feature
        for values in config["candidate_blocks"].values()
        for feature in values
    ]
    return fixed, list(dict.fromkeys(fixed + candidates))


def transport_target_specifications(
    config: dict[str, object], transport_config: dict[str, object]
) -> dict[str, dict[str, object]]:
    specifications = {
        target: dict(config["block_signal_protocol"]["targets"][target])
        for target in MAIN_TARGETS
    }
    source_targets = transport_config["action_source_targets"]
    source_items = source_targets.items() if isinstance(source_targets, dict) else []
    for target, label in source_items:
        specifications[str(target)] = {
            "type": "binary",
            "label": str(label),
            "include_current_action_as_predictor": False,
        }
    return specifications


def frozen_scaling_lookup(path: Path) -> dict[tuple[int, str], tuple[float, float]]:
    scaling = pd.read_csv(path)
    if scaling.duplicated(["decision_index", "target"]).any():
        raise AssertionError("duplicate frozen regression scaling keys")
    output: dict[tuple[int, str], tuple[float, float]] = {}
    for row in scaling.itertuples(index=False):
        mean = float(row.discovery_mean)
        sd = float(row.discovery_sd)
        if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise AssertionError("invalid frozen regression scaling")
        output[(int(row.decision_index), str(row.target))] = (mean, sd)
    return output


def prepare_target_frames(
    development: pd.DataFrame,
    evaluations: dict[str, pd.DataFrame],
    specification: dict[str, object],
    stage: int,
    target: str,
    scaling: dict[tuple[int, str], tuple[float, float]],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], str]:
    label = str(specification["label"])
    target_type = str(specification["type"])
    train = development.copy()
    transported = {name: frame.copy() for name, frame in evaluations.items()}
    if target_type == "regression":
        key = (stage, target)
        if key not in scaling:
            raise AssertionError(f"missing frozen scaling for {key}")
        mean, sd = scaling[key]
        train = train.loc[train[label].notna()].copy()
        transported = {
            name: frame.loc[frame[label].notna()].copy()
            for name, frame in transported.items()
        }
        train[label] = (train[label] - mean) / sd
        for frame in transported.values():
            frame[label] = (frame[label] - mean) / sd
    if train.empty or any(frame.empty for frame in transported.values()):
        raise AssertionError(f"empty transport target sample: {target}")
    return train, transported, label


def fit_transport_panels(
    development: pd.DataFrame,
    evaluations: dict[str, pd.DataFrame],
    panels: dict[str, list[str]],
    label: str,
    target_type: str,
    config: dict[str, object],
    seed: int,
) -> tuple[dict[str, dict[str, np.ndarray]], list[dict[str, object]]]:
    all_features = list(
        dict.fromkeys(feature for values in panels.values() for feature in values)
    )
    mappings = category_maps(development, all_features)
    development_design = encode(development, all_features, mappings)
    evaluation_designs = {
        name: encode(frame, all_features, mappings)
        for name, frame in evaluations.items()
    }
    predictions = {name: {} for name in evaluations}
    evaluation_names = list(evaluations)
    evaluation_sizes = {name: len(evaluations[name]) for name in evaluation_names}
    for panel, features in panels.items():
        categorical_indices = [
            features.index(feature) for feature in features if feature in mappings
        ]
        combined_evaluation = pd.concat(
            [evaluation_designs[name][features] for name in evaluation_names],
            axis=0,
            ignore_index=True,
        )
        combined_prediction = fit_predict_design(
            development_design[features],
            development[label].to_numpy(),
            combined_evaluation,
            target_type,
            categorical_indices,
            config,
            seed,
            int(config["discovery"]["n_estimators"]),
        )
        start = 0
        for split in evaluation_names:
            stop = start + evaluation_sizes[split]
            predictions[split][panel] = combined_prediction[start:stop]
            start = stop
        if start != len(combined_prediction):
            raise AssertionError("transport prediction split accounting failed")
    category_rows: list[dict[str, object]] = []
    for feature, mapping in mappings.items():
        for split, frame in evaluations.items():
            values = frame[feature].fillna("__MISSING__").astype(str)
            category_rows.append(
                {
                    "evaluation_split": split,
                    "feature": feature,
                    "rows": len(frame),
                    "development_category_count": len(mapping),
                    "unseen_category_rows": int((~values.isin(mapping)).sum()),
                    "unseen_category_fraction": float((~values.isin(mapping)).mean()),
                }
            )
    return predictions, category_rows


def estimate_block_signals(
    frame: pd.DataFrame,
    config: dict[str, object],
    transport_config: dict[str, object],
    scaling: dict[tuple[int, str], tuple[float, float]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    development_splits = list(transport_config["development_splits"])
    evaluation_splits = list(transport_config["evaluation_splits"])
    development = frame.loc[frame["temporal_split"].isin(development_splits)].copy()
    blocks = config["candidate_blocks"]
    _, full_history = fixed_and_full_features(config)
    specifications = transport_target_specifications(config, transport_config)
    action_label = str(
        config["block_signal_protocol"]["targets"]["treatment"]["label"]
    )
    bounds = config["block_signal_protocol"]["binary_probability_bounds_for_loss"]
    bootstraps = int(transport_config["bootstrap_resamples"])
    seed_base = int(config["discovery"]["seed"]) + int(
        transport_config["seed_offset"]
    )
    signal_rows: list[dict[str, object]] = []
    performance_rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    for stage in config["decision_indices"]:
        stage_development = development.loc[
            development["decision_index"].eq(stage)
        ].copy()
        stage_evaluations = {
            split: frame.loc[
                frame["temporal_split"].eq(split)
                & frame["decision_index"].eq(stage)
            ].copy()
            for split in evaluation_splits
        }
        for target_index, (target, specification) in enumerate(
            specifications.items()
        ):
            train, evaluations, label = prepare_target_frames(
                stage_development,
                stage_evaluations,
                specification,
                int(stage),
                target,
                scaling,
            )
            features = full_history.copy()
            if bool(specification["include_current_action_as_predictor"]):
                features.append(action_label)
            panels = {"full": features}
            for block, block_features in blocks.items():
                excluded = set(block_features)
                panels[f"drop__{block}"] = [
                    feature for feature in features if feature not in excluded
                ]
            seed = seed_base + 100000 * int(stage) + 10000 * target_index
            predictions, target_category_rows = fit_transport_panels(
                train,
                evaluations,
                panels,
                label,
                str(specification["type"]),
                config,
                seed,
            )
            for row in target_category_rows:
                row.update({"decision_index": int(stage), "target": target})
            category_rows.extend(target_category_rows)
            for evaluation_index, (split, evaluation) in enumerate(
                evaluations.items()
            ):
                split_predictions = predictions[split]
                full_loss = row_loss(
                    evaluation,
                    label,
                    split_predictions["full"],
                    str(specification["type"]),
                    bounds,
                )
                performance_rows.append(
                    {
                        **performance_row(
                            evaluation,
                            split_predictions["full"],
                            target,
                            label,
                            str(specification["type"]),
                            split,
                            int(stage),
                            bounds,
                        ),
                        "development_rows": len(train),
                    }
                )
                for block_index, block in enumerate(blocks):
                    drop_loss = row_loss(
                        evaluation,
                        label,
                        split_predictions[f"drop__{block}"],
                        str(specification["type"]),
                        bounds,
                    )
                    difference = drop_loss - full_loss
                    signal_rows.append(
                        {
                            "evaluation_split": split,
                            "decision_index": int(stage),
                            "target": target,
                            "target_type": str(specification["type"]),
                            "block": block,
                            "development_rows": len(train),
                            "rows": len(evaluation),
                            "subjects": evaluation["subject_id"].nunique(),
                            "full_loss": float(full_loss.mean()),
                            "drop_loss": float(drop_loss.mean()),
                            "delta_loss": float(difference.mean()),
                            **cluster_bootstrap_difference(
                                difference,
                                evaluation["subject_id"].to_numpy(),
                                bootstraps,
                                seed + 1000 * evaluation_index + block_index,
                            ),
                        }
                    )
            print(
                f"transport block signals stage={stage} target={target} complete",
                flush=True,
            )
    return (
        pd.DataFrame(signal_rows),
        pd.DataFrame(performance_rows),
        pd.DataFrame(category_rows),
    )


def paired_prior_action_frame(
    source: pd.DataFrame,
    stage: int,
    full_history: list[str],
    dynamic_blocks: dict[str, list[str]],
    action_label: str,
) -> pd.DataFrame:
    previous = source.loc[
        source["decision_index"].eq(stage - 1),
        ["stay_id", "subject_id", action_label, *full_history],
    ].copy()
    previous = previous.rename(
        columns={
            action_label: "prior_action",
            **{feature: f"prev__{feature}" for feature in full_history},
        }
    )
    current_features = list(
        dict.fromkeys(
            feature for values in dynamic_blocks.values() for feature in values
        )
    )
    current = source.loc[
        source["decision_index"].eq(stage), ["stay_id", *current_features]
    ].copy()
    current = current.rename(
        columns={feature: f"current__{feature}" for feature in current_features}
    )
    return previous.merge(current, on="stay_id", how="inner", validate="one_to_one")


def estimate_prior_action_trace(
    frame: pd.DataFrame,
    config: dict[str, object],
    transport_config: dict[str, object],
) -> pd.DataFrame:
    evaluation_splits = list(transport_config["evaluation_splits"])
    development = frame.loc[
        frame["temporal_split"].isin(transport_config["development_splits"])
    ].copy()
    _, full_history = fixed_and_full_features(config)
    dynamic_blocks = {
        block: features
        for block, features in config["candidate_blocks"].items()
        if block not in BASELINE_BLOCKS
    }
    action_label = str(
        config["block_signal_protocol"]["targets"]["treatment"]["label"]
    )
    bounds = config["block_signal_protocol"]["binary_probability_bounds_for_loss"]
    bootstraps = int(transport_config["bootstrap_resamples"])
    seed_base = (
        int(config["discovery"]["seed"])
        + int(transport_config["seed_offset"])
        + 700000
    )
    rows: list[dict[str, object]] = []
    for stage in config["decision_indices"]:
        if stage == min(config["decision_indices"]):
            continue
        train = paired_prior_action_frame(
            development, int(stage), full_history, dynamic_blocks, action_label
        )
        evaluations = {
            split: paired_prior_action_frame(
                frame.loc[frame["temporal_split"].eq(split)],
                int(stage),
                full_history,
                dynamic_blocks,
                action_label,
            )
            for split in evaluation_splits
        }
        base_features = [f"prev__{feature}" for feature in full_history]
        panels = {"base_prior_history": base_features}
        for block, features in dynamic_blocks.items():
            panels[f"add__{block}"] = base_features + [
                f"current__{feature}" for feature in features
            ]
        seed = seed_base + 100000 * int(stage)
        predictions, _ = fit_transport_panels(
            train,
            evaluations,
            panels,
            "prior_action",
            "binary",
            config,
            seed,
        )
        for evaluation_index, (split, evaluation) in enumerate(
            evaluations.items()
        ):
            base_loss = row_loss(
                evaluation,
                "prior_action",
                predictions[split]["base_prior_history"],
                "binary",
                bounds,
            )
            for block_index, block in enumerate(dynamic_blocks):
                augmented_loss = row_loss(
                    evaluation,
                    "prior_action",
                    predictions[split][f"add__{block}"],
                    "binary",
                    bounds,
                )
                difference = base_loss - augmented_loss
                rows.append(
                    {
                        "evaluation_split": split,
                        "decision_index": int(stage),
                        "block": block,
                        "development_rows": len(train),
                        "rows": len(evaluation),
                        "subjects": evaluation["subject_id"].nunique(),
                        "base_loss": float(base_loss.mean()),
                        "augmented_loss": float(augmented_loss.mean()),
                        "delta_loss": float(difference.mean()),
                        **cluster_bootstrap_difference(
                            difference,
                            evaluation["subject_id"].to_numpy(),
                            bootstraps,
                            seed + 1000 * evaluation_index + block_index,
                        ),
                    }
                )
        print(f"transport prior-action trace stage={stage} complete", flush=True)
    return pd.DataFrame(rows)


def single_split_evidence_status(
    delta: float, lower: float, upper: float, threshold: float
) -> str:
    if delta >= threshold and lower > 0:
        return "present"
    if upper < threshold:
        return "absent"
    return "uncertain"


def add_transport_statuses(
    signals: pd.DataFrame,
    binary_threshold: float,
    regression_threshold: float,
) -> pd.DataFrame:
    output = signals.copy()
    output["practical_threshold"] = np.where(
        output["target_type"].eq("binary"),
        binary_threshold,
        regression_threshold,
    )
    output["transport_status"] = [
        single_split_evidence_status(
            float(row.delta_loss),
            float(row.bootstrap_ci_lower),
            float(row.bootstrap_ci_upper),
            float(row.practical_threshold),
        )
        for row in output.itertuples(index=False)
    ]
    return output


def add_trace_statuses(trace: pd.DataFrame, binary_threshold: float) -> pd.DataFrame:
    output = trace.copy()
    output["practical_threshold"] = binary_threshold
    output["transport_status"] = [
        single_split_evidence_status(
            float(row.delta_loss),
            float(row.bootstrap_ci_lower),
            float(row.bootstrap_ci_upper),
            binary_threshold,
        )
        for row in output.itertuples(index=False)
    ]
    return output


def build_transport_roles(
    statuses: pd.DataFrame,
    trace: pd.DataFrame,
    frozen_roles: pd.DataFrame,
    config: dict[str, object],
    threshold_config: dict[str, object],
    transport_config: dict[str, object],
    evaluation_splits: list[str],
) -> pd.DataFrame:
    status_lookup = statuses.set_index(
        ["evaluation_split", "decision_index", "block", "target"]
    )["transport_status"]
    trace_lookup = trace.set_index(
        ["evaluation_split", "decision_index", "block"]
    )["transport_status"]
    frozen_lookup = frozen_roles.set_index(["decision_index", "block"])
    process_blocks = set(threshold_config["semantic_audit"]["process_blocks"])
    era_sensitive = set(
        threshold_config["semantic_audit"]["era_sensitive_blocks"]
    )
    source_targets = list(transport_config["action_source_targets"])
    rows: list[dict[str, object]] = []
    for split in evaluation_splits:
        for stage in config["decision_indices"]:
            for block in config["candidate_blocks"]:
                treatment = status_lookup.loc[(split, stage, block, "treatment")]
                terminal = status_lookup.loc[
                    (split, stage, block, "terminal_harm")
                ]
                state = status_lookup.loc[(split, stage, block, "next_glucose")]
                observation = status_lookup.loc[
                    (split, stage, block, "next_glucose_observed")
                ]
                retention = status_lookup.loc[(split, stage, block, "retention")]
                future = future_status(terminal, state)
                if stage == min(config["decision_indices"]) or block in BASELINE_BLOCKS:
                    descendant = "not_applicable_baseline_or_first_decision"
                else:
                    descendant = trace_lookup.loc[(split, stage, block)]
                transported, reason = empirical_role(treatment, future, descendant)
                transport_audited = "C" if transported == "C" else "abstain"
                frozen = frozen_lookup.loc[(stage, block)]
                source_statuses = {
                    target: status_lookup.loc[(split, stage, block, target)]
                    for target in source_targets
                }
                input_status = source_statuses.get(
                    "treatment_inputevents", "not_evaluated"
                )
                emar_status = source_statuses.get("treatment_emar", "not_evaluated")
                flags: list[str] = []
                if block in process_blocks:
                    flags.append("measurement_process")
                if block in era_sensitive:
                    flags.append("era_sensitive")
                if descendant == "present":
                    flags.append("prior_action_trace")
                rows.append(
                    {
                        "evaluation_split": split,
                        "decision_index": int(stage),
                        "block": block,
                        "treatment_status": treatment,
                        "inputevents_treatment_status": input_status,
                        "emar_treatment_status": emar_status,
                        "any_source_specific_treatment_present": bool(
                            any(value == "present" for value in source_statuses.values())
                        ),
                        "terminal_harm_status": terminal,
                        "next_glucose_status": state,
                        "biological_future_status": future,
                        "next_glucose_observation_status": observation,
                        "retention_status": retention,
                        "prior_action_trace_status": descendant,
                        "transport_empirical_role": transported,
                        "transport_empirical_reason": reason,
                        "transport_audited_role": transport_audited,
                        "frozen_empirical_role": frozen["empirical_role"],
                        "frozen_audited_role": frozen["audited_role"],
                        "empirical_role_agreement": bool(
                            transported == frozen["empirical_role"]
                        ),
                        "frozen_audited_C_retained": bool(
                            frozen["audited_role"] != "C" or transported == "C"
                        ),
                        "semantic_flags": "|".join(flags),
                        "role_update_allowed": False,
                        "history_only_violation": 0,
                    }
                )
    return pd.DataFrame(rows)


def add_frozen_signal_agreement(
    statuses: pd.DataFrame, calibration_root: Path
) -> pd.DataFrame:
    frozen = pd.read_csv(calibration_root / "paired_block_signal_summary.csv")
    frozen = frozen[
        ["decision_index", "target", "block", "status"]
    ].rename(columns={"status": "frozen_status"})
    output = statuses.merge(
        frozen,
        on=["decision_index", "target", "block"],
        how="left",
        validate="many_to_one",
    )
    output["status_agreement"] = np.where(
        output["frozen_status"].notna(),
        output["transport_status"].eq(output["frozen_status"]),
        pd.NA,
    )
    return output


def subject_overlap_audit(
    frame: pd.DataFrame, split_order: list[str]
) -> pd.DataFrame:
    subjects = {
        split: set(frame.loc[frame["temporal_split"].eq(split), "subject_id"])
        for split in split_order
    }
    return pd.DataFrame(
        [
            {
                "left_split": left,
                "right_split": right,
                "overlapping_subjects": len(subjects[left] & subjects[right]),
            }
            for left, right in combinations(split_order, 2)
        ]
    )


def build_integrity_audit(
    signals: pd.DataFrame,
    trace: pd.DataFrame,
    performance: pd.DataFrame,
    roles: pd.DataFrame,
    overlap: pd.DataFrame,
    config: dict[str, object],
    transport_config: dict[str, object],
) -> dict[str, object]:
    evaluations = list(transport_config["evaluation_splits"])
    stages = list(config["decision_indices"])
    blocks = list(config["candidate_blocks"])
    targets = transport_target_specifications(config, transport_config)
    dynamic_blocks = set(blocks) - BASELINE_BLOCKS
    trace_stages = [stage for stage in stages if stage > min(stages)]
    expected_signals = len(evaluations) * len(stages) * len(targets) * len(blocks)
    expected_performance = len(evaluations) * len(stages) * len(targets)
    expected_trace = (
        len(evaluations) * len(trace_stages) * len(dynamic_blocks)
    )
    expected_roles = len(evaluations) * len(stages) * len(blocks)
    signal_numeric = [
        "full_loss",
        "drop_loss",
        "delta_loss",
        "bootstrap_se",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_probability_positive",
    ]
    trace_numeric = [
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
        "expected_signal_rows": expected_signals,
        "signal_duplicate_keys": int(
            signals.duplicated(
                ["evaluation_split", "decision_index", "target", "block"]
            ).sum()
        ),
        "signal_numeric_finite": bool(
            np.isfinite(signals[signal_numeric].to_numpy(dtype=float)).all()
        ),
        "performance_rows": len(performance),
        "expected_performance_rows": expected_performance,
        "performance_core_numeric_finite": bool(
            np.isfinite(
                performance[
                    ["mean_loss", "outcome_mean", "prediction_mean"]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "trace_rows": len(trace),
        "expected_trace_rows": expected_trace,
        "trace_duplicate_keys": int(
            trace.duplicated(
                ["evaluation_split", "decision_index", "block"]
            ).sum()
        ),
        "trace_numeric_finite": bool(
            np.isfinite(trace[trace_numeric].to_numpy(dtype=float)).all()
        ),
        "role_rows": len(roles),
        "expected_role_rows": expected_roles,
        "role_duplicate_keys": int(
            roles.duplicated(
                ["evaluation_split", "decision_index", "block"]
            ).sum()
        ),
        "history_only_violations": int(roles["history_only_violation"].sum()),
        "maximum_subject_overlap": int(overlap["overlapping_subjects"].max()),
        "evaluation_splits": sorted(signals["evaluation_split"].unique()),
        "development_splits_used_for_fit": list(
            transport_config["development_splits"]
        ),
        "validation_or_test_rows_used_for_fit": 0,
    }
    checks["all_integrity_checks_pass"] = bool(
        checks["signal_rows"] == checks["expected_signal_rows"]
        and checks["signal_duplicate_keys"] == 0
        and checks["signal_numeric_finite"]
        and checks["performance_rows"] == checks["expected_performance_rows"]
        and checks["performance_core_numeric_finite"]
        and checks["trace_rows"] == checks["expected_trace_rows"]
        and checks["trace_duplicate_keys"] == 0
        and checks["trace_numeric_finite"]
        and checks["role_rows"] == checks["expected_role_rows"]
        and checks["role_duplicate_keys"] == 0
        and checks["history_only_violations"] == 0
        and checks["maximum_subject_overlap"] == 0
        and set(checks["evaluation_splits"]) == set(evaluations)
    )
    return checks


def build_transport_gate(
    roles: pd.DataFrame,
    integrity: dict[str, object],
    transport_config: dict[str, object],
) -> dict[str, object]:
    frozen_c = roles.loc[roles["frozen_audited_role"].eq("C")].copy()
    expected_frozen_c = len(transport_config["evaluation_splits"]) * 3
    retained = int(frozen_c["transport_empirical_role"].eq("C").sum())
    retention_fraction = retained / expected_frozen_c
    union_support = bool(frozen_c["treatment_status"].eq("present").all())
    future_support = bool(
        frozen_c["biological_future_status"].eq("present").all()
    )
    source_support = bool(
        frozen_c["any_source_specific_treatment_present"].all()
    )
    thresholds = transport_config["gates"]
    require_source_support = bool(
        thresholds.get(
            "require_any_source_specific_treatment_present_for_frozen_C", True
        )
    )
    source_support_qualified = source_support or not require_source_support
    automatic_exclusions = int(roles["transport_audited_role"].eq("E").sum())
    automatic_precision = int(roles["transport_audited_role"].eq("S").sum())
    gate = {
        "integrity_pass": bool(integrity["all_integrity_checks_pass"]),
        "frozen_audited_C_evaluation_rows": len(frozen_c),
        "expected_frozen_audited_C_evaluation_rows": expected_frozen_c,
        "frozen_audited_C_retained_rows": retained,
        "frozen_audited_C_retention_fraction": retention_fraction,
        "required_frozen_audited_C_retention_fraction": float(
            thresholds["required_frozen_audited_C_retention_fraction"]
        ),
        "frozen_C_union_treatment_present": union_support,
        "frozen_C_biological_future_present": future_support,
        "frozen_C_any_source_specific_treatment_present": source_support,
        "source_specific_treatment_support_required": require_source_support,
        "automatic_clinical_exclusions": automatic_exclusions,
        "automatic_precision_only_assignments": automatic_precision,
        "support_audit_unlocked": False,
        "clinical_effect_interpretation_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }
    gate["transport_gate_pass"] = bool(
        gate["integrity_pass"]
        and len(frozen_c) == expected_frozen_c
        and retention_fraction
        >= float(thresholds["required_frozen_audited_C_retention_fraction"])
        and union_support
        and future_support
        and source_support_qualified
        and automatic_exclusions
        <= int(thresholds["maximum_automatic_clinical_exclusions"])
        and automatic_precision
        <= int(thresholds["maximum_automatic_precision_only_assignments"])
    )
    gate["support_audit_unlocked"] = bool(gate["transport_gate_pass"])
    return gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transport-config", default="configs/mimic_role_transport_v1.json"
    )
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/role_transport_v1",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    transport_path = Path(args.transport_config)
    transport_config = load_json(transport_path)
    parent_path = Path(str(transport_config["parent_config"]))
    threshold_path = Path(str(transport_config["threshold_config"]))
    roles_path = Path(str(transport_config["calibrated_roles"]))
    scaling_path = Path(str(transport_config["calibration_scaling"]))
    config = load_json(parent_path)
    threshold_config = load_json(threshold_path)
    calibration_gate = load_json(roles_path.parent / "role_calibration_gate.json")
    if not calibration_gate["role_calibration_gate_pass"]:
        raise SystemExit("frozen role calibration gate did not pass")
    if not transport_config["frozen_before_validation_or_test_conditional_signals"]:
        raise SystemExit("transport contract was not frozen before evaluation")

    frame, missing = load_panel(config)
    if missing:
        raise AssertionError(f"missing configured columns: {missing}")
    frame, entry = add_outcomes(frame, config)
    frame = add_derived_labels(frame, entry, config)
    expected_splits = set(config["temporal_splits"])
    if set(frame["temporal_split"].unique()) != expected_splits:
        raise AssertionError("unexpected temporal split labels")
    scaling = frozen_scaling_lookup(scaling_path)
    frozen_roles = pd.read_csv(roles_path)

    signals, performance, category_transport = estimate_block_signals(
        frame, config, transport_config, scaling
    )
    trace = estimate_prior_action_trace(frame, config, transport_config)
    binary_threshold = float(
        threshold_config["thresholds"]["binary_delta_log_loss"]
    )
    regression_threshold = float(
        threshold_config["thresholds"]["standardized_regression_delta_mse"]
    )
    statuses = add_transport_statuses(
        signals, binary_threshold, regression_threshold
    )
    trace = add_trace_statuses(trace, binary_threshold)
    statuses = add_frozen_signal_agreement(statuses, roles_path.parent)
    roles = build_transport_roles(
        statuses,
        trace,
        frozen_roles,
        config,
        threshold_config,
        transport_config,
        list(transport_config["evaluation_splits"]),
    )
    overlap = subject_overlap_audit(frame, list(config["temporal_splits"]))
    integrity = build_integrity_audit(
        statuses,
        trace,
        performance,
        roles,
        overlap,
        config,
        transport_config,
    )
    gate = build_transport_gate(roles, integrity, transport_config)

    main_statuses = statuses.loc[statuses["target"].isin(MAIN_TARGETS)].copy()
    signal_agreement = (
        main_statuses.groupby(["evaluation_split", "target"], sort=True)
        .agg(
            block_rows=("block", "size"),
            status_agreement_fraction=("status_agreement", "mean"),
            transport_present=(
                "transport_status",
                lambda value: int(value.eq("present").sum()),
            ),
            transport_uncertain=(
                "transport_status",
                lambda value: int(value.eq("uncertain").sum()),
            ),
            transport_absent=(
                "transport_status",
                lambda value: int(value.eq("absent").sum()),
            ),
        )
        .reset_index()
    )
    role_agreement = (
        roles.groupby("evaluation_split", sort=True)
        .agg(
            role_rows=("block", "size"),
            empirical_role_agreement_fraction=("empirical_role_agreement", "mean"),
            transport_C=(
                "transport_empirical_role",
                lambda value: int(value.eq("C").sum()),
            ),
            transport_S=(
                "transport_empirical_role",
                lambda value: int(value.eq("S").sum()),
            ),
            transport_E=(
                "transport_empirical_role",
                lambda value: int(value.eq("E").sum()),
            ),
            transport_abstain=(
                "transport_empirical_role",
                lambda value: int(value.eq("abstain").sum()),
            ),
        )
        .reset_index()
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    statuses.to_csv(output_root / "block_signal_transport.csv", index=False)
    statuses.loc[
        statuses["target"].isin(transport_config["action_source_targets"])
    ].to_csv(output_root / "action_source_signal_transport.csv", index=False)
    trace.to_csv(output_root / "prior_action_trace_transport.csv", index=False)
    performance.to_csv(output_root / "full_model_transport_performance.csv", index=False)
    category_transport.to_csv(
        output_root / "categorical_level_transport.csv", index=False
    )
    roles.to_csv(output_root / "transport_dynamic_roles.csv", index=False)
    signal_agreement.to_csv(
        output_root / "signal_status_agreement_summary.csv", index=False
    )
    role_agreement.to_csv(
        output_root / "role_agreement_summary.csv", index=False
    )
    overlap.to_csv(output_root / "subject_overlap_audit.csv", index=False)
    (output_root / "transport_integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "transport_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    input_hashes = {
        str(path): sha256_file(path)
        for path in [
            transport_path,
            parent_path,
            threshold_path,
            roles_path,
            scaling_path,
            Path(str(transport_config.get("protocol", "MIMIC_ROLE_TRANSPORT_PROTOCOL.md"))),
        ]
    }
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "transport_config": transport_config,
        "effective_n_estimators": int(config["discovery"]["n_estimators"]),
        "effective_bootstraps": int(transport_config["bootstrap_resamples"]),
        "development_rows": int(
            frame["temporal_split"]
            .isin(transport_config["development_splits"])
            .sum()
        ),
        "evaluation_rows": {
            split: int(frame["temporal_split"].eq(split).sum())
            for split in transport_config["evaluation_splits"]
        },
        "validation_or_test_rows_used_for_fit": 0,
        "thresholds_or_roles_modified_during_run": False,
        "role_informed_effect_results_used": bool(
            transport_config.get("role_informed_effect_results_used", False)
        ),
        "input_sha256": input_hashes,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(integrity, indent=2))
    print(json.dumps(gate, indent=2))
    if not integrity["all_integrity_checks_pass"]:
        raise SystemExit("MIMIC role transport integrity audit failed")
    if not gate["transport_gate_pass"]:
        raise SystemExit("MIMIC role transport gate failed")


if __name__ == "__main__":
    main()
