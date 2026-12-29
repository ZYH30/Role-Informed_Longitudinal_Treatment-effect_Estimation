#!/usr/bin/env python3
"""Action-only within-era propensity capacity audit for incremental moments."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_mimic_dynamic_role_readiness import load_panel
from scripts.run_mimic_incremental_nuisance_diagnostic import (
    crossfit_action_prediction,
    diagnostic_row,
    incremental_moments,
    shared_subject_folds,
)
from scripts.run_mimic_role_transport_audit import (
    fixed_and_full_features,
    load_json,
    sha256_file,
    subject_overlap_audit,
)


def select_smallest_validation_capacity(
    capacity_results: dict[str, dict[str, object]], capacities: list[int]
) -> int | None:
    for capacity in sorted(capacities):
        result = capacity_results[str(capacity)]
        if bool(result["selection_gate_pass"]):
            return capacity
    return None


def fit_capacity_grid(
    frame: pd.DataFrame,
    config: dict[str, object],
    capacity_config: dict[str, object],
    features: list[str],
) -> tuple[
    dict[tuple[str, str, int, str], np.ndarray],
    dict[tuple[str, str, int], pd.DataFrame],
    dict[tuple[str, str, int], pd.DataFrame],
    pd.DataFrame,
]:
    splits = list(capacity_config["evaluation_splits"])
    stages = [int(value) for value in config["decision_indices"]]
    seed_base = int(config["discovery"]["seed"]) + 4200000
    bounds = [float(value) for value in capacity_config["propensity_clip"]]
    fold_maps = {
        split: shared_subject_folds(
            frame.loc[frame["temporal_split"].eq(split)],
            stages,
            int(capacity_config["folds"]),
            seed_base + 1800000 + 10000 * split_index,
        )
        for split_index, split in enumerate(splits)
    }
    predictions: dict[tuple[str, str, int, str], np.ndarray] = {}
    evaluation_frames: dict[tuple[str, str, int], pd.DataFrame] = {}
    training_frames: dict[tuple[str, str, int], pd.DataFrame] = {}
    diagnostic_rows: list[dict[str, object]] = []
    action_target_name = str(capacity_config.get("action_target_name", "union"))
    for capacity in capacity_config["capacities"]:
        scheme = f"trees_{int(capacity)}"
        capacity_model_config = copy.deepcopy(config)
        capacity_model_config["discovery"]["n_estimators"] = int(capacity)
        for split_index, split in enumerate(splits):
            split_frame = frame.loc[frame["temporal_split"].eq(split)].copy()
            for stage in stages:
                evaluation = split_frame.loc[
                    split_frame["decision_index"].eq(stage)
                ].copy()
                prediction = crossfit_action_prediction(
                    evaluation,
                    features,
                    str(capacity_config["action_target"]),
                    fold_maps[split],
                    capacity_model_config,
                    seed_base
                    + 2000000
                    + 100000 * stage
                    + 1000 * split_index,
                )
                prediction = np.clip(prediction, bounds[0], bounds[1])
                predictions[(scheme, split, stage, action_target_name)] = prediction
                evaluation_frames[(scheme, split, stage)] = evaluation
                training_frames[(scheme, split, stage)] = evaluation
                diagnostic_rows.append(
                    diagnostic_row(
                        evaluation[str(capacity_config["action_target"])].to_numpy(
                            dtype=np.int8
                        ),
                        prediction,
                        scheme,
                        split,
                        stage,
                        action_target_name,
                        len(evaluation),
                    )
                )
        print(f"capacity={capacity} within-era cross-fit complete", flush=True)
    return (
        predictions,
        evaluation_frames,
        training_frames,
        pd.DataFrame(diagnostic_rows),
    )


def baseline_reproduction_audit(
    diagnostics: pd.DataFrame,
    moments: pd.DataFrame,
    baseline_root: Path,
    action_target_name: str = "union",
) -> dict[str, float]:
    baseline_diagnostics = pd.read_csv(
        baseline_root / "propensity_scheme_diagnostics.csv"
    )
    baseline_diagnostics = baseline_diagnostics.loc[
        baseline_diagnostics["scheme"].eq("within_era_crossfit")
        & baseline_diagnostics["action_target"].eq(action_target_name),
        [
            "evaluation_split",
            "decision_index",
            "predicted_rate",
            "logloss",
            "brier",
            "auc",
        ],
    ]
    current_diagnostics = diagnostics.loc[
        diagnostics["scheme"].eq("trees_40"),
        [
            "evaluation_split",
            "decision_index",
            "predicted_rate",
            "logloss",
            "brier",
            "auc",
        ],
    ]
    merged_diagnostics = current_diagnostics.merge(
        baseline_diagnostics,
        on=["evaluation_split", "decision_index"],
        suffixes=("_current", "_baseline"),
        validate="one_to_one",
    )
    diagnostic_columns = ["predicted_rate", "logloss", "brier", "auc"]
    diagnostic_difference = max(
        float(
            np.max(
                np.abs(
                    merged_diagnostics[f"{column}_current"]
                    - merged_diagnostics[f"{column}_baseline"]
                )
            )
        )
        for column in diagnostic_columns
    )

    baseline_moments = pd.read_csv(
        baseline_root / "incremental_feature_moments.csv"
    )
    baseline_moments = baseline_moments.loc[
        baseline_moments["scheme"].eq("within_era_crossfit"),
        [
            "evaluation_split",
            "decision_index",
            "delta",
            "feature",
            "evaluable",
            "normalized_moment",
        ],
    ]
    current_moments = moments.loc[
        moments["scheme"].eq("trees_40"),
        [
            "evaluation_split",
            "decision_index",
            "delta",
            "feature",
            "evaluable",
            "normalized_moment",
        ],
    ]
    merged_moments = current_moments.merge(
        baseline_moments,
        on=["evaluation_split", "decision_index", "delta", "feature"],
        suffixes=("_current", "_baseline"),
        validate="one_to_one",
    )
    if not merged_moments["evaluable_current"].eq(
        merged_moments["evaluable_baseline"]
    ).all():
        raise AssertionError("40-tree baseline evaluability changed")
    evaluable = merged_moments["evaluable_current"]
    moment_difference = float(
        np.max(
            np.abs(
                merged_moments.loc[evaluable, "normalized_moment_current"]
                - merged_moments.loc[evaluable, "normalized_moment_baseline"]
            )
        )
    )
    return {
        "tree40_diagnostic_maximum_absolute_difference_vs_v1": (
            diagnostic_difference
        ),
        "tree40_moment_maximum_absolute_difference_vs_v1": moment_difference,
    }


def build_capacity_results(
    diagnostics: pd.DataFrame,
    moment_summary: pd.DataFrame,
    intercepts: pd.DataFrame,
    weights: pd.DataFrame,
    capacity_config: dict[str, object],
) -> dict[str, dict[str, object]]:
    thresholds = capacity_config["thresholds"]
    selection_split = str(capacity_config["selection_split"])
    stability_split = str(capacity_config["stability_split"])
    output: dict[str, dict[str, object]] = {}
    for capacity in capacity_config["capacities"]:
        scheme = f"trees_{int(capacity)}"
        result: dict[str, object] = {"scheme": scheme, "splits": {}}
        for split in capacity_config["evaluation_splits"]:
            performance = diagnostics.loc[
                diagnostics["scheme"].eq(scheme)
                & diagnostics["evaluation_split"].eq(split)
            ]
            moments = moment_summary.loc[
                moment_summary["scheme"].eq(scheme)
                & moment_summary["evaluation_split"].eq(split)
            ]
            intercept = intercepts.loc[
                intercepts["scheme"].eq(scheme)
                & intercepts["evaluation_split"].eq(split)
            ]
            terminal = weights.loc[
                weights["scheme"].eq(scheme)
                & weights["evaluation_split"].eq(split)
                & weights["scope"].eq("landmark_terminal")
            ]
            values = {
                "maximum_feature_absolute_moment_p95": float(
                    moments["absolute_moment_p95"].max()
                ),
                "maximum_feature_absolute_moment": float(
                    moments["absolute_moment_maximum"].max()
                ),
                "maximum_absolute_intercept_moment": float(
                    intercept["absolute_normalized_intercept_moment"].max()
                ),
                "maximum_logloss": float(performance["logloss"].max()),
                "maximum_brier": float(performance["brier"].max()),
                "minimum_terminal_incremental_ess_fraction": float(
                    terminal["ess_fraction"].min()
                ),
            }
            checks = {
                "feature_moment_p95": values[
                    "maximum_feature_absolute_moment_p95"
                ]
                <= float(thresholds["maximum_feature_absolute_moment_p95"]),
                "feature_moment_maximum": values[
                    "maximum_feature_absolute_moment"
                ]
                <= float(thresholds["maximum_feature_absolute_moment"]),
                "intercept_moment": values[
                    "maximum_absolute_intercept_moment"
                ]
                <= float(thresholds["maximum_absolute_intercept_moment"]),
                "logloss": values["maximum_logloss"]
                <= float(thresholds["maximum_logloss"]),
                "brier": values["maximum_brier"]
                <= float(thresholds["maximum_brier"]),
                "terminal_ess": values[
                    "minimum_terminal_incremental_ess_fraction"
                ]
                >= float(thresholds["minimum_terminal_incremental_ess_fraction"]),
            }
            result["splits"][split] = {
                **values,
                "checks": checks,
                "gate_pass": bool(all(checks.values())),
            }
        result["selection_gate_pass"] = bool(
            result["splits"][selection_split]["gate_pass"]
        )
        result["stability_gate_pass"] = bool(
            result["splits"][stability_split]["gate_pass"]
        )
        output[str(int(capacity))] = result
    return output


def build_integrity_audit(
    diagnostics: pd.DataFrame,
    moments: pd.DataFrame,
    moment_summary: pd.DataFrame,
    intercepts: pd.DataFrame,
    weights: pd.DataFrame,
    overlap: pd.DataFrame,
    config: dict[str, object],
    capacity_config: dict[str, object],
    features: list[str],
    reproduction: dict[str, float],
) -> dict[str, object]:
    capacities = len(capacity_config["capacities"])
    splits = len(capacity_config["evaluation_splits"])
    stages = len(config["decision_indices"])
    deltas = len(capacity_config["deltas"])
    numeric_features = int(
        moments[["feature"]].drop_duplicates().shape[0]
    )
    expected_diagnostics = capacities * splits * stages
    expected_groups = capacities * splits * stages * deltas
    expected_moments = expected_groups * numeric_features
    expected_weights = capacities * splits * deltas * (stages + 1)
    checks = {
        "diagnostic_rows": len(diagnostics),
        "expected_diagnostic_rows": expected_diagnostics,
        "diagnostic_duplicate_keys": int(
            diagnostics.duplicated(
                ["scheme", "evaluation_split", "decision_index"]
            ).sum()
        ),
        "diagnostic_numeric_finite": bool(
            np.isfinite(
                diagnostics[["logloss", "brier", "auc", "predicted_rate"]].to_numpy(
                    dtype=float
                )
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
        "moment_summary_rows": len(moment_summary),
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
        "numeric_feature_count": numeric_features,
        "full_feature_count": len(features),
        "maximum_subject_overlap": int(overlap["overlapping_subjects"].max()),
        "outcome_columns_used": list(capacity_config["outcome_columns_used"]),
        **reproduction,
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
        and checks["maximum_subject_overlap"] == 0
        and not checks["outcome_columns_used"]
        and reproduction[
            "tree40_diagnostic_maximum_absolute_difference_vs_v1"
        ]
        <= 1e-12
        and reproduction["tree40_moment_maximum_absolute_difference_vs_v1"]
        <= 1e-12
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/mimic_propensity_capacity_v1.json"
    )
    parser.add_argument(
        "--output-root",
        default="results/mimic_dynamic_roles/propensity_capacity_v1",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    capacity_path = Path(args.config)
    capacity_config = load_json(capacity_path)
    parent_path = Path(str(capacity_config["parent_config"]))
    diagnostic_path = Path(str(capacity_config["diagnostic_config"]))
    baseline_root = Path(str(capacity_config["baseline_results"]))
    config = load_json(parent_path)
    _, features = fixed_and_full_features(config)
    frame, missing = load_panel(config)
    if missing:
        raise AssertionError(f"missing configured columns: {missing}")
    predictions, evaluation_frames, training_frames, diagnostics = fit_capacity_grid(
        frame, config, capacity_config, features
    )
    moment_config = {
        "schemes": {
            f"trees_{int(capacity)}": "within-era grouped cross-fit"
            for capacity in capacity_config["capacities"]
        },
        "evaluation_splits": capacity_config["evaluation_splits"],
        "deltas": capacity_config["deltas"],
        "action_targets": {
            str(capacity_config.get("action_target_name", "union")): str(
                capacity_config["action_target"]
            )
        },
        "primary_action_target": str(
            capacity_config.get("action_target_name", "union")
        ),
    }
    moments, moment_summary, intercepts, weights = incremental_moments(
        predictions,
        evaluation_frames,
        training_frames,
        config,
        moment_config,
        features,
    )
    reproduction = baseline_reproduction_audit(
        diagnostics,
        moments,
        baseline_root,
        str(capacity_config.get("action_target_name", "union")),
    )
    overlap = subject_overlap_audit(frame, list(config["temporal_splits"]))
    integrity = build_integrity_audit(
        diagnostics,
        moments,
        moment_summary,
        intercepts,
        weights,
        overlap,
        config,
        capacity_config,
        features,
        reproduction,
    )
    capacity_results = build_capacity_results(
        diagnostics, moment_summary, intercepts, weights, capacity_config
    )
    selected = select_smallest_validation_capacity(
        capacity_results, [int(value) for value in capacity_config["capacities"]]
    )
    stability = bool(
        selected is not None
        and capacity_results[str(selected)]["stability_gate_pass"]
    )
    gate = {
        "integrity_pass": bool(integrity["all_integrity_checks_pass"]),
        "capacity_results": capacity_results,
        "selected_minimum_validation_capacity": selected,
        "selected_capacity_test_stability_pass": stability,
        "capacity_gate_pass": bool(
            integrity["all_integrity_checks_pass"]
            and selected is not None
            and stability
        ),
        "test_used_for_capacity_selection": False,
        "outcome_used_for_capacity_selection": False,
        "clinical_role_effect_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(output_root / "capacity_propensity_diagnostics.csv", index=False)
    moments.to_csv(output_root / "capacity_feature_moments.csv", index=False)
    moment_summary.to_csv(output_root / "capacity_moment_summary.csv", index=False)
    intercepts.to_csv(output_root / "capacity_intercept_moments.csv", index=False)
    weights.to_csv(output_root / "capacity_weight_diagnostics.csv", index=False)
    overlap.to_csv(output_root / "subject_overlap_audit.csv", index=False)
    (output_root / "capacity_integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "capacity_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "capacity_config": capacity_config,
        "full_history_feature_count": len(features),
        "patient_level_predictions_persisted": False,
        "outcome_columns_used": [],
        "input_sha256": {
            str(path): sha256_file(path)
            for path in [
                capacity_path,
                parent_path,
                diagnostic_path,
                Path(
                    str(
                        capacity_config.get(
                            "protocol", "MIMIC_PROPENSITY_CAPACITY_PROTOCOL.md"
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
        raise SystemExit("propensity capacity audit integrity failed")


if __name__ == "__main__":
    main()
