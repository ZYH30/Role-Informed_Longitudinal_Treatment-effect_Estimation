#!/usr/bin/env python3
"""Reproduce the V3.1B formal-validation weight-stability failure analysis.

This is a post-hoc, read-only analysis of the frozen V3.1B validation.  It
writes a separate aggregate-only analysis bundle and never changes the frozen
candidate, checkpoints, thresholds, adjudication, or independent audits.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results/simulation/v31b_scb_development_v1"
TASK_KEYS = [
    "base_seed",
    "replication",
    "sentinel_id",
    "effect_cell",
    "source_scenario",
]
REFIT_KEYS = TASK_KEYS + ["deleted_source", "deleted_group"]
SLACK_COLUMNS = [
    "scb_balance_slack",
    "scb_clipping_slack",
    "scb_component_minimum_slack",
    "scb_ess_slack",
    "scb_overlap_slack",
]


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _binding_component(frame: pd.DataFrame) -> pd.Series:
    return (
        frame[SLACK_COLUMNS]
        .idxmin(axis=1)
        .str.removeprefix("scb_")
        .str.removesuffix("_slack")
    )


def _jump_summary(frame: pd.DataFrame) -> dict[str, Any]:
    binary_mean = float(frame["binary_jump"].mean())
    scb_mean = float(frame["scb_jump"].mean())
    return {
        "rows": int(len(frame)),
        "scb_nonzero_jump_rows": int(frame["scb_jump"].gt(1e-15).sum()),
        "binary_switch_rows": int(frame["binary_jump"].gt(0.5).sum()),
        "scb_mean_absolute_jump": scb_mean,
        "binary_mean_absolute_jump": binary_mean,
        "scb_to_binary_jump_ratio": (
            scb_mean / binary_mean if binary_mean > 0 else None
        ),
        "scb_absolute_jump_sum": float(frame["scb_jump"].sum()),
        "binary_absolute_jump_sum": float(frame["binary_jump"].sum()),
    }


def _summary_rows(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = [
        {"group_type": "overall", "group": "overall", **_jump_summary(frame)}
    ]
    for column, group_type in (
        ("deleted_source", "deleted_source"),
        ("source_scenario", "source_profile"),
        ("effect_cell", "effect_cell"),
        ("scb_full_state", "full_gate_state"),
        ("scb_weight_region", "scb_weight_region"),
    ):
        for group, subset in frame.groupby(column, sort=True, dropna=False):
            records.append(
                {
                    "group_type": group_type,
                    "group": str(group),
                    **_jump_summary(subset),
                }
            )
    return pd.DataFrame.from_records(records)


def analyze(results: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    candidate_dir = results / "validation_candidate"
    companion_dir = results / "validation_companion"
    audit_dir = results / "posthoc_audit"

    candidate = pd.read_csv(candidate_dir / "v31b_validation_inference.csv")
    candidate_refits = pd.read_csv(
        candidate_dir / "v31b_validation_refits.csv"
    )
    companion = pd.read_csv(companion_dir / "v31b_companion_inference.csv")
    companion_refits = pd.read_csv(
        companion_dir / "v31b_companion_refits.csv"
    )
    adjudication = _load_json(
        results / "validation_adjudication/v31b_validation_adjudication.json"
    )
    candidate_audit = _load_json(
        audit_dir / "validation_candidate_formal_independent_audit.json"
    )
    companion_audit = _load_json(
        audit_dir / "validation_companion_formal_independent_audit.json"
    )

    if len(candidate) != 48 or len(candidate_refits) != 1152:
        raise AssertionError("candidate formal row counts changed")
    if len(companion) != 96 or len(companion_refits) != 2304:
        raise AssertionError("companion formal row counts changed")
    if candidate.duplicated(TASK_KEYS).any():
        raise AssertionError("duplicate candidate task keys")
    if candidate_refits.duplicated(REFIT_KEYS).any():
        raise AssertionError("duplicate candidate refit keys")
    if companion.duplicated(TASK_KEYS + ["method"]).any():
        raise AssertionError("duplicate companion task-method keys")
    if companion_refits.duplicated(REFIT_KEYS + ["method"]).any():
        raise AssertionError("duplicate companion refit-method keys")
    if not candidate_audit["audit_pass"] or not companion_audit["audit_pass"]:
        raise AssertionError("formal independent audits must pass before RCA")
    failed_scientific = [
        key
        for key, passed in adjudication["scientific_checks"].items()
        if not bool(passed)
    ]
    if failed_scientific != ["weight_jump_vs_binary"]:
        raise AssertionError(
            f"unexpected frozen scientific failure set: {failed_scientific}"
        )

    candidate = candidate.copy()
    candidate_refits = candidate_refits.copy()
    candidate["scb_full_binding_component"] = _binding_component(candidate)
    candidate_refits["scb_refit_binding_component"] = _binding_component(
        candidate_refits
    )

    full = candidate[
        TASK_KEYS
        + [
            "source_gate_state",
            "source_outcome_weight",
            "scb_minimum_slack",
            "scb_full_binding_component",
        ]
    ].rename(
        columns={
            "source_gate_state": "scb_full_state",
            "source_outcome_weight": "scb_full_weight",
            "scb_minimum_slack": "scb_full_minimum_slack",
        }
    )
    binary = companion.loc[companion["method"].eq("v31a_binary")].copy()
    binary_refits = companion_refits.loc[
        companion_refits["method"].eq("v31a_binary")
    ].copy()
    binary_full = binary[
        TASK_KEYS + ["source_gate_state", "source_outcome_weight"]
    ].rename(
        columns={
            "source_gate_state": "binary_full_state",
            "source_outcome_weight": "binary_full_weight",
        }
    )
    binary_refit = binary_refits[
        REFIT_KEYS + ["source_gate_state", "source_outcome_weight"]
    ].rename(
        columns={
            "source_gate_state": "binary_refit_state",
            "source_outcome_weight": "binary_refit_weight",
        }
    )

    rows = candidate_refits.merge(full, on=TASK_KEYS, validate="many_to_one")
    rows = rows.merge(binary_refit, on=REFIT_KEYS, validate="one_to_one")
    rows = rows.merge(binary_full, on=TASK_KEYS, validate="many_to_one")
    rows["scb_jump"] = (
        rows["source_outcome_weight"] - rows["scb_full_weight"]
    ).abs()
    rows["binary_jump"] = (
        rows["binary_refit_weight"] - rows["binary_full_weight"]
    ).abs()
    rows["absolute_minimum_slack_change"] = (
        rows["scb_minimum_slack"] - rows["scb_full_minimum_slack"]
    ).abs()
    rows["scb_weight_region"] = np.select(
        [
            rows["scb_full_weight"].eq(0)
            & rows["source_outcome_weight"].eq(0),
            rows["scb_full_weight"].eq(0)
            & rows["source_outcome_weight"].gt(0),
            rows["scb_full_weight"].gt(0)
            & rows["source_outcome_weight"].eq(0),
            rows["scb_full_weight"].gt(0)
            & rows["source_outcome_weight"].gt(0),
        ],
        ["zero_to_zero", "activation", "deactivation", "both_positive"],
        default="unexpected",
    )
    if rows["scb_weight_region"].eq("unexpected").any():
        raise AssertionError("unexpected SCB weight sign")
    stored_jump_error = float(
        np.max(
            np.abs(
                rows["scb_jump"].to_numpy(dtype=float)
                - rows[
                    "source_outcome_weight_absolute_change_from_full"
                ].to_numpy(dtype=float)
            )
        )
    )
    if stored_jump_error > 1e-12:
        raise AssertionError("stored candidate jump does not reconstruct")

    overall = _jump_summary(rows)
    adjudicated_ratio = float(
        adjudication["metrics"]["weight_jump_ratio_vs_binary"]
    )
    if abs(overall["scb_to_binary_jump_ratio"] - adjudicated_ratio) > 1e-12:
        raise AssertionError("RCA jump ratio does not match frozen adjudication")

    binary_switch = rows.loc[rows["binary_jump"].gt(0.5)].copy()
    binary_stable = rows.loc[rows["binary_jump"].le(0.5)].copy()
    both_positive = rows.loc[
        rows["scb_weight_region"].eq("both_positive")
    ].copy()
    both_positive["saturation_transition"] = np.select(
        [
            np.isclose(both_positive["scb_full_weight"], 1.0)
            & np.isclose(both_positive["source_outcome_weight"], 1.0),
            np.isclose(both_positive["scb_full_weight"], 1.0)
            & ~np.isclose(both_positive["source_outcome_weight"], 1.0),
            ~np.isclose(both_positive["scb_full_weight"], 1.0)
            & np.isclose(both_positive["source_outcome_weight"], 1.0),
        ],
        ["saturated_to_saturated", "saturated_to_interior", "interior_to_saturated"],
        default="interior_to_interior",
    )

    region = {
        str(key): _jump_summary(frame)
        for key, frame in rows.groupby("scb_weight_region", sort=True)
    }
    saturation = {
        str(key): _jump_summary(frame)
        for key, frame in both_positive.groupby(
            "saturation_transition", sort=True
        )
    }
    boundary_scb_sum = float(binary_switch["scb_jump"].sum())
    boundary_binary_sum = float(binary_switch["binary_jump"].sum())
    stable_scb_sum = float(binary_stable["scb_jump"].sum())
    boundary_savings = boundary_binary_sum - boundary_scb_sum
    frozen_maximum_ratio = 0.75
    permitted_scb_sum = frozen_maximum_ratio * float(rows["binary_jump"].sum())
    required_reduction = float(rows["scb_jump"].sum()) - permitted_scb_sum

    scb_mean_square_jump = float(np.mean(np.square(rows["scb_jump"])))
    binary_mean_square_jump = float(np.mean(np.square(rows["binary_jump"])))
    tail_diagnostics: dict[str, Any] = {}
    for threshold in (0.50, 0.75, 0.90, 0.95, 0.99):
        scb_count = int(rows["scb_jump"].gt(threshold).sum())
        binary_count = int(rows["binary_jump"].gt(threshold).sum())
        tail_diagnostics[f"greater_than_{threshold:.2f}"] = {
            "scb_rows": scb_count,
            "binary_rows": binary_count,
            "scb_to_binary_count_ratio": (
                scb_count / binary_count if binary_count > 0 else None
            ),
        }

    task_comparison = candidate.merge(
        binary,
        on=TASK_KEYS,
        suffixes=("_scb", "_binary"),
        validate="one_to_one",
    )
    variance_metrics: dict[str, Any] = {}
    for column in (
        "refit_se",
        "refit_variance",
        "source_delete_group_variance",
        "target_delete_group_variance",
    ):
        scb_values = task_comparison[f"{column}_scb"].to_numpy(dtype=float)
        binary_values = task_comparison[f"{column}_binary"].to_numpy(dtype=float)
        variance_metrics[column] = {
            "scb_mean": float(scb_values.mean()),
            "binary_mean": float(binary_values.mean()),
            "ratio_of_means": float(scb_values.mean() / binary_values.mean()),
            "paired_mean_difference": float(np.mean(scb_values - binary_values)),
            "tasks_scb_lower": int(np.sum(scb_values < binary_values - 1e-15)),
            "tasks_equal_within_tolerance": int(
                np.sum(np.isclose(scb_values, binary_values, atol=1e-15, rtol=1e-12))
            ),
            "tasks_scb_higher": int(np.sum(scb_values > binary_values + 1e-15)),
        }

    full_pass = candidate.loc[candidate["source_gate_state"].eq("PASS")]
    binding_counts = {
        str(key): int(value)
        for key, value in full_pass[
            "scb_full_binding_component"
        ].value_counts().items()
    }
    binding_jump = (
        both_positive.groupby(
            ["scb_full_binding_component", "scb_refit_binding_component"],
            sort=True,
        )["scb_jump"]
        .agg(["size", "sum", "mean"])
        .reset_index()
        .sort_values("sum", ascending=False)
    )

    cross_boundary_ratio = boundary_scb_sum / boundary_binary_sum
    stable_exceeds_saved = stable_scb_sum > boundary_savings
    root_cause_supported = bool(
        cross_boundary_ratio <= frozen_maximum_ratio
        and stable_exceeds_saved
        and region["both_positive"]["scb_absolute_jump_sum"]
        > boundary_scb_sum
        and binding_counts.get("component_minimum", 0) >= 0.90 * len(full_pass)
    )

    report = {
        "stage": "V3.1B_Validation_Weight_Stability_Root_Cause_Analysis",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_validation_modified": False,
        "posthoc_analysis": True,
        "input_integrity": {
            "candidate_tasks": int(len(candidate)),
            "candidate_whole_pipeline_refits": int(len(candidate_refits)),
            "companion_task_method_rows": int(len(companion)),
            "companion_effect_refits": int(len(companion_refits)),
            "candidate_independent_audit_pass": bool(candidate_audit["audit_pass"]),
            "companion_independent_audit_pass": bool(companion_audit["audit_pass"]),
            "stored_jump_maximum_reconstruction_error": stored_jump_error,
            "adjudicated_jump_ratio_reproduced": True,
        },
        "frozen_outcome": {
            "failed_scientific_checks": failed_scientific,
            "passed_scientific_checks": int(
                sum(bool(value) for value in adjudication["scientific_checks"].values())
            ),
            "total_scientific_checks": int(len(adjudication["scientific_checks"])),
            "validation_development_pass": bool(
                adjudication["validation_development_pass"]
            ),
            "independent_confirmation_design_open": bool(
                adjudication["independent_confirmation_design_open"]
            ),
        },
        "overall_jump": {
            **overall,
            "frozen_maximum_ratio": frozen_maximum_ratio,
            "permitted_scb_absolute_jump_sum": permitted_scb_sum,
            "excess_scb_absolute_jump_sum": required_reduction,
            "fractional_reduction_needed_to_pass": (
                required_reduction / float(rows["scb_jump"].sum())
            ),
        },
        "boundary_decomposition": {
            "binary_switch_rows": int(len(binary_switch)),
            "binary_stable_rows": int(len(binary_stable)),
            "scb_nonzero_jump_rows": int(rows["scb_jump"].gt(1e-15).sum()),
            "scb_jump_sum_on_binary_switch_rows": boundary_scb_sum,
            "binary_jump_sum_on_switch_rows": boundary_binary_sum,
            "conditional_scb_to_binary_ratio_on_switch_rows": cross_boundary_ratio,
            "boundary_jump_savings": boundary_savings,
            "scb_jump_sum_on_binary_stable_rows": stable_scb_sum,
            "scb_nonzero_rows_when_binary_stable": int(
                binary_stable["scb_jump"].gt(1e-15).sum()
            ),
            "stable_region_added_jump_exceeds_boundary_savings": stable_exceeds_saved,
        },
        "scb_weight_regions": region,
        "positive_region_saturation_transitions": saturation,
        "margin_localization": {
            "full_fit_pass_tasks": int(len(full_pass)),
            "full_fit_pass_binding_component_counts": binding_counts,
            "both_positive_component_to_same_component_jump_sum": float(
                binding_jump.loc[
                    binding_jump["scb_full_binding_component"].eq(
                        "component_minimum"
                    )
                    & binding_jump["scb_refit_binding_component"].eq(
                        "component_minimum"
                    ),
                    "sum",
                ].sum()
            ),
            "jump_to_absolute_minimum_slack_change_pearson": float(
                rows["scb_jump"].corr(
                    rows["absolute_minimum_slack_change"], method="pearson"
                )
            ),
        },
        "utility_context": {
            "overall_rmse_ratio_vs_target_only": float(
                adjudication["metrics"]["overall_rmse_ratio_vs_target_only"]
            ),
            "overall_rmse_ratio_vs_binary": float(
                adjudication["metrics"]["overall_rmse_ratio_vs_binary"]
            ),
            "calibration_loss_ratio_vs_binary": float(
                adjudication["metrics"]["calibration_loss_ratio_vs_binary"]
            ),
        },
        "alternative_stability_diagnostics_posthoc": {
            "status": (
                "exploratory_after_frozen_adjudication; does not replace the "
                "failed prespecified mean-absolute-jump Gate"
            ),
            "scb_mean_squared_jump": scb_mean_square_jump,
            "binary_mean_squared_jump": binary_mean_square_jump,
            "mean_squared_jump_ratio_vs_binary": (
                scb_mean_square_jump / binary_mean_square_jump
            ),
            "root_mean_squared_jump_ratio_vs_binary": float(
                np.sqrt(scb_mean_square_jump / binary_mean_square_jump)
            ),
            "tail_jump_counts": tail_diagnostics,
            "task_level_variance_metrics": variance_metrics,
            "scb_finite_v_coverage": float(
                candidate["finite_v_covered"].astype(bool).mean()
            ),
            "binary_finite_v_coverage": float(
                binary["finite_v_covered"].astype(bool).mean()
            ),
            "variance_relevant_stability_improved": bool(
                scb_mean_square_jump < binary_mean_square_jump
                and tail_diagnostics["greater_than_0.75"][
                    "scb_to_binary_count_ratio"
                ]
                < 1.0
                and variance_metrics["refit_variance"]["ratio_of_means"] < 1.0
                and variance_metrics["source_delete_group_variance"][
                    "ratio_of_means"
                ]
                < 1.0
            ),
        },
        "root_cause_adjudication": {
            "cross_boundary_amplitude_reduced_below_frozen_ratio": bool(
                cross_boundary_ratio <= frozen_maximum_ratio
            ),
            "positive_region_jump_exceeds_cross_boundary_scb_jump": bool(
                region["both_positive"]["scb_absolute_jump_sum"]
                > boundary_scb_sum
            ),
            "component_equivalence_margin_is_dominant_full_fit_binder": bool(
                binding_counts.get("component_minimum", 0) >= 0.90 * len(full_pass)
            ),
            "within_pass_margin_instability_supported": root_cause_supported,
            "interpretation": (
                "SCB reduced the amplitude of rows where the binary rule switched, "
                "but delete-group perturbations created more frequent and sometimes "
                "large weight changes while both full and refit remained positive. "
                "The added within-PASS variation exceeded the boundary savings; the "
                "component-equivalence minimum margin was the dominant binder."
            ),
        },
        "methodological_constraints_after_failure": {
            "do_not_relax_frozen_weight_jump_gate": True,
            "do_not_reuse_validation_as_confirmation": True,
            "do_not_lock_full_fit_weight_during_refits": True,
            "preserve_nonpass_zero_weight": True,
            "preserve_target_only_transition_basis_and_evaluation": True,
            "future_development_must_target_within_pass_refit_stability": True,
            "original_l1_gate_failure_must_remain_disclosed": True,
            "fresh_confirmation_may_use_a_prespecified_graded_evidence_hierarchy": True,
        },
    }

    diagnostic_columns = REFIT_KEYS + [
        "scb_full_state",
        "source_gate_state",
        "binary_full_state",
        "binary_refit_state",
        "scb_full_weight",
        "source_outcome_weight",
        "binary_full_weight",
        "binary_refit_weight",
        "scb_jump",
        "binary_jump",
        "scb_weight_region",
        "source_gate_switched_from_full",
        "scb_full_minimum_slack",
        "scb_minimum_slack",
        "absolute_minimum_slack_change",
        "scb_full_binding_component",
        "scb_refit_binding_component",
    ]
    diagnostics = rows[diagnostic_columns].copy()
    summary = _summary_rows(rows)
    return diagnostics, summary, _json_value(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS / "posthoc_analysis/v31b_validation_failure",
    )
    args = parser.parse_args()
    results = args.results.resolve()
    output = args.output.resolve()
    if ROOT not in output.parents:
        raise ValueError("output must remain inside the project")
    output.mkdir(parents=True, exist_ok=True)
    diagnostics, summary, report = analyze(results)
    diagnostics.to_csv(output / "refit_jump_diagnostics.csv", index=False)
    summary.to_csv(output / "jump_group_summary.csv", index=False)
    (output / "root_cause_metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["root_cause_adjudication"], indent=2))


if __name__ == "__main__":
    main()
