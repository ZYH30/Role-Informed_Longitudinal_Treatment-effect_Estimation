#!/usr/bin/env python3
"""Audit and summarize a completed fixed-target propensity benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roles.dynamic_role_learner import stage_candidates, treatment_history


NORMAL_975 = 1.959963984540054


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(data: pd.DataFrame, columns: list[str]) -> bool:
    return bool(np.isfinite(data[columns].to_numpy(dtype=float)).all())


def table_check(
    data: pd.DataFrame,
    expected_rows: int,
    keys: list[str],
    required_numeric: list[str],
    replications: int,
) -> dict[str, object]:
    per_positivity = data.groupby("positivity")["replication"].nunique().to_dict()
    result = {
        "rows": int(len(data)),
        "expected_rows": int(expected_rows),
        "row_count_pass": bool(len(data) == expected_rows),
        "duplicate_keys": int(data.duplicated(keys).sum()),
        "required_numeric_finite": finite(data, required_numeric),
        "replications_per_positivity": {
            str(key): int(value) for key, value in per_positivity.items()
        },
    }
    result["pass"] = bool(
        result["row_count_pass"]
        and result["duplicate_keys"] == 0
        and result["required_numeric_finite"]
        and all(value == replications for value in per_positivity.values())
    )
    return result


def integrity_audit(root: Path) -> dict[str, object]:
    manifest = load_json(root / "run_manifest.json")
    fixed_config = manifest["config"]
    dgp_config = load_json(PROJECT_ROOT / str(fixed_config["known_graph_config"]))
    gate = load_json(root / "fixed_target_gate.json")
    replications = int(manifest["effective_replications"])
    positivity_levels = list(dgp_config["positivity_strengths"])
    n_positivity = len(positivity_levels)
    n_g = len(fixed_config["g_panels"])
    n_q = len(fixed_config["q_panels"])
    n_delta = len(fixed_config["deltas"])
    n_target = n_delta + 1
    n_stage = int(dgp_config["stages"])

    estimates = pd.read_csv(root / "replicate_estimates.csv")
    weights = pd.read_csv(root / "weight_diagnostics_by_replication.csv")
    propensity = pd.read_csv(root / "propensity_diagnostics.csv")
    moments = pd.read_csv(root / "weighted_moment_diagnostics.csv")
    roles = pd.read_csv(root / "learned_role_assignments.csv")
    recovery = pd.read_csv(root / "role_recovery_by_replication.csv")

    tables = {
        "replicate_estimates.csv": table_check(
            estimates,
            n_positivity
            * replications
            * (n_q + n_g + n_g * n_q)
            * n_target,
            [
                "positivity",
                "replication",
                "target",
                "estimator",
                "g_panel",
                "q_panel",
            ],
            ["estimate", "se", "ci_lower", "ci_upper"],
            replications,
        ),
        "weight_diagnostics_by_replication.csv": table_check(
            weights,
            n_positivity * replications * n_g * n_delta,
            ["positivity", "replication", "g_panel", "delta"],
            [
                "mean",
                "sd",
                "minimum",
                "p01",
                "p50",
                "p95",
                "p99",
                "maximum",
                "ess",
                "ess_fraction",
                "top_1pct_weight_share",
            ],
            replications,
        ),
        "propensity_diagnostics.csv": table_check(
            propensity,
            n_positivity * replications * n_g * n_stage,
            ["positivity", "replication", "g_panel", "decision_time"],
            [
                "log_loss",
                "brier",
                "observed_rate",
                "predicted_rate",
                "calibration_in_the_large",
            ],
            replications,
        ),
        "weighted_moment_diagnostics.csv": table_check(
            moments,
            n_positivity * replications * n_g * n_delta * n_stage * 2,
            [
                "positivity",
                "replication",
                "g_panel",
                "delta",
                "decision_time",
                "variable",
            ],
            ["estimate", "truth", "error"],
            replications,
        ),
        "learned_role_assignments.csv": table_check(
            roles,
            n_positivity
            * replications
            * 2
            * sum(
                len(values) + len(treatment_history(stage))
                for stage, values in stage_candidates().items()
            ),
            ["positivity", "replication", "mode", "decision_time", "variable"],
            ["confidence"],
            replications,
        ),
        "role_recovery_by_replication.csv": table_check(
            recovery,
            n_positivity * replications * 2,
            ["positivity", "replication", "mode"],
            ["macro_f1", "accuracy", "abstention_rate", "history_only_violations"],
            replications,
        ),
    }

    contrast = estimates["target"].eq("fixed_delta_2_minus_delta_0.5")
    estimate_structural_missing = bool(
        estimates["delta"].isna().eq(contrast).all()
        and estimates["q_working_mse"]
        .isna()
        .eq(estimates["estimator"].eq("ipw_ht"))
        .all()
    )
    role_signal_columns = [
        "treatment_selection_probability",
        "outcome_selection_probability",
        "terminal_outcome_selection_probability",
        "next_state_selection_probability",
        "descendant_selection_probability",
        "full_treatment_t",
        "full_outcome_t",
        "full_state_t",
        "full_descendant_t",
    ]
    past_action = roles["temporal_status"].eq("past_action")
    role_structural_missing = bool(
        roles[role_signal_columns].isna().all(axis=1).eq(past_action).all()
        and roles["abstention_reason"]
        .notna()
        .eq(roles["role"].eq("abstain"))
        .all()
        and finite(roles.loc[~past_action], role_signal_columns)
    )
    summary_replications = pd.read_csv(root / "estimator_performance_summary.csv")[
        "replications"
    ]
    weight_summary_replications = pd.read_csv(root / "weight_diagnostics_summary.csv")[
        "replications"
    ]
    summary_complete = bool(
        summary_replications.eq(replications).all()
        and weight_summary_replications.eq(replications).all()
    )
    all_checks = bool(
        all(entry["pass"] for entry in tables.values())
        and estimate_structural_missing
        and role_structural_missing
        and summary_complete
        and manifest["target_invariant_to_g_panel"] is True
        and gate["all_fixed_target_gates_pass"] is True
    )
    return {
        "all_integrity_checks_pass": all_checks,
        "all_prespecified_method_gates_pass": bool(
            gate["all_fixed_target_gates_pass"]
        ),
        "target_invariant_to_g_panel": bool(
            manifest["target_invariant_to_g_panel"]
        ),
        "positivity_levels": positivity_levels,
        "replications_per_level": replications,
        "tables": tables,
        "structural_missingness": {
            "estimate_fields_pass": estimate_structural_missing,
            "role_fields_pass": role_structural_missing,
        },
        "summary_replication_counts_pass": summary_complete,
    }


def summarize_propensity(data: pd.DataFrame) -> pd.DataFrame:
    work = data.copy()
    work["absolute_calibration_in_the_large"] = work[
        "calibration_in_the_large"
    ].abs()
    return (
        work.groupby(["positivity", "g_panel"], as_index=False)
        .agg(
            mean_log_loss=("log_loss", "mean"),
            mean_brier=("brier", "mean"),
            mean_absolute_calibration=("absolute_calibration_in_the_large", "mean"),
            maximum_absolute_calibration=("absolute_calibration_in_the_large", "max"),
            replications=("replication", "nunique"),
            stage_replication_rows=("replication", "size"),
        )
        .sort_values(["positivity", "mean_log_loss"])
    )


def summarize_moments(data: pd.DataFrame) -> pd.DataFrame:
    work = data.copy()
    work["absolute_error"] = work["error"].abs()
    work["squared_error"] = np.square(work["error"])
    return (
        work.groupby(["positivity", "g_panel", "delta"], as_index=False)
        .agg(
            moment_rmse=("squared_error", lambda value: float(np.sqrt(value.mean()))),
            moment_mae=("absolute_error", "mean"),
            maximum_absolute_error=("absolute_error", "max"),
            replications=("replication", "nunique"),
            moment_rows=("error", "size"),
        )
        .sort_values(["positivity", "delta", "moment_rmse"])
    )


def paired_weight_summaries(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["positivity", "replication", "delta"]
    for reference_panel in ("instrument_enriched", "all_observed", "true_full_g"):
        reference = data.loc[
            data["g_panel"].eq(reference_panel),
            keys + ["ess_fraction", "maximum", "top_1pct_weight_share"],
        ].rename(
            columns={
                "ess_fraction": "reference_ess_fraction",
                "maximum": "reference_maximum",
                "top_1pct_weight_share": "reference_top_1pct_weight_share",
            }
        )
        paired = data.merge(reference, on=keys, how="left", validate="many_to_one")
        paired["ess_difference"] = (
            paired["ess_fraction"] - paired["reference_ess_fraction"]
        )
        paired["maximum_weight_difference"] = (
            paired["maximum"] - paired["reference_maximum"]
        )
        paired["top_1pct_share_difference"] = (
            paired["top_1pct_weight_share"]
            - paired["reference_top_1pct_weight_share"]
        )
        for group_key, group in paired.groupby(
            ["positivity", "g_panel", "delta"], sort=True
        ):
            ess_difference = group["ess_difference"]
            ess_se = float(ess_difference.std(ddof=1) / np.sqrt(len(group)))
            ess_mean = float(ess_difference.mean())
            rows.append(
                {
                    "reference_panel": reference_panel,
                    "positivity": group_key[0],
                    "g_panel": group_key[1],
                    "delta": group_key[2],
                    "mean_paired_ess_fraction_difference": ess_mean,
                    "paired_ess_difference_se": ess_se,
                    "paired_ess_ci_lower": ess_mean - NORMAL_975 * ess_se,
                    "paired_ess_ci_upper": ess_mean + NORMAL_975 * ess_se,
                    "mean_paired_maximum_weight_difference": float(
                        group["maximum_weight_difference"].mean()
                    ),
                    "mean_paired_top_1pct_share_difference": float(
                        group["top_1pct_share_difference"].mean()
                    ),
                    "replications": int(len(group)),
                }
            )
    return pd.DataFrame(rows)


def paired_value_summaries(
    estimates: pd.DataFrame, truth: pd.DataFrame
) -> pd.DataFrame:
    target = "fixed_delta_2_minus_delta_0.5"
    truth_value = float(truth.loc[truth["target"].eq(target), "truth"].iloc[0])
    work = estimates.loc[
        estimates["target"].eq(target)
        & estimates["estimator"].eq("sdr")
        & estimates["q_panel"].eq("oracle_q")
    ].copy()
    keys = ["positivity", "replication"]
    rows: list[dict[str, object]] = []
    for reference_panel in ("instrument_enriched", "oracle_adjustment", "true_full_g"):
        reference = work.loc[
            work["g_panel"].eq(reference_panel), keys + ["estimate"]
        ].rename(columns={"estimate": "reference_estimate"})
        paired = work.merge(reference, on=keys, how="left", validate="many_to_one")
        paired["estimate_difference"] = (
            paired["estimate"] - paired["reference_estimate"]
        )
        paired["absolute_error_difference"] = (
            (paired["estimate"] - truth_value).abs()
            - (paired["reference_estimate"] - truth_value).abs()
        )
        paired["squared_error_difference"] = (
            np.square(paired["estimate"] - truth_value)
            - np.square(paired["reference_estimate"] - truth_value)
        )
        for group_key, group in paired.groupby(["positivity", "g_panel"], sort=True):
            difference = group["estimate_difference"]
            difference_se = float(difference.std(ddof=1) / np.sqrt(len(group)))
            mean = float(difference.mean())
            rows.append(
                {
                    "reference_panel": reference_panel,
                    "positivity": group_key[0],
                    "g_panel": group_key[1],
                    "mean_paired_estimate_difference": mean,
                    "paired_difference_se": difference_se,
                    "paired_difference_ci_lower": mean - NORMAL_975 * difference_se,
                    "paired_difference_ci_upper": mean + NORMAL_975 * difference_se,
                    "mean_absolute_error_difference": float(
                        group["absolute_error_difference"].mean()
                    ),
                    "mean_squared_error_difference": float(
                        group["squared_error_difference"].mean()
                    ),
                    "replications": int(len(group)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        default="results/simulation/fixed_target_propensity_v1",
    )
    args = parser.parse_args()
    root = Path(args.result_root)

    audit = integrity_audit(root)
    propensity = pd.read_csv(root / "propensity_diagnostics.csv")
    moments = pd.read_csv(root / "weighted_moment_diagnostics.csv")
    weights = pd.read_csv(root / "weight_diagnostics_by_replication.csv")
    estimates = pd.read_csv(root / "replicate_estimates.csv")
    truth = pd.read_csv(root / "fixed_target_truth.csv")
    performance = pd.read_csv(root / "estimator_performance_summary.csv")

    summarize_propensity(propensity).to_csv(
        root / "propensity_performance_summary.csv", index=False
    )
    summarize_moments(moments).to_csv(
        root / "weighted_moment_error_summary.csv", index=False
    )
    paired_weight_summaries(weights).to_csv(
        root / "paired_weight_comparisons.csv", index=False
    )
    paired_value_summaries(estimates, truth).to_csv(
        root / "paired_value_comparisons.csv", index=False
    )
    performance.loc[
        performance["target"].eq("fixed_delta_2_minus_delta_0.5")
        & performance["estimator"].eq("sdr")
    ].to_csv(root / "robustness_grid_summary.csv", index=False)
    (root / "fixed_target_integrity_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    if not audit["all_integrity_checks_pass"]:
        raise SystemExit("fixed-target integrity audit failed")


if __name__ == "__main__":
    main()
