#!/usr/bin/env python3
"""Run the frozen V3 Stage-2l factorized shared-action adjudication."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
import time
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v3_stage2e_positive_riesz_pilot import (  # noqa: E402
    TARGET,
    _summarize_estimates,
    load_json,
    sha256,
)
from scripts.run_v3_stage2k_bounded_marginal_drdq import (  # noqa: E402
    _replication_inner as stage2k_replication_inner,
)


PRIMARY = "factorized_shared_action"
ACTION_ANCHOR = "shallow_slearner"


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    """Execute the unchanged Stage-2k engine, retaining adjudication outputs."""
    with threadpool_limits(limits=1):
        result = stage2k_replication_inner(payload)
    result["estimates"] = [
        row
        for row in result["estimates"]
        if str(row["method_family"]) == "manual_propensity"
        or str(row["base_method"]) in {PRIMARY, ACTION_ANCHOR}
    ]
    result["q_diagnostics"] = [
        row
        for row in result["q_diagnostics"]
        if str(row["method"]) in {PRIMARY, ACTION_ANCHOR}
    ]
    result["fit_diagnostics"] = [
        row
        for row in result["fit_diagnostics"]
        if str(row["method"]) in {PRIMARY, ACTION_ANCHOR}
    ]
    return result


def _reference_errors(
    estimates: pd.DataFrame,
    comparison: pd.DataFrame,
    cell: str,
) -> np.ndarray:
    reference = str(
        comparison.loc[
            comparison["cell_id"].eq(cell), "strongest_feasible_method"
        ].iloc[0]
    )
    rows = estimates.loc[
        estimates["cell_id"].eq(cell)
        & estimates["target"].eq(TARGET)
        & estimates["estimator"].eq("sdr")
        & estimates["base_method"].eq(reference)
    ].sort_values("replication")
    return rows["error"].to_numpy(dtype=float)


def _bootstrap_summary(
    estimates: pd.DataFrame,
    comparison: pd.DataFrame,
    q_diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Paired cell-stratified bootstrap with the frozen selected envelope."""
    cells = sorted(comparison["cell_id"].unique())
    draws = int(config["bootstrap_draws"])
    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    q_group = (
        q_diagnostics.assign(
            action_squared=np.square(
                q_diagnostics["action_contrast_rmse_vs_oracle"]
            )
        )
        .groupby(["cell_id", "replication", "method"], as_index=False)[
            "action_squared"
        ]
        .mean()
    )

    mean_improvement = np.zeros(draws)
    cells_improved = np.zeros(draws)
    candidate_bias = np.zeros(draws)
    loal_bias = np.zeros(draws)
    candidate_action = np.zeros(draws)
    anchor_action = np.zeros(draws)
    for cell in cells:
        candidate = estimates.loc[
            estimates["cell_id"].eq(cell)
            & estimates["target"].eq(TARGET)
            & estimates["estimator"].eq("gcomp")
            & estimates["base_method"].eq(PRIMARY)
        ].sort_values("replication")["error"].to_numpy(dtype=float)
        reference = _reference_errors(estimates, comparison, cell)
        loal = estimates.loc[
            estimates["cell_id"].eq(cell)
            & estimates["target"].eq(TARGET)
            & estimates["estimator"].eq("sdr")
            & estimates["base_method"].eq("loal_algorithmic_adaptation")
        ].sort_values("replication")["error"].to_numpy(dtype=float)
        if not (len(candidate) == len(reference) == len(loal)):
            raise RuntimeError(f"unpaired bootstrap inputs for {cell}")
        index = rng.integers(0, len(candidate), size=(draws, len(candidate)))
        candidate_rmse = np.sqrt(np.mean(np.square(candidate[index]), axis=1))
        reference_rmse = np.sqrt(np.mean(np.square(reference[index]), axis=1))
        improvement = 1.0 - candidate_rmse / reference_rmse
        mean_improvement += improvement / len(cells)
        cells_improved += improvement > 0.0
        candidate_bias += np.abs(np.mean(candidate[index], axis=1)) / len(cells)
        loal_bias += np.abs(np.mean(loal[index], axis=1)) / len(cells)

        for method, accumulator in (
            (PRIMARY, candidate_action),
            (ACTION_ANCHOR, anchor_action),
        ):
            values = q_group.loc[
                q_group["cell_id"].eq(cell) & q_group["method"].eq(method)
            ].sort_values("replication")["action_squared"].to_numpy(dtype=float)
            if len(values) != len(candidate):
                raise RuntimeError(f"unpaired Q diagnostic inputs for {cell}/{method}")
            accumulator += np.mean(values[index], axis=1) / len(cells)

    bias_ratio = candidate_bias / np.maximum(loal_bias, 1e-15)
    action_improvement = 1.0 - np.sqrt(candidate_action) / np.sqrt(anchor_action)
    metrics = {
        "mean_relative_rmse_improvement": mean_improvement,
        "cells_improved": cells_improved,
        "mean_absolute_bias_ratio_vs_loal": bias_ratio,
        "action_contrast_rmse_improvement_vs_shallow": action_improvement,
    }
    rows = []
    for metric, values in metrics.items():
        rows.append(
            {
                "metric": metric,
                "bootstrap_mean": float(np.mean(values)),
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
            }
        )
    rows.append(
        {
            "metric": "probability_all_four_cells_improve",
            "bootstrap_mean": float(np.mean(cells_improved == len(cells))),
            "ci_lower": np.nan,
            "ci_upper": np.nan,
        }
    )
    return pd.DataFrame(rows)


def _candidate_summary(
    performance: pd.DataFrame,
    q_diagnostics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrast = performance.loc[performance["target"].eq(TARGET)]
    manual = contrast.loc[
        contrast["method_family"].eq("manual_propensity")
        & contrast["estimator"].eq("sdr")
    ]
    feasible = manual.loc[
        manual["base_method"].isin(config["feasible_reference_envelope"])
    ]
    envelope = (
        feasible.sort_values(["cell_id", "rmse", "base_method"])
        .groupby("cell_id", as_index=False)
        .first()[["cell_id", "base_method", "rmse"]]
        .rename(
            columns={
                "base_method": "strongest_feasible_method",
                "rmse": "strongest_feasible_rmse",
            }
        )
    )
    comparison = contrast.loc[
        contrast["estimator"].eq("gcomp")
        & contrast["base_method"].eq(PRIMARY)
    ].merge(envelope, on="cell_id", validate="one_to_one")
    comparison["relative_rmse_improvement"] = 1.0 - (
        comparison["rmse"] / comparison["strongest_feasible_rmse"]
    )
    q_rmse = (
        q_diagnostics.assign(
            squared=np.square(q_diagnostics["action_contrast_rmse_vs_oracle"])
        )
        .groupby("method")["squared"]
        .mean()
        .pow(0.5)
    )
    loal_bias = float(
        manual.loc[
            manual["base_method"].eq("loal_algorithmic_adaptation"), "bias"
        ].abs().mean()
    )
    mean_bias = float(comparison["bias"].abs().mean())
    bootstrap_lower = float(
        bootstrap.loc[
            bootstrap["metric"].eq("mean_relative_rmse_improvement"), "ci_lower"
        ].iloc[0]
    )
    row = {
        "method": PRIMARY,
        "mean_relative_rmse_improvement": float(
            comparison["relative_rmse_improvement"].mean()
        ),
        "cells_improved": int(
            (comparison["relative_rmse_improvement"] > 0.0).sum()
        ),
        "worst_cell_relative_rmse_improvement": float(
            comparison["relative_rmse_improvement"].min()
        ),
        "bootstrap_mean_improvement_ci_lower": bootstrap_lower,
        "mean_absolute_contrast_bias": mean_bias,
        "maximum_absolute_contrast_bias": float(comparison["bias"].abs().max()),
        "loal_mean_absolute_contrast_bias": loal_bias,
        "mean_absolute_bias_ratio_vs_loal": mean_bias / loal_bias,
        "mean_action_contrast_rmse": float(q_rmse[PRIMARY]),
        "shallow_action_contrast_rmse": float(q_rmse[ACTION_ANCHOR]),
        "action_contrast_improvement_vs_shallow": 1.0
        - float(q_rmse[PRIMARY] / q_rmse[ACTION_ANCHOR]),
    }
    gate = config["evaluation_gate"]
    row["performance_pass"] = bool(
        row["mean_relative_rmse_improvement"]
        >= float(gate["minimum_mean_rmse_improvement"])
        and row["cells_improved"] >= int(gate["minimum_cells_improved"])
        and row["worst_cell_relative_rmse_improvement"]
        > float(gate["minimum_worst_cell_improvement"])
    )
    row["bootstrap_pass"] = bool(
        bootstrap_lower
        > float(gate["minimum_bootstrap_mean_improvement_lower_bound"])
    )
    row["bias_pass"] = bool(
        row["mean_absolute_bias_ratio_vs_loal"]
        <= float(gate["maximum_mean_absolute_bias_ratio_vs_loal"])
    )
    row["action_contrast_pass"] = bool(
        row["action_contrast_improvement_vs_shallow"]
        > float(gate["minimum_action_contrast_rmse_improvement_vs_shallow"])
    )
    row["candidate_pass_without_integrity"] = bool(
        row["performance_pass"]
        and row["bootstrap_pass"]
        and row["bias_pass"]
        and row["action_contrast_pass"]
    )
    return comparison, pd.DataFrame([row])


def _integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cell_count: int,
    replications: int,
) -> dict[str, Any]:
    frame = frames["integrity"]
    duplicate_estimates = int(
        frames["estimates"].duplicated(
            ["cell_id", "replication", "method", "target"]
        ).sum()
    )
    duplicate_q = int(
        frames["q_diagnostics"].duplicated(
            ["cell_id", "replication", "method", "delta", "decision_time"]
        ).sum()
    )
    estimate_columns = ["estimate", "se", "ci_lower", "ci_upper", "if_variance"]
    q_columns = [
        "q0_rmse_vs_oracle",
        "q1_rmse_vs_oracle",
        "integrated_rmse_vs_oracle",
        "action_contrast_rmse_vs_oracle",
        "learned_mean_action_contrast",
        "oracle_mean_action_contrast",
        "mean_action_contrast_ratio",
        "action_contrast_sign_error_frequency",
        "mean_observed_bellman_squared_error",
    ]
    estimate_nonfinite = int(
        (~np.isfinite(frames["estimates"][estimate_columns].to_numpy(dtype=float))).sum()
    )
    q_nonfinite = int(
        (~np.isfinite(frames["q_diagnostics"][q_columns].to_numpy(dtype=float))).sum()
    )
    threshold = config["integrity_thresholds"]
    result = {
        "expected_replications": int(cell_count * replications),
        "observed_replications": int(len(frame)),
        "duplicate_estimate_keys": duplicate_estimates,
        "duplicate_q_diagnostic_keys": duplicate_q,
        "nonfinite_estimate_values": estimate_nonfinite,
        "nonfinite_q_values": q_nonfinite,
        "maximum_q_identity_error": float(frame["q_identity_error"].max()),
        "probability_bound_violations": int(
            frame["probability_bound_violations"].sum()
        ),
        "factorized_outcome_nonconvergence": int(
            frame["factorized_outcome_nonconvergence"].sum()
        ),
        "fold_unassigned": int(frame["fold_unassigned"].sum()),
        "fold_support_violations": int(frame["fold_support_violations"].sum()),
        "history_only_violations": int(frame["history_only_violations"].sum()),
        "evaluation_outcome_access_violations": int(
            frame["evaluation_outcome_access_violations"].sum()
        ),
        "nonlinear_evidence_integrity_all": bool(
            frame["nonlinear_evidence_integrity"].all()
        ),
        "dynamic_balance_nonconvergence": int(
            frame["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    result["integrity_pass"] = bool(
        result["observed_replications"] == result["expected_replications"]
        and duplicate_estimates == duplicate_q == estimate_nonfinite == q_nonfinite == 0
        and result["maximum_q_identity_error"]
        <= float(threshold["maximum_q_identity_error"])
        and result["probability_bound_violations"]
        <= int(threshold["maximum_probability_bound_violations"])
        and result["factorized_outcome_nonconvergence"] == 0
        and result["fold_unassigned"]
        <= int(threshold["maximum_fold_unassigned"])
        and result["fold_support_violations"] == 0
        and result["history_only_violations"]
        <= int(threshold["maximum_history_only_violations"])
        and result["evaluation_outcome_access_violations"] == 0
        and result["nonlinear_evidence_integrity_all"]
    )
    return result


def _build_gate(
    summary: pd.DataFrame, integrity: dict[str, Any], mode: str
) -> dict[str, Any]:
    row = summary.iloc[0].to_dict()
    passed = bool(
        mode == "evaluation"
        and integrity["integrity_pass"]
        and row["candidate_pass_without_integrity"]
    )
    return {
        "stage": "V3_Stage_2l_factorized_shared_action_adjudication",
        "mode": mode,
        "interpretation_allowed": mode == "evaluation",
        "integrity_pass": bool(integrity["integrity_pass"]),
        "candidate_result": row,
        "factorized_shared_action_development_pass": passed,
        "stage3_structure_robustness_open": passed,
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=(
            "configs/v3_stage2l_factorized_shared_action_adjudication_v1.json"
        ),
    )
    parser.add_argument("--mode", choices=("smoke", "evaluation"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    started = time.time()
    config = load_json(args.config)
    block = config["blocks"][args.mode]
    config["random_seed"] = int(block["random_seed"])
    anchor_config = load_json(config["stage2f_config"])
    anchor = next(
        dict(item)
        for item in anchor_config["candidates"]
        if str(item["method"]) == "sq_safe_quadratic_c1_projected"
    )
    anchor_config["candidates"] = [anchor]
    anchor_config["active_candidates"] = [anchor]
    baseline_config = load_json(config["stage2d_baseline_config"])
    for target_config in (anchor_config, baseline_config):
        for key in (
            "random_seed",
            "discovery_seed_offset",
            "estimation_seed_offset",
            "fold_seed_offset",
            "crossfit_folds",
        ):
            target_config[key] = config[key]
        target_config["q_backend"] = deepcopy(config["shallow_q_backend"])
    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(baseline_config["base_dgp_config"])
    stage1 = load_json(baseline_config["stage1_config"])
    role_benchmark = load_json(baseline_config["role_benchmark_config"])
    role_config = load_json(baseline_config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / baseline_config["oracle_roles_path"])
    truth = pd.read_csv(PROJECT_ROOT / config["truth_path"])
    cells = stage2["cells"]
    replications = int(block["replications"])
    output_root = PROJECT_ROOT / config["output_dir"] / args.mode
    output_root.mkdir(parents=True, exist_ok=True)
    payloads = [
        (
            config,
            anchor_config,
            baseline_config,
            stage2,
            base_dgp,
            stage1,
            role_benchmark,
            role_config,
            oracle_roles,
            cell,
            cell_index,
            replication,
        )
        for cell_index, cell in enumerate(cells)
        for replication in range(replications)
    ]
    names = (
        "estimates",
        "q_diagnostics",
        "fit_diagnostics",
        "weights",
        "roles",
        "selectors",
        "nonlinear_diagnostics",
        "fold_support",
        "safe_maps",
        "safe_g_diagnostics",
        "safe_g_features",
        "integrity",
    )
    accumulators: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, result in enumerate(executor.map(_replication, payloads), start=1):
            for name, rows in result.items():
                accumulators[name].extend(rows)
            if completed % 4 == 0 or completed == len(payloads):
                print(f"completed {completed}/{len(payloads)}", flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in accumulators.items()}
    performance = _summarize_estimates(frames["estimates"], truth)

    # Build the envelope first, then run the paired bootstrap against its frozen
    # full-evaluation method identity.
    contrast = performance.loc[performance["target"].eq(TARGET)]
    manual = contrast.loc[
        contrast["method_family"].eq("manual_propensity")
        & contrast["estimator"].eq("sdr")
        & contrast["base_method"].isin(config["feasible_reference_envelope"])
    ]
    envelope = (
        manual.sort_values(["cell_id", "rmse", "base_method"])
        .groupby("cell_id", as_index=False)
        .first()[["cell_id", "base_method", "rmse"]]
        .rename(
            columns={
                "base_method": "strongest_feasible_method",
                "rmse": "strongest_feasible_rmse",
            }
        )
    )
    provisional_comparison = contrast.loc[
        contrast["estimator"].eq("gcomp")
        & contrast["base_method"].eq(PRIMARY)
    ].merge(envelope, on="cell_id", validate="one_to_one")
    bootstrap = _bootstrap_summary(
        frames["estimates"], provisional_comparison, frames["q_diagnostics"], config
    )
    comparison, summary = _candidate_summary(
        performance, frames["q_diagnostics"], bootstrap, config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    gate = _build_gate(summary, integrity, args.mode)
    summary = summary.copy()
    summary["candidate_pass"] = bool(
        gate["factorized_shared_action_development_pass"]
    )

    output_files = {
        "v3_stage2l_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2l_performance_by_cell.csv": performance,
        "v3_stage2l_comparison_by_cell.csv": comparison,
        "v3_stage2l_candidate_summary.csv": summary,
        "v3_stage2l_bootstrap_summary.csv": bootstrap,
        "v3_stage2l_q_oracle_diagnostics.csv": frames["q_diagnostics"],
        "v3_stage2l_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage2l_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2l_role_metrics.csv": frames["roles"],
        "v3_stage2l_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2l_nonlinear_role_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage2l_fold_support.csv": frames["fold_support"],
        "v3_stage2l_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2l_truth.csv": truth.copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2l_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2l_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    extra_outputs = ["v3_stage2l_integrity.json", "v3_stage2l_gate.json"]
    source_paths = [
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "scripts/run_v3_stage2k_bounded_marginal_drdq.py",
        PROJECT_ROOT / "src/estimation/v3_factorized_gformula.py",
        PROJECT_ROOT / "src/estimation/v3_oracle_nested_q.py",
        PROJECT_ROOT / "src/estimation/v3_safe_targeting.py",
        PROJECT_ROOT / "src/simulation/v2_factorial_role_dgp.py",
        PROJECT_ROOT / config["stage2k_config"],
        PROJECT_ROOT / config["stage2f_config"],
        PROJECT_ROOT / config["stage2d_baseline_config"],
        PROJECT_ROOT / config["stage2_config"],
        PROJECT_ROOT / config["truth_path"],
    ]
    manifest = {
        "stage": f"V3_Stage_2l_{args.mode}",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "workers": int(args.workers),
        "replications_per_cell": replications,
        "bootstrap_seed": int(config["bootstrap_seed"]),
        "bootstrap_draws": int(config["bootstrap_draws"]),
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths
        },
        "output_sha256": {
            filename: sha256(output_root / filename)
            for filename in [*output_files, *extra_outputs]
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
