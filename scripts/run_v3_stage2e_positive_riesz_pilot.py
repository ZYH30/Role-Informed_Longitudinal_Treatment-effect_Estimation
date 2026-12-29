#!/usr/bin/env python3
"""Run the frozen V3 Stage-2e positive-domain recursive-Riesz pilot."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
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

from scripts.run_fixed_target_propensity_benchmark import fold_assignments  # noqa: E402
from scripts.run_v3_stage2d_recursive_riesz_pilot import (  # noqa: E402
    TARGET,
    _replication_inner as stage2d_replication_inner,
)
from src.estimation.incremental_longitudinal import mean_estimate  # noqa: E402
from src.estimation.v3_generalized_riesz import (  # noqa: E402
    crossfit_recursive_sq_projected,
    crossfit_recursive_ukl_riesz,
)
from src.estimation.v3_recursive_riesz import recursive_riesz_contribution  # noqa: E402
from src.estimation.v3_safe_targeting import (  # noqa: E402
    crossfit_q_backend,
    intervention_matrices,
    q_identity_error,
)
from src.simulation.known_graph_dgp import role_informed_q_features  # noqa: E402
from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp  # noqa: E402


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_map_from_base(
    rows: list[dict[str, Any]], method: str
) -> dict[int, list[str]]:
    selected = [row for row in rows if str(row["method"]) == method]
    if len(selected) != 3:
        raise ValueError(f"expected three feature rows for {method}")
    return {
        int(row["decision_time"]): (
            str(row["features"]).split("|") if str(row["features"]) else []
        )
        for row in selected
    }


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _replication_inner(payload)


def _replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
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
    ) = payload
    base_payload = (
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
    base = stage2d_replication_inner(base_payload)
    manual_estimates = [
        row for row in base["estimates"] if row["method_family"] == "manual_propensity"
    ]
    common_source = base["integrity"][0]
    common_keys = (
        "cell_id",
        "family",
        "n",
        "confounding_strength",
        "nonlinearity",
        "positivity_strength",
        "replication",
        "discovery_seed",
        "estimation_seed",
    )
    common = {key: common_source[key] for key in common_keys}
    safe_map = _feature_map_from_base(
        base["representation_maps"], "riesz_safe_quadratic_c1"
    )
    outcome_map = _feature_map_from_base(
        base["representation_maps"], "riesz_outcome_cubic_c2"
    )
    maps = {"v3_safe": safe_map, "role_outcome": outcome_map}

    estimation = simulate_v2_factorial_role_dgp(
        int(cell["n"]),
        int(common["estimation_seed"]),
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )
    base_seed = int(config["random_seed"]) + cell_index * 1_000_000 + replication * 1000
    assignments = fold_assignments(
        len(estimation),
        int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    q_components, q_fit_rows = crossfit_q_backend(
        estimation,
        role_informed_q_features(),
        assignments,
        stage2["fixed_policy"],
        [float(value) for value in stage2["deltas"]],
        "shallow_lgbm",
        config["q_backend"],
        int(common["estimation_seed"]) + 100_000,
    )
    q_matrices = intervention_matrices(
        estimation,
        stage2["fixed_policy"],
        [float(value) for value in stage2["deltas"]],
    )
    q_identity_maximum = max(
        q_identity_error(estimation, q_components[delta], q_matrices[delta])
        for delta in sorted(q_matrices)
    )

    candidate_names = {str(item["method"]) for item in config["candidates"]}
    if len(candidate_names) != len(config["candidates"]):
        raise ValueError("duplicate positive-Riesz candidate")
    candidate_estimates: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    analytic_rows: list[dict[str, Any]] = []
    representation_rows: list[dict[str, Any]] = []
    clusters = estimation["id"].to_numpy()
    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    true_g = estimation[["g0", "g1", "g2"]].to_numpy(dtype=float)
    low, high = min(q_matrices), max(q_matrices)

    for specification in config["candidates"]:
        method = str(specification["method"])
        loss = str(specification["loss"])
        map_key = str(specification["feature_map"])
        feature_map = maps[map_key]
        if loss == "sq_projected":
            representers, diagnostics = crossfit_recursive_sq_projected(
                estimation,
                feature_map,
                assignments,
                q_matrices,
                int(specification["degree"]),
                float(specification["ridge_constant"]),
            )
        elif loss == "ukl":
            representers, diagnostics = crossfit_recursive_ukl_riesz(
                estimation,
                feature_map,
                assignments,
                q_matrices,
                int(specification["degree"]),
                float(specification["ridge_constant"]),
                config["optimization"],
            )
        else:
            raise ValueError(f"unsupported positive-Riesz loss: {loss}")
        diagnostic_rows.extend(
            {"method": method, "feature_map": map_key, **row}
            for row in diagnostics.to_dict("records")
        )
        for stage in range(3):
            representation_rows.append(
                {
                    "method": method,
                    "feature_map": map_key,
                    "decision_time": stage,
                    "features": "|".join(feature_map[stage]),
                    "feature_count": len(feature_map[stage]),
                }
            )
        contributions: dict[float, np.ndarray] = {}
        for delta in sorted(q_matrices):
            contributions[delta] = recursive_riesz_contribution(
                estimation, q_components[delta], representers[delta]
            )
            q = q_matrices[delta]
            ratio = np.where(
                actions == 1, q / true_g, (1.0 - q) / (1.0 - true_g)
            )
            analytic = np.cumprod(ratio, axis=1)
            for stage in range(3):
                fitted = representers[delta][:, stage]
                target = analytic[:, stage]
                analytic_rows.append(
                    {
                        "method": method,
                        "delta": float(delta),
                        "decision_time": stage,
                        "rmse_vs_true_density_ratio": float(
                            np.sqrt(np.mean(np.square(fitted - target)))
                        ),
                        "correlation_with_true_density_ratio": _correlation(
                            fitted, target
                        ),
                    }
                )
        contrast = contributions[high] - contributions[low]
        candidate_estimates.append(
            {
                **common,
                "method": method,
                "base_method": method,
                "estimator": "positive_recursive_riesz",
                "method_family": "positive_recursive_riesz",
                "target": TARGET,
                "if_variance": float(np.var(contrast, ddof=1)),
                **mean_estimate(contrast, clusters),
            }
        )

    diagnostics_frame = pd.DataFrame(diagnostic_rows)
    if not np.isfinite(
        pd.DataFrame(candidate_estimates)[
            ["estimate", "se", "ci_lower", "ci_upper", "if_variance"]
        ].to_numpy(dtype=float)
    ).all():
        raise FloatingPointError("nonfinite positive-Riesz estimate")
    ukl_rows = diagnostics_frame.loc[diagnostics_frame["loss"].eq("ukl")]
    sq_rows = diagnostics_frame.loc[
        diagnostics_frame["loss"].eq("sq_projected")
    ]
    sq_cap_violations = int(
        (
            sq_rows["heldout_maximum"]
            > sq_rows["projection_cap"] + 1e-10
        ).sum()
    )
    base_integrity = base["integrity"][0]
    return {
        "estimates": [*manual_estimates, *candidate_estimates],
        "weights": base["weights"],
        "positive_diagnostics": [
            {**common, **row} for row in diagnostic_rows
        ],
        "analytic_comparison": [
            {**common, **row} for row in analytic_rows
        ],
        "representation_maps": [
            {**common, **row} for row in representation_rows
        ],
        "outcome_map_audit": base["outcome_map_audit"],
        "roles": base["roles"],
        "selectors": base["selectors"],
        "g_diagnostics": base["g_diagnostics"],
        "feature_maps": base["feature_maps"],
        "q_fit": [{**common, **row} for row in q_fit_rows],
        "nonlinear_diagnostics": base["nonlinear_diagnostics"],
        "fold_support": base["fold_support"],
        "integrity": [
            {
                **common,
                "q_identity_error": max(
                    float(base_integrity["q_identity_error"]),
                    q_identity_maximum,
                ),
                "normalization_error": float(
                    base_integrity["normalization_error"]
                ),
                "fold_unassigned": int(base_integrity["fold_unassigned"]),
                "fold_support_violations": int(
                    base_integrity["fold_support_violations"]
                ),
                "history_only_violations": int(
                    base_integrity["history_only_violations"]
                ),
                "nonlinear_evidence_integrity": bool(
                    base_integrity["nonlinear_evidence_integrity"]
                ),
                "maximum_ukl_gradient_error": float(
                    ukl_rows["training_gradient_error"].max()
                ),
                "maximum_sq_normal_equation_error": float(
                    sq_rows["training_gradient_error"].max()
                ),
                "ukl_nonconvergence": int((~ukl_rows["converged"]).sum()),
                "ukl_line_search_failures": int(
                    ukl_rows["line_search_failed"].sum()
                ),
                "linear_predictor_clip_events": int(
                    ukl_rows["training_linear_clip_fraction"].gt(0).sum()
                    + ukl_rows["heldout_linear_clip_fraction"].gt(0).sum()
                ),
                "sq_projection_cap_violations": sq_cap_violations,
                "dynamic_balance_nonconvergence": int(
                    base_integrity["dynamic_balance_nonconvergence"]
                ),
            }
        ],
    }


def _summarize_estimates(
    estimates: pd.DataFrame, truth: pd.DataFrame
) -> pd.DataFrame:
    truth_map = truth.set_index(["cell_id", "target"])["truth"]
    work = estimates.copy()
    work["truth"] = [
        float(truth_map.loc[(row.cell_id, row.target)])
        for row in work.itertuples()
    ]
    work["error"] = work["estimate"] - work["truth"]
    work["squared_error"] = np.square(work["error"])
    work["covered"] = work["ci_lower"].le(work["truth"]) & work[
        "ci_upper"
    ].ge(work["truth"])
    estimates[["truth", "error", "squared_error", "covered"]] = work[
        ["truth", "error", "squared_error", "covered"]
    ]
    return (
        work.groupby(
            [
                "cell_id",
                "family",
                "target",
                "method",
                "base_method",
                "estimator",
                "method_family",
            ],
            as_index=False,
        )
        .agg(
            truth=("truth", "first"),
            mean_estimate=("estimate", "mean"),
            bias=("error", "mean"),
            empirical_sd=("estimate", "std"),
            rmse=("squared_error", lambda value: float(np.sqrt(value.mean()))),
            mean_if_variance=("if_variance", "mean"),
            mean_se=("se", "mean"),
            coverage_95=("covered", "mean"),
            replications=("replication", "size"),
        )
        .sort_values(["cell_id", "estimator", "rmse", "base_method"])
        .reset_index(drop=True)
    )


def _candidate_tables(
    performance: pd.DataFrame,
    diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manual = performance.loc[performance["estimator"].eq("sdr")]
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
    candidates = performance.loc[
        performance["estimator"].eq("positive_recursive_riesz")
    ].merge(envelope, on="cell_id", validate="many_to_one")
    candidates["relative_rmse_improvement"] = 1.0 - (
        candidates["rmse"] / candidates["strongest_feasible_rmse"]
    )
    loal_bias = float(
        manual.loc[
            manual["base_method"].eq("loal_algorithmic_adaptation"), "bias"
        ].abs().mean()
    )
    performance_summary = (
        candidates.groupby("base_method", as_index=False)
        .agg(
            mean_relative_rmse_improvement=("relative_rmse_improvement", "mean"),
            cells_improved=(
                "relative_rmse_improvement", lambda value: int((value > 0).sum())
            ),
            worst_cell_relative_rmse_improvement=(
                "relative_rmse_improvement", "min"
            ),
            mean_absolute_bias=("bias", lambda value: float(value.abs().mean())),
        )
        .rename(columns={"base_method": "method"})
    )
    performance_summary["loal_mean_absolute_bias"] = loal_bias
    performance_summary["mean_absolute_bias_increase_vs_loal"] = (
        performance_summary["mean_absolute_bias"] - loal_bias
    )
    diagnostic_work = diagnostics.copy()
    diagnostic_work["cap_violation"] = (
        diagnostic_work["loss"].eq("sq_projected")
        & diagnostic_work["heldout_maximum"].gt(
            diagnostic_work["projection_cap"] + 1e-10
        )
    )
    diagnostic_summary = (
        diagnostic_work.groupby(["method", "loss"], as_index=False)
        .agg(
            minimum_heldout_representer=("heldout_minimum", "min"),
            maximum_heldout_representer=("heldout_maximum", "max"),
            maximum_negative_fraction=("heldout_negative_fraction", "max"),
            maximum_training_gradient_error=("training_gradient_error", "max"),
            optimizer_converged_all=("converged", "all"),
            line_search_failures=("line_search_failed", "sum"),
            maximum_training_linear_clip_fraction=(
                "training_linear_clip_fraction", "max"
            ),
            maximum_heldout_linear_clip_fraction=(
                "heldout_linear_clip_fraction", "max"
            ),
            mean_heldout_moment_l2=("heldout_moment_l2", "mean"),
            maximum_heldout_moment=("heldout_moment_maximum", "max"),
            maximum_condition_number=("condition_number", "max"),
            mean_projection_fraction=("heldout_projection_fraction", "mean"),
            maximum_raw_negative_fraction=(
                "heldout_raw_negative_fraction", "max"
            ),
            cap_violations=("cap_violation", "sum"),
        )
    )
    summary = performance_summary.merge(
        diagnostic_summary, on="method", validate="one_to_one"
    )
    viability = config["viability"]
    thresholds = config["integrity_thresholds"]
    summary["performance_pass"] = (
        summary["mean_relative_rmse_improvement"].ge(
            float(viability["minimum_mean_rmse_improvement"])
        )
        & summary["cells_improved"].ge(int(viability["minimum_cells_improved"]))
        & summary["worst_cell_relative_rmse_improvement"].ge(
            -float(viability["maximum_worst_cell_degradation"])
        )
        & summary["mean_absolute_bias_increase_vs_loal"].le(
            float(viability["maximum_mean_absolute_bias_increase_vs_loal"])
        )
    )
    summary["tail_pass"] = (
        summary["minimum_heldout_representer"].ge(0.0)
        & summary["maximum_negative_fraction"].le(
            float(viability["maximum_negative_fraction"])
        )
        & summary["maximum_heldout_representer"].le(
            float(viability["maximum_absolute_representer"])
        )
        & summary["cap_violations"].eq(0)
    )
    ukl_optimizer = (
        summary["optimizer_converged_all"]
        & summary["maximum_training_gradient_error"].le(
            float(thresholds["maximum_ukl_gradient_error"])
        )
        & summary["maximum_training_linear_clip_fraction"].le(0.0)
        & summary["maximum_heldout_linear_clip_fraction"].le(0.0)
    )
    sq_optimizer = summary["maximum_training_gradient_error"].le(
        float(thresholds["maximum_sq_normal_equation_error"])
    )
    summary["optimizer_pass"] = np.where(
        summary["loss"].eq("ukl"), ukl_optimizer, sq_optimizer
    )
    summary["candidate_component_pass"] = (
        summary["performance_pass"]
        & summary["tail_pass"]
        & summary["optimizer_pass"]
    )
    return (
        candidates.sort_values(["cell_id", "rmse", "base_method"]).reset_index(
            drop=True
        ),
        summary.sort_values(
            ["candidate_component_pass", "mean_relative_rmse_improvement", "method"],
            ascending=[False, False, True],
        ).reset_index(drop=True),
    )


def _integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cell_count: int,
    replications: int,
) -> dict[str, Any]:
    integrity = frames["integrity"]
    duplicate_estimates = int(
        frames["estimates"].duplicated(
            ["cell_id", "replication", "method"]
        ).sum()
    )
    duplicate_diagnostics = int(
        frames["positive_diagnostics"].duplicated(
            [
                "cell_id",
                "replication",
                "method",
                "fold",
                "delta",
                "decision_time",
            ]
        ).sum()
    )
    required_numeric = {
        "estimates": ["estimate", "se", "ci_lower", "ci_upper", "if_variance"],
        "weights": ["mean", "p99", "maximum", "ess_fraction"],
        "positive_diagnostics": [
            "training_objective",
            "training_gradient_error",
            "heldout_objective",
            "heldout_moment_l2",
            "heldout_minimum",
            "heldout_maximum",
            "condition_number",
        ],
        "analytic_comparison": [
            "rmse_vs_true_density_ratio",
            "correlation_with_true_density_ratio",
        ],
    }
    nonfinite = {
        name: int(
            (~np.isfinite(frames[name][columns].to_numpy(dtype=float))).sum()
        )
        for name, columns in required_numeric.items()
    }
    thresholds = config["integrity_thresholds"]
    audit = {
        "expected_replications": int(cell_count * replications),
        "observed_replications": int(len(integrity)),
        "duplicate_estimate_keys": duplicate_estimates,
        "duplicate_diagnostic_keys": duplicate_diagnostics,
        "nonfinite_values": nonfinite,
        "maximum_q_identity_error": float(integrity["q_identity_error"].max()),
        "maximum_normalization_error": float(
            integrity["normalization_error"].max()
        ),
        "fold_unassigned": int(integrity["fold_unassigned"].sum()),
        "fold_support_violations": int(
            integrity["fold_support_violations"].sum()
        ),
        "history_only_violations": int(
            integrity["history_only_violations"].sum()
        ),
        "nonlinear_evidence_integrity_all": bool(
            integrity["nonlinear_evidence_integrity"].all()
        ),
        "ukl_nonconvergence": int(integrity["ukl_nonconvergence"].sum()),
        "ukl_line_search_failures": int(
            integrity["ukl_line_search_failures"].sum()
        ),
        "linear_predictor_clip_events": int(
            integrity["linear_predictor_clip_events"].sum()
        ),
        "sq_projection_cap_violations": int(
            integrity["sq_projection_cap_violations"].sum()
        ),
        "dynamic_balance_nonconvergence": int(
            integrity["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    audit["integrity_pass"] = bool(
        len(integrity) == cell_count * replications
        and duplicate_estimates == 0
        and duplicate_diagnostics == 0
        and not any(nonfinite.values())
        and audit["maximum_q_identity_error"]
        <= float(thresholds["maximum_q_identity_error"])
        and audit["maximum_normalization_error"]
        <= float(thresholds["maximum_normalization_error"])
        and audit["fold_unassigned"] == 0
        and audit["fold_support_violations"] == 0
        and audit["history_only_violations"] == 0
        and audit["nonlinear_evidence_integrity_all"]
    )
    return audit


def _build_gate(
    summary: pd.DataFrame,
    mode: str,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    ordered = summary.sort_values(
        ["candidate_component_pass", "mean_relative_rmse_improvement", "method"],
        ascending=[False, False, True],
    )
    best = ordered.iloc[0]
    interpretation_allowed = mode == "pilot"
    pass_any = bool(summary["candidate_component_pass"].any())
    viability_pass = bool(
        interpretation_allowed and integrity["integrity_pass"] and pass_any
    )
    return {
        "stage": "V3_Stage_2e_positive_domain_recursive_riesz_component_pilot",
        "mode": mode,
        "component_pilot_only": True,
        "interpretation_allowed": interpretation_allowed,
        "best_candidate": str(best["method"]),
        "best_mean_relative_rmse_improvement": float(
            best["mean_relative_rmse_improvement"]
        ),
        "best_cells_improved": int(best["cells_improved"]),
        "best_worst_cell_relative_rmse_improvement": float(
            best["worst_cell_relative_rmse_improvement"]
        ),
        "best_bias_difference_vs_loal": float(
            best["mean_absolute_bias_increase_vs_loal"]
        ),
        "best_minimum_heldout_representer": float(
            best["minimum_heldout_representer"]
        ),
        "best_maximum_heldout_representer": float(
            best["maximum_heldout_representer"]
        ),
        "best_maximum_negative_fraction": float(
            best["maximum_negative_fraction"]
        ),
        "best_performance_pass": bool(best["performance_pass"]),
        "best_tail_pass": bool(best["tail_pass"]),
        "best_optimizer_pass": bool(best["optimizer_pass"]),
        "candidate_component_pass_any": pass_any,
        "positive_riesz_viability_pass": viability_pass,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "honest_positive_riesz_development_open": viability_pass,
        "direct_riesz_family_closed": bool(
            interpretation_allowed and integrity["integrity_pass"] and not pass_any
        ),
        "stage2_formal_pass": False,
        "stage3_q_robustness_open": False,
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage2e_positive_riesz_pilot_v1.json"
    )
    parser.add_argument("--mode", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    started = time.time()
    config = load_json(args.config)
    baseline_config = load_json(config["stage2d_baseline_config"])
    for key in (
        "random_seed",
        "discovery_seed_offset",
        "estimation_seed_offset",
        "fold_seed_offset",
        "crossfit_folds",
        "q_backend",
    ):
        baseline_config[key] = config[key]
    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(baseline_config["base_dgp_config"])
    stage1 = load_json(baseline_config["stage1_config"])
    role_benchmark = load_json(baseline_config["role_benchmark_config"])
    role_config = load_json(baseline_config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / baseline_config["oracle_roles_path"])
    truth = pd.read_csv(PROJECT_ROOT / baseline_config["truth_path"])
    cells = stage2["cells"]
    replications = int(
        config["smoke_replications"]
        if args.mode == "smoke"
        else config["replications"]
    )
    output_root = PROJECT_ROOT / config["output_dir"] / args.mode
    output_root.mkdir(parents=True, exist_ok=True)
    payloads = [
        (
            config,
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
        "weights",
        "positive_diagnostics",
        "analytic_comparison",
        "representation_maps",
        "outcome_map_audit",
        "roles",
        "selectors",
        "g_diagnostics",
        "feature_maps",
        "q_fit",
        "nonlinear_diagnostics",
        "fold_support",
        "integrity",
    )
    accumulators: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, result in enumerate(
            executor.map(_replication, payloads), start=1
        ):
            for name, rows in result.items():
                accumulators[name].extend(rows)
            if completed % 4 == 0 or completed == len(payloads):
                print(f"completed {completed}/{len(payloads)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in accumulators.items()}
    performance = _summarize_estimates(frames["estimates"], truth)
    comparison, candidate_summary = _candidate_tables(
        performance, frames["positive_diagnostics"], config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    gate = _build_gate(candidate_summary, args.mode, integrity)

    output_files = {
        "v3_stage2e_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2e_performance_by_cell.csv": performance,
        "v3_stage2e_comparison_by_cell.csv": comparison,
        "v3_stage2e_candidate_summary.csv": candidate_summary,
        "v3_stage2e_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2e_positive_riesz_diagnostics.csv": frames[
            "positive_diagnostics"
        ],
        "v3_stage2e_riesz_vs_analytic.csv": frames["analytic_comparison"],
        "v3_stage2e_representation_maps.csv": frames["representation_maps"],
        "v3_stage2e_outcome_map_audit.csv": frames["outcome_map_audit"],
        "v3_stage2e_role_metrics.csv": frames["roles"],
        "v3_stage2e_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2e_g_fit_diagnostics.csv": frames["g_diagnostics"],
        "v3_stage2e_crossfit_feature_maps.csv": frames["feature_maps"],
        "v3_stage2e_q_fit_diagnostics.csv": frames["q_fit"],
        "v3_stage2e_nonlinear_role_diagnostics.csv": frames[
            "nonlinear_diagnostics"
        ],
        "v3_stage2e_fold_support.csv": frames["fold_support"],
        "v3_stage2e_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2e_truth.csv": truth.loc[truth["target"].eq(TARGET)].copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2e_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2e_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )

    source_paths = [
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_generalized_riesz.py",
        PROJECT_ROOT / config["stage2d_baseline_config"],
        PROJECT_ROOT / "scripts/run_v3_stage2d_recursive_riesz_pilot.py",
        PROJECT_ROOT / "src/estimation/v3_recursive_riesz.py",
    ]
    manifest = {
        "stage": "V3_Stage_2e_positive_domain_recursive_riesz_component_pilot",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(
            started, tz=timezone.utc
        ).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "workers": int(args.workers),
        "replications_per_cell": replications,
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path)
            for path in source_paths
        },
        "output_sha256": {
            filename: sha256(output_root / filename)
            for filename in [
                *output_files,
                "v3_stage2e_integrity.json",
                "v3_stage2e_gate.json",
            ]
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
