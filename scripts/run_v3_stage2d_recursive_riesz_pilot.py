#!/usr/bin/env python3
"""Run the frozen V3 Stage-2d role-safe recursive-Riesz component pilot."""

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
from scripts.run_v2_fixed_target_effect_development import (  # noqa: E402
    all_observed_features,
    build_selector_config,
    oracle_adjustment_features,
    selected_feature_map,
)
from scripts.run_v3_stage2_bias_variance import (  # noqa: E402
    _v3_role_map,
    crossfit_g_with_intercept_fallback,
)
from src.estimation.incremental_longitudinal import mean_estimate  # noqa: E402
from src.estimation.v3_recursive_riesz import (  # noqa: E402
    crossfit_recursive_riesz,
    recursive_riesz_contribution,
    role_outcome_representation_feature_map,
)
from src.estimation.v3_safe_targeting import (  # noqa: E402
    clip_propensity,
    crossfit_q_backend,
    cumulative_weight_diagnostics,
    intervention_matrices,
    q_identity_error,
    sequential_sdr_contribution,
)
from src.estimation.v3_targeted_nuisance import (  # noqa: E402
    crossfit_direct_balance,
    crossfit_temporal_pool_ridge,
    validate_feature_map,
)
from src.roles.v2_competitor_selectors import (  # noqa: E402
    loal_algorithmic_selection,
    outcome_lasso_selection,
    role_and_safety_metrics,
    treatment_lasso_selection,
)
from src.simulation.known_graph_dgp import role_informed_q_features  # noqa: E402
from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp  # noqa: E402

TARGET = "fixed_delta_2_minus_delta_0.5"
MANUAL_OPERATORS = ("sdr", "normalized_sdr")


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fold_support_rows(
    data: pd.DataFrame, assignments: np.ndarray
) -> tuple[list[dict[str, Any]], int]:
    """Audit treatment and complete sequence support inside every split."""
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    encoded = actions[:, 0] + 2 * actions[:, 1] + 4 * actions[:, 2]
    rows: list[dict[str, Any]] = []
    violations = 0
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        for split, indices in (
            ("train", np.flatnonzero(assignments != fold)),
            ("heldout", np.flatnonzero(assignments == fold)),
        ):
            sequence_counts = np.bincount(encoded[indices], minlength=8)
            unique_sequences = int(np.sum(sequence_counts > 0))
            minimum_sequence_count = int(sequence_counts.min())
            for stage in range(3):
                stage_counts = np.bincount(actions[indices, stage], minlength=2)
                violation = bool(unique_sequences < 8 or int(stage_counts.min()) == 0)
                violations += int(violation)
                rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "decision_time": stage,
                        "n_rows": int(len(indices)),
                        "action_zero_count": int(stage_counts[0]),
                        "action_one_count": int(stage_counts[1]),
                        "unique_action_sequences": unique_sequences,
                        "minimum_action_sequence_count": minimum_sequence_count,
                        "support_violation": violation,
                    }
                )
    return rows, violations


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
    base_seed = int(config["random_seed"]) + cell_index * 1_000_000 + replication * 1000
    discovery_seed = base_seed + int(config["discovery_seed_offset"])
    estimation_seed = base_seed + int(config["estimation_seed_offset"])
    n = int(cell["n"])
    dgp_args = (
        base_dgp,
        float(cell["confounding_strength"]),
        str(cell["nonlinearity"]),
        float(cell["positivity_strength"]),
    )
    discovery = simulate_v2_factorial_role_dgp(n, discovery_seed, *dgp_args)
    estimation = simulate_v2_factorial_role_dgp(n, estimation_seed, *dgp_args)

    selector = build_selector_config(role_benchmark)
    treatment, treatment_rows = treatment_lasso_selection(
        discovery, selector, discovery_seed + 101
    )
    outcome, outcome_rows = outcome_lasso_selection(
        discovery, selector, discovery_seed + 211
    )
    loal, loal_rows = loal_algorithmic_selection(
        discovery, selector, discovery_seed + 307
    )
    v2_map, v3_map, v3_records, nonlinear_rows, nonlinear_integrity = _v3_role_map(
        discovery, stage2, stage1, role_config, discovery_seed
    )
    role_metrics, _ = role_and_safety_metrics(v3_records, oracle_roles)
    outcome_map, outcome_map_audit = role_outcome_representation_feature_map(v3_records)
    loal_map = selected_feature_map(loal)

    manual_maps: dict[str, dict[int, list[str]] | None] = {
        "true_behavior_g": None,
        "oracle_full_adjustment": oracle_adjustment_features(),
        "observed_full_history": all_observed_features(),
        "longitudinal_double_selection": selected_feature_map(
            {stage: treatment[stage] | outcome[stage] for stage in range(3)}
        ),
        "loal_algorithmic_adaptation": loal_map,
        "v2_dynamic_role_safe_abstain": v2_map,
        "v3_safe_standard_g": v3_map,
    }
    for feature_map in manual_maps.values():
        if feature_map is not None:
            validate_feature_map(feature_map)
    validate_feature_map(outcome_map)

    assignments = fold_assignments(
        len(estimation),
        int(config["crossfit_folds"]),
        base_seed + int(config["fold_seed_offset"]),
    )
    support_rows, support_violations = _fold_support_rows(estimation, assignments)
    propensities, g_rows, feature_rows = crossfit_g_with_intercept_fallback(
        estimation, manual_maps, assignments, stage2, estimation_seed + 17
    )
    q_components, q_fit_rows = crossfit_q_backend(
        estimation,
        role_informed_q_features(),
        assignments,
        stage2["fixed_policy"],
        [float(value) for value in stage2["deltas"]],
        "shallow_lgbm",
        config["q_backend"],
        estimation_seed + 100_000,
    )
    q_matrices = intervention_matrices(
        estimation, stage2["fixed_policy"], [float(value) for value in stage2["deltas"]]
    )

    bounds = tuple(map(float, stage2["g_prediction_bounds"]))
    fused, fused_rows = crossfit_temporal_pool_ridge(
        estimation,
        loal_map,
        assignments,
        float(stage2["fused_loal_c"]),
        bounds,
        estimation_seed + 600_000,
    )
    balance_specification = stage2["direct_balance_candidates"][0]
    balanced, balance_rows = crossfit_direct_balance(
        estimation,
        all_observed_features(),
        assignments,
        q_matrices,
        float(balance_specification["ridge"]),
        float(balance_specification["gamma"]),
        float(balance_specification["dispersion"]),
        bounds,
        estimation_seed + 700_000,
    )
    propensities["fused_loal_adaptation"] = fused
    propensities["dynamic_covariate_balancing"] = balanced
    for row in fused_rows:
        g_rows.append({"method": "fused_loal_adaptation", **row})
    for row in balance_rows:
        g_rows.append({"method": "dynamic_covariate_balancing", **row})
    for method, feature_map in (
        ("fused_loal_adaptation", loal_map),
        ("dynamic_covariate_balancing", all_observed_features()),
    ):
        for fold in sorted(np.unique(assignments)):
            for stage in range(3):
                feature_rows.append(
                    {
                        "method": method,
                        "fold": int(fold),
                        "decision_time": stage,
                        "features": "|".join(feature_map[stage]),
                        "feature_count": len(feature_map[stage]),
                        "fit_cache_hit": False,
                        "intercept_only": False,
                    }
                )
    expected_manual = {
        "true_behavior_g",
        "oracle_full_adjustment",
        *config["feasible_reference_envelope"],
    }
    if set(propensities) != expected_manual:
        raise AssertionError(
            f"manual method mismatch: missing={expected_manual-set(propensities)}, "
            f"extra={set(propensities)-expected_manual}"
        )
    propensities = {
        name: clip_propensity(values, bounds[0]) for name, values in propensities.items()
    }
    q_identity_maximum = max(
        q_identity_error(estimation, q_components[delta], q_matrices[delta])
        for delta in sorted(q_matrices)
    )

    clusters = estimation["id"].to_numpy()
    estimate_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    normalization_error = 0.0
    low, high = min(q_matrices), max(q_matrices)
    for g_method, propensity in propensities.items():
        contributions: dict[tuple[str, float], np.ndarray] = {}
        for operator in MANUAL_OPERATORS:
            for delta in sorted(q_matrices):
                contribution, diagnostics = sequential_sdr_contribution(
                    estimation,
                    q_components[delta],
                    q_matrices[delta],
                    propensity,
                    normalized=operator == "normalized_sdr",
                )
                if operator == "normalized_sdr":
                    normalization_error = max(
                        normalization_error,
                        max(abs(value - 1.0) for value in diagnostics.values()),
                    )
                contributions[(operator, delta)] = contribution
        for operator in MANUAL_OPERATORS:
            contrast = contributions[(operator, high)] - contributions[(operator, low)]
            estimate_rows.append(
                {
                    "method": f"{g_method}__{operator}",
                    "base_method": g_method,
                    "estimator": operator,
                    "method_family": "manual_propensity",
                    "target": TARGET,
                    "if_variance": float(np.var(contrast, ddof=1)),
                    **mean_estimate(contrast, clusters),
                }
            )
        for delta, intervention in q_matrices.items():
            weight_rows.append(
                {
                    "base_method": g_method,
                    "delta": float(delta),
                    **cumulative_weight_diagnostics(estimation, intervention, propensity),
                }
            )

    candidate_specs = config["riesz_candidates"]
    candidate_names = {str(item["method"]) for item in candidate_specs}
    if len(candidate_names) != len(candidate_specs):
        raise ValueError("duplicate recursive-Riesz candidate names")
    representation_maps = {"v3_safe": v3_map, "role_outcome": outcome_map}
    riesz_rows: list[dict[str, Any]] = []
    analytic_rows: list[dict[str, Any]] = []
    representation_rows: list[dict[str, Any]] = []
    actions = estimation[["A0", "A1", "A2"]].to_numpy(dtype=int)
    true_g = estimation[["g0", "g1", "g2"]].to_numpy(dtype=float)
    for specification in candidate_specs:
        method = str(specification["method"])
        map_key = str(specification["feature_map"])
        if map_key not in representation_maps:
            raise ValueError(f"unknown Riesz feature map: {map_key}")
        feature_map = representation_maps[map_key]
        representers, diagnostics = crossfit_recursive_riesz(
            estimation,
            feature_map,
            assignments,
            q_matrices,
            int(specification["degree"]),
            float(specification["ridge_constant"]),
            str(specification["projection"]),
        )
        riesz_rows.extend(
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
            contribution = recursive_riesz_contribution(
                estimation, q_components[delta], representers[delta]
            )
            if not np.isfinite(contribution).all():
                raise FloatingPointError(f"nonfinite Riesz contribution: {method}/{delta}")
            contributions[delta] = contribution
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
                        "mean_absolute_error_vs_true_density_ratio": float(
                            np.mean(np.abs(fitted - target))
                        ),
                        "correlation_with_true_density_ratio": _correlation(fitted, target),
                        "true_ratio_mean": float(np.mean(target)),
                        "true_ratio_p99": float(np.quantile(target, 0.99)),
                        "true_ratio_maximum": float(np.max(target)),
                    }
                )
        contrast = contributions[high] - contributions[low]
        estimate_rows.append(
            {
                "method": method,
                "base_method": method,
                "estimator": "recursive_riesz",
                "method_family": "recursive_riesz",
                "target": TARGET,
                "if_variance": float(np.var(contrast, ddof=1)),
                **mean_estimate(contrast, clusters),
            }
        )

    common = {
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "n": n,
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": int(replication),
        "discovery_seed": int(discovery_seed),
        "estimation_seed": int(estimation_seed),
    }
    selector_rows: list[dict[str, Any]] = []
    for method, rows in (
        ("treatment_lasso", treatment_rows),
        ("outcome_lasso", outcome_rows),
        ("loal_algorithmic_adaptation", loal_rows),
    ):
        selector_rows.extend({"method": method, **row} for row in rows)
    maximum_normal_error = max(float(row["normal_equation_error"]) for row in riesz_rows)
    cap_violations = sum(
        int(
            str(row["projection"]) == "positive_sqrt_n"
            and (
                float(row["projected_negative_fraction"]) > 0.0
                or float(row["heldout_negative_fraction"]) > 0.0
                or float(row["projected_maximum_absolute"])
                > float(row["projection_cap"]) + 1e-10
                or float(row["heldout_maximum_absolute"])
                > float(row["projection_cap"]) + 1e-10
            )
        )
        for row in riesz_rows
    )
    return {
        "estimates": [{**common, **row} for row in estimate_rows],
        "weights": [{**common, **row} for row in weight_rows],
        "riesz_diagnostics": [{**common, **row} for row in riesz_rows],
        "analytic_comparison": [{**common, **row} for row in analytic_rows],
        "representation_maps": [{**common, **row} for row in representation_rows],
        "outcome_map_audit": [
            {**common, **row} for row in outcome_map_audit.to_dict("records")
        ],
        "roles": [{**common, **role_metrics}],
        "selectors": [{**common, **row} for row in selector_rows],
        "g_diagnostics": [{**common, **row} for row in g_rows],
        "feature_maps": [{**common, **row} for row in feature_rows],
        "q_fit": [{**common, **row} for row in q_fit_rows],
        "nonlinear_diagnostics": [
            {**common, **row} for row in nonlinear_rows.to_dict("records")
        ],
        "fold_support": [{**common, **row} for row in support_rows],
        "integrity": [
            {
                **common,
                "q_identity_error": q_identity_maximum,
                "normalization_error": normalization_error,
                "maximum_normal_equation_error": maximum_normal_error,
                "fold_unassigned": int((assignments < 0).sum()),
                "fold_support_violations": int(support_violations),
                "history_only_violations": 0,
                "nonlinear_evidence_integrity": bool(
                    nonlinear_integrity["integrity_pass"]
                ),
                "braked_projection_cap_violations": int(cap_violations),
                "dynamic_balance_nonconvergence": int(
                    sum(not bool(row["converged"]) for row in balance_rows)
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
        performance["estimator"].eq("recursive_riesz")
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
    tail_summary = (
        diagnostics.groupby(["method", "projection"], as_index=False)
        .agg(
            maximum_normal_equation_error=("normal_equation_error", "max"),
            maximum_heldout_negative_fraction=("heldout_negative_fraction", "max"),
            mean_maximum_absolute_representer=("heldout_maximum_absolute", "mean"),
            maximum_absolute_representer=("heldout_maximum_absolute", "max"),
            maximum_projection_cap=("projection_cap", "max"),
            mean_heldout_moment_l2=("heldout_moment_l2", "mean"),
            maximum_heldout_moment=("heldout_moment_maximum", "max"),
            mean_heldout_riesz_loss=("heldout_riesz_loss", "mean"),
            maximum_condition_number=("condition_number", "max"),
            pinv_frequency=("used_pinv", "mean"),
        )
    )
    summary = performance_summary.merge(
        tail_summary, on="method", how="left", validate="one_to_one"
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
    unbraked_tail = (
        summary["maximum_heldout_negative_fraction"].le(
            float(viability["maximum_negative_fraction"])
        )
        & summary["mean_maximum_absolute_representer"].le(
            float(viability["maximum_mean_absolute_representer"])
        )
    )
    braked_tail = (
        summary["maximum_heldout_negative_fraction"].le(0.0)
        & summary["maximum_absolute_representer"].le(
            summary["maximum_projection_cap"] + 1e-10
        )
    )
    summary["tail_pass"] = np.where(
        summary["projection"].eq("positive_sqrt_n"), braked_tail, unbraked_tail
    )
    summary["normal_equation_pass"] = summary[
        "maximum_normal_equation_error"
    ].le(float(thresholds["maximum_normal_equation_error"]))
    summary["candidate_component_pass"] = (
        summary["performance_pass"]
        & summary["tail_pass"]
        & summary["normal_equation_pass"]
    )
    return (
        candidates.sort_values(["cell_id", "rmse", "base_method"]).reset_index(
            drop=True
        ),
        summary.sort_values(
            ["mean_relative_rmse_improvement", "method"],
            ascending=[False, True],
        ).reset_index(drop=True),
    )


def _integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cell_count: int,
    replications: int,
) -> dict[str, Any]:
    integrity = frames["integrity"]
    duplicate_keys = {
        "estimates": int(
            frames["estimates"].duplicated(
                ["cell_id", "replication", "method"]
            ).sum()
        ),
        "weights": int(
            frames["weights"].duplicated(
                ["cell_id", "replication", "base_method", "delta"]
            ).sum()
        ),
        "riesz_diagnostics": int(
            frames["riesz_diagnostics"].duplicated(
                [
                    "cell_id",
                    "replication",
                    "method",
                    "fold",
                    "delta",
                    "decision_time",
                ]
            ).sum()
        ),
        "representation_maps": int(
            frames["representation_maps"].duplicated(
                ["cell_id", "replication", "method", "decision_time"]
            ).sum()
        ),
    }
    required_numeric = {
        "estimates": ["estimate", "se", "ci_lower", "ci_upper", "if_variance"],
        "weights": ["mean", "p99", "maximum", "ess_fraction"],
        "riesz_diagnostics": [
            "heldout_riesz_loss",
            "heldout_moment_l2",
            "heldout_maximum_absolute",
            "normal_equation_error",
            "condition_number",
        ],
        "analytic_comparison": [
            "rmse_vs_true_density_ratio",
            "mean_absolute_error_vs_true_density_ratio",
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
        "duplicate_keys": duplicate_keys,
        "nonfinite_values": nonfinite,
        "maximum_q_identity_error": float(integrity["q_identity_error"].max()),
        "maximum_normalization_error": float(integrity["normalization_error"].max()),
        "maximum_normal_equation_error": float(
            integrity["maximum_normal_equation_error"].max()
        ),
        "fold_unassigned": int(integrity["fold_unassigned"].sum()),
        "fold_support_violations": int(integrity["fold_support_violations"].sum()),
        "history_only_violations": int(integrity["history_only_violations"].sum()),
        "nonlinear_evidence_integrity_all": bool(
            integrity["nonlinear_evidence_integrity"].all()
        ),
        "braked_projection_cap_violations": int(
            integrity["braked_projection_cap_violations"].sum()
        ),
        "dynamic_balance_nonconvergence": int(
            integrity["dynamic_balance_nonconvergence"].sum()
        ),
        "patient_level_trajectories_persisted": False,
    }
    audit["integrity_pass"] = bool(
        len(integrity) == cell_count * replications
        and not any(duplicate_keys.values())
        and not any(nonfinite.values())
        and audit["maximum_q_identity_error"]
        <= float(thresholds["maximum_q_identity_error"])
        and audit["maximum_normalization_error"] <= 1e-10
        and audit["maximum_normal_equation_error"]
        <= float(thresholds["maximum_normal_equation_error"])
        and audit["fold_unassigned"] == 0
        and audit["fold_support_violations"] == 0
        and audit["history_only_violations"] == 0
        and audit["nonlinear_evidence_integrity_all"]
        and audit["braked_projection_cap_violations"] == 0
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
        "stage": "V3_Stage_2d_recursive_riesz_component_pilot",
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
        "best_maximum_negative_fraction": float(
            best["maximum_heldout_negative_fraction"]
        ),
        "best_mean_maximum_absolute_representer": float(
            best["mean_maximum_absolute_representer"]
        ),
        "candidate_component_pass_any": pass_any,
        "recursive_riesz_viability_pass": viability_pass,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "honest_riesz_development_open": viability_pass,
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
        "--config", default="configs/v3_stage2d_recursive_riesz_pilot_v1.json"
    )
    parser.add_argument("--mode", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    started = time.time()
    config = load_json(args.config)
    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(config["base_dgp_config"])
    stage1 = load_json(config["stage1_config"])
    role_benchmark = load_json(config["role_benchmark_config"])
    role_config = load_json(config["role_threshold_config"])
    oracle_roles = pd.read_csv(PROJECT_ROOT / config["oracle_roles_path"])
    truth = pd.read_csv(PROJECT_ROOT / config["truth_path"])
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
        "riesz_diagnostics",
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
        performance, frames["riesz_diagnostics"], config
    )
    integrity = _integrity_audit(frames, config, len(cells), replications)
    gate = _build_gate(candidate_summary, args.mode, integrity)

    output_files = {
        "v3_stage2d_estimates_by_replication.csv": frames["estimates"],
        "v3_stage2d_performance_by_cell.csv": performance,
        "v3_stage2d_comparison_by_cell.csv": comparison,
        "v3_stage2d_candidate_summary.csv": candidate_summary,
        "v3_stage2d_manual_weight_diagnostics.csv": frames["weights"],
        "v3_stage2d_riesz_diagnostics.csv": frames["riesz_diagnostics"],
        "v3_stage2d_riesz_vs_analytic.csv": frames["analytic_comparison"],
        "v3_stage2d_representation_maps.csv": frames["representation_maps"],
        "v3_stage2d_outcome_map_audit.csv": frames["outcome_map_audit"],
        "v3_stage2d_role_metrics.csv": frames["roles"],
        "v3_stage2d_selector_diagnostics.csv": frames["selectors"],
        "v3_stage2d_g_fit_diagnostics.csv": frames["g_diagnostics"],
        "v3_stage2d_crossfit_feature_maps.csv": frames["feature_maps"],
        "v3_stage2d_q_fit_diagnostics.csv": frames["q_fit"],
        "v3_stage2d_nonlinear_role_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage2d_fold_support.csv": frames["fold_support"],
        "v3_stage2d_integrity_by_replication.csv": frames["integrity"],
        "v3_stage2d_truth.csv": truth.loc[truth["target"].eq(TARGET)].copy(),
    }
    for filename, frame in output_files.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage2d_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    (output_root / "v3_stage2d_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )

    source_paths = [
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / args.config,
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_recursive_riesz.py",
    ]
    manifest = {
        "stage": "V3_Stage_2d_recursive_riesz_component_pilot",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(),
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
            str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths
        },
        "output_sha256": {
            filename: sha256(output_root / filename)
            for filename in [
                *output_files,
                "v3_stage2d_integrity.json",
                "v3_stage2d_gate.json",
            ]
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
