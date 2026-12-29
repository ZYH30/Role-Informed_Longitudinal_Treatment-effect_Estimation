"""Honest-selection refit inference for the Stage-5 architecture pilot.

Selection is performed on an independent outer cohort.  This module only
fits/evaluates the selected factorized g-formula on estimation trajectories
and computes a two-sample delete-group refit variance.  Validation-fold
outcomes are never needed for the plug-in effect prediction.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_factorized_gformula import (
    _stage0_value,
    _terminal_value,
    fit_factorized_gformula,
)
from src.estimation.v3_oracle_nested_q import fixed_policy_probability


NORMAL_975 = 1.959963984540054


def balanced_group_assignments(n: int, groups: int, seed: int) -> np.ndarray:
    """Return shuffled group labels whose sizes differ by at most one."""
    if groups < 2 or groups > n:
        raise ValueError("delete groups must be between 2 and n")
    labels = np.arange(n, dtype=int) % int(groups)
    np.random.default_rng(int(seed)).shuffle(labels)
    sizes = np.bincount(labels, minlength=groups)
    if int(sizes.max() - sizes.min()) > 1:
        raise AssertionError("delete-group assignment is not balanced")
    return labels


def apply_precision_role(
    data: pd.DataFrame, include_precision_s: bool
) -> pd.DataFrame:
    """Apply the learned precision-only role without altering protected state."""
    if "S" not in data:
        raise ValueError("factorized data require precision candidate S")
    output = data.copy()
    if not include_precision_s:
        output["S"] = 0.0
    return output


def _natural_outcome_probability(model: Any, data: pd.DataFrame) -> np.ndarray:
    required = ["C", "S", "L2", "A0", "A1", "A2"]
    missing = sorted(set(required).difference(data.columns))
    if missing:
        raise ValueError(f"outcome prediction missing columns: {missing}")
    return _terminal_value(
        model,
        data["C"].to_numpy(dtype=float),
        data["S"].to_numpy(dtype=float),
        data["L2"].to_numpy(dtype=float),
        data["A0"].to_numpy(dtype=float),
        data["A1"].to_numpy(dtype=float),
        data["A2"].to_numpy(dtype=float),
    )


def select_factorized_structure(
    data: pd.DataFrame,
    assignments: np.ndarray,
    factorized_config: dict[str, Any],
    one_se_multiplier: float,
    seed: int,
) -> tuple[str, pd.DataFrame, dict[str, float | str | bool]]:
    """Select shared versus time-specific action effects by a paired one-SE rule."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid nuisance-selection fold assignments")
    if one_se_multiplier < 0:
        raise ValueError("one-SE multiplier must be nonnegative")
    candidates = {
        "factorized_shared_action": True,
        "factorized_time_specific": False,
    }
    loss_by_method = {
        method: np.full(len(data), np.nan, dtype=float) for method in candidates
    }
    rows: list[dict[str, Any]] = []
    for method_index, (method, shared) in enumerate(candidates.items()):
        config = deepcopy(factorized_config)
        config["shared_action_effect"] = bool(shared)
        for fold_value in sorted(np.unique(assignments)):
            fold = int(fold_value)
            train = np.flatnonzero(assignments != fold)
            valid = np.flatnonzero(assignments == fold)
            model, diagnostic = fit_factorized_gformula(
                data.iloc[train], config, int(seed) + 10000 * method_index + 100 * fold
            )
            probability = np.clip(
                _natural_outcome_probability(model, data.iloc[valid]),
                1e-12,
                1.0 - 1e-12,
            )
            outcome = data.iloc[valid]["Y"].to_numpy(dtype=float)
            loss_by_method[method][valid] = -(
                outcome * np.log(probability)
                + (1.0 - outcome) * np.log(1.0 - probability)
            )
            rows.append(
                {
                    "method": method,
                    "fold": fold,
                    "training_rows": int(len(train)),
                    "validation_rows": int(len(valid)),
                    "validation_log_loss": float(
                        np.mean(loss_by_method[method][valid])
                    ),
                    **diagnostic,
                }
            )
    if any(np.any(~np.isfinite(values)) for values in loss_by_method.values()):
        raise FloatingPointError("nonfinite nuisance-selection loss")

    shared_loss = loss_by_method["factorized_shared_action"]
    time_loss = loss_by_method["factorized_time_specific"]
    paired_difference = shared_loss - time_loss
    difference_mean = float(np.mean(paired_difference))
    difference_se = float(np.std(paired_difference, ddof=1) / np.sqrt(len(data)))
    threshold = float(one_se_multiplier) * difference_se
    selected = (
        "factorized_shared_action"
        if difference_mean <= threshold
        else "factorized_time_specific"
    )
    summary: dict[str, float | str | bool] = {
        "selected_method": selected,
        "shared_mean_log_loss": float(np.mean(shared_loss)),
        "time_specific_mean_log_loss": float(np.mean(time_loss)),
        "paired_shared_minus_time_loss": difference_mean,
        "paired_loss_standard_error": difference_se,
        "one_se_threshold": threshold,
        "shared_selected": selected == "factorized_shared_action",
        "selection_outcomes_used": True,
    }
    return selected, pd.DataFrame(rows), summary


def factorized_policy_contrast(
    model: Any,
    baseline: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    quadrature_order: int,
    batch_size: int,
) -> np.ndarray:
    """Evaluate the stage-0 policy contrast without reading observed outcomes."""
    required = {"C", "S", "L0"}
    missing = sorted(required.difference(baseline.columns))
    if missing:
        raise ValueError(f"baseline effect evaluation missing columns: {missing}")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0:
        raise ValueError("Stage-5 contrast requires exactly two positive deltas")
    from src.estimation.v3_oracle_nested_q import standard_normal_quadrature

    nodes, weights = standard_normal_quadrature(int(quadrature_order))
    levels = {delta: np.full(len(baseline), np.nan) for delta in delta_values}
    for start in range(0, len(baseline), int(batch_size)):
        stop = min(start + int(batch_size), len(baseline))
        block = baseline.iloc[start:stop]
        c = block["C"].to_numpy(dtype=float)
        s = block["S"].to_numpy(dtype=float)
        l0 = block["L0"].to_numpy(dtype=float)
        for delta in delta_values:
            q0 = _stage0_value(
                model, c, s, l0, 0.0, policy, delta, nodes, weights
            )
            q1 = _stage0_value(
                model, c, s, l0, 1.0, policy, delta, nodes, weights
            )
            probability = fixed_policy_probability(c, l0, 0.0, policy, delta)
            levels[delta][start:stop] = (1.0 - probability) * q0 + probability * q1
    if any(np.any(~np.isfinite(values)) for values in levels.values()):
        raise FloatingPointError("nonfinite Stage-5 factorized policy prediction")
    return levels[delta_values[1]] - levels[delta_values[0]]


def crossfit_factorized_contrast_with_auxiliary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    shared_action_effect: bool,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cross-fit target predictions, optionally augmenting every fit with source data."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid target cross-fit assignments")
    if len(np.unique(assignments)) < 2:
        raise ValueError("at least two target cross-fit folds are required")
    config = deepcopy(factorized_config)
    config["shared_action_effect"] = bool(shared_action_effect)
    output = np.full(len(target), np.nan)
    rows: list[dict[str, Any]] = []
    source_rows = 0 if auxiliary_source is None else len(auxiliary_source)
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        training = target.iloc[train]
        if auxiliary_source is not None:
            training = pd.concat([training, auxiliary_source], ignore_index=True)
        model, diagnostic = fit_factorized_gformula(
            training, config, int(seed) + 1000 * fold
        )
        baseline = target.iloc[valid][["C", "S", "L0"]]
        output[valid] = factorized_policy_contrast(
            model,
            baseline,
            policy,
            deltas,
            int(config["quadrature_order"]),
            int(config["batch_size"]),
        )
        rows.append(
            {
                "fold": fold,
                "target_training_rows": int(len(train)),
                "source_training_rows": int(source_rows),
                "target_validation_rows": int(len(valid)),
                "evaluation_outcome_columns_read": 0,
                **diagnostic,
            }
        )
    if np.any(~np.isfinite(output)):
        raise FloatingPointError("missing cross-fit Stage-5 contrast prediction")
    return output, pd.DataFrame(rows)


def _delete_group_variance(estimates: np.ndarray) -> float:
    estimates = np.asarray(estimates, dtype=float)
    if len(estimates) < 2 or np.any(~np.isfinite(estimates)):
        raise ValueError("delete-group variance needs at least two finite estimates")
    return float((len(estimates) - 1.0) / len(estimates) * np.sum(
        np.square(estimates - estimates.mean())
    ))


def two_sample_delete_group_refit(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    target_groups: np.ndarray,
    source_groups: np.ndarray | None,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    shared_action_effect: bool,
    seed: int,
    critical_value: float = NORMAL_975,
) -> tuple[dict[str, float | int], pd.DataFrame, pd.DataFrame]:
    """Refit target and source delete-groups separately and sum variances."""
    assignments = np.asarray(assignments, dtype=int)
    target_groups = np.asarray(target_groups, dtype=int)
    if len(target_groups) != len(target):
        raise ValueError("target delete-group labels have wrong length")
    if auxiliary_source is None and source_groups is not None:
        raise ValueError("source groups supplied without auxiliary source")
    if auxiliary_source is not None:
        if source_groups is None or len(source_groups) != len(auxiliary_source):
            raise ValueError("source delete-group labels have wrong length")
        source_groups = np.asarray(source_groups, dtype=int)

    full_values, full_diagnostics = crossfit_factorized_contrast_with_auxiliary(
        target,
        assignments,
        auxiliary_source,
        policy,
        deltas,
        factorized_config,
        shared_action_effect,
        int(seed),
    )
    estimate = float(np.mean(full_values))
    naive_se = float(np.std(full_values, ddof=1) / np.sqrt(len(full_values)))
    refit_rows: list[dict[str, Any]] = []

    target_estimates: list[float] = []
    for group in sorted(np.unique(target_groups)):
        keep = target_groups != int(group)
        values, diagnostics = crossfit_factorized_contrast_with_auxiliary(
            target.loc[keep].reset_index(drop=True),
            assignments[keep],
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            shared_action_effect,
            int(seed) + 100000 + 1000 * int(group),
        )
        value = float(np.mean(values))
        target_estimates.append(value)
        refit_rows.append(
            {
                "deleted_source": "target",
                "deleted_group": int(group),
                "estimate": value,
                "remaining_target_rows": int(keep.sum()),
                "remaining_source_rows": int(
                    0 if auxiliary_source is None else len(auxiliary_source)
                ),
                "nonconverged_outcome_fits": int(
                    (~diagnostics["outcome_converged"].astype(bool)).sum()
                ),
                "evaluation_outcome_columns_read": int(
                    diagnostics["evaluation_outcome_columns_read"].sum()
                ),
            }
        )
    target_estimates_array = np.asarray(target_estimates)
    target_variance = _delete_group_variance(target_estimates_array)

    source_estimates: list[float] = []
    if auxiliary_source is not None:
        assert source_groups is not None
        for group in sorted(np.unique(source_groups)):
            keep = source_groups != int(group)
            source_subset = auxiliary_source.loc[keep].reset_index(drop=True)
            values, diagnostics = crossfit_factorized_contrast_with_auxiliary(
                target,
                assignments,
                source_subset,
                policy,
                deltas,
                factorized_config,
                shared_action_effect,
                int(seed) + 300000 + 1000 * int(group),
            )
            value = float(np.mean(values))
            source_estimates.append(value)
            refit_rows.append(
                {
                    "deleted_source": "source",
                    "deleted_group": int(group),
                    "estimate": value,
                    "remaining_target_rows": int(len(target)),
                    "remaining_source_rows": int(keep.sum()),
                    "nonconverged_outcome_fits": int(
                        (~diagnostics["outcome_converged"].astype(bool)).sum()
                    ),
                    "evaluation_outcome_columns_read": int(
                        diagnostics["evaluation_outcome_columns_read"].sum()
                    ),
                }
            )
        source_variance = _delete_group_variance(np.asarray(source_estimates))
    else:
        source_variance = 0.0

    variance = target_variance + source_variance
    refit_se = float(np.sqrt(max(variance, 0.0)))
    summary: dict[str, float | int] = {
        "estimate": estimate,
        "naive_se": naive_se,
        "naive_ci_lower": estimate - float(critical_value) * naive_se,
        "naive_ci_upper": estimate + float(critical_value) * naive_se,
        "target_delete_group_variance": target_variance,
        "source_delete_group_variance": source_variance,
        "refit_variance": variance,
        "refit_se": refit_se,
        "refit_ci_lower": estimate - float(critical_value) * refit_se,
        "refit_ci_upper": estimate + float(critical_value) * refit_se,
        "target_delete_groups": int(len(target_estimates)),
        "source_delete_groups": int(len(source_estimates)),
        "full_fit_nonconverged_outcome_fits": int(
            (~full_diagnostics["outcome_converged"].astype(bool)).sum()
        ),
        "full_fit_evaluation_outcome_columns_read": int(
            full_diagnostics["evaluation_outcome_columns_read"].sum()
        ),
    }
    return summary, pd.DataFrame(refit_rows), full_diagnostics
