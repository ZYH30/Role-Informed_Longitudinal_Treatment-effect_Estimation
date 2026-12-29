"""Outer-honest selected-Q refit inference for HN-TEG.

The architecture is selected on an independent cohort before this module is
called.  This module therefore holds that choice fixed and refits only the
selected Q architecture on estimation-cohort delete groups.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_finite_v_refit_inference import finite_v_refit_interval
from src.estimation.v3_history_retentive_refit_inference import (
    PRIMARY_MODE as HISTORY,
    _delete_group_variance,
    crossfit_history_retentive_contrast_with_auxiliary,
)
from src.estimation.v3_honest_refit_inference import (
    NORMAL_975,
    crossfit_factorized_contrast_with_auxiliary,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import ANCHOR


ARCHITECTURES = (ANCHOR, HISTORY)


def crossfit_selected_q_contrast(
    estimation: pd.DataFrame,
    assignments: np.ndarray,
    selected_architecture: str,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cross-fit one architecture fixed by an independent selection sample."""
    if selected_architecture == ANCHOR:
        values, diagnostics = crossfit_factorized_contrast_with_auxiliary(
            estimation,
            assignments,
            None,
            policy,
            deltas,
            factorized_config,
            True,
            int(seed),
        )
        diagnostics = diagnostics.copy()
        diagnostics["observed_history_retained"] = False
        diagnostics["oracle_u_used"] = False
    elif selected_architecture == HISTORY:
        values, diagnostics = crossfit_history_retentive_contrast_with_auxiliary(
            estimation,
            assignments,
            None,
            policy,
            deltas,
            factorized_config,
            int(seed),
            HISTORY,
        )
    else:
        raise ValueError(f"unsupported HN-TEG architecture: {selected_architecture}")
    diagnostics = diagnostics.copy()
    diagnostics["selected_architecture"] = selected_architecture
    diagnostics["architecture_fixed_from_independent_selection"] = True
    diagnostics["selection_rerun_on_estimation"] = False
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("nonfinite selected-Q cross-fit contrast")
    return values, diagnostics


def selected_q_delete_group_refit(
    estimation: pd.DataFrame,
    assignments: np.ndarray,
    delete_groups: np.ndarray,
    selected_architecture: str,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
    alpha: float = 0.05,
    normal_critical: float = NORMAL_975,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Refit the fixed selected Q on every estimation delete group."""
    assignments = np.asarray(assignments, dtype=int)
    delete_groups = np.asarray(delete_groups, dtype=int)
    if len(assignments) != len(estimation) or len(delete_groups) != len(estimation):
        raise ValueError("estimation assignments and delete groups must align")
    groups = sorted(np.unique(delete_groups))
    if len(groups) < 2:
        raise ValueError("selected-Q inference requires at least two delete groups")
    full_values, full_diagnostics = crossfit_selected_q_contrast(
        estimation,
        assignments,
        selected_architecture,
        policy,
        deltas,
        factorized_config,
        int(seed),
    )
    estimate = float(np.mean(full_values))
    naive_se = float(np.std(full_values, ddof=1) / np.sqrt(len(full_values)))
    delete_estimates: list[float] = []
    refit_rows: list[dict[str, Any]] = []
    for group_value in groups:
        group = int(group_value)
        keep = delete_groups != group
        subset_assignments = assignments[keep]
        if len(np.unique(subset_assignments)) < 2:
            raise ValueError("delete group removed too many cross-fit folds")
        refit_seed = int(seed) + 100000 + 1000 * group
        values, diagnostics = crossfit_selected_q_contrast(
            estimation.loc[keep].reset_index(drop=True),
            subset_assignments,
            selected_architecture,
            policy,
            deltas,
            factorized_config,
            refit_seed,
        )
        value = float(np.mean(values))
        delete_estimates.append(value)
        refit_rows.append(
            {
                "deleted_group": group,
                "estimate": value,
                "remaining_estimation_rows": int(keep.sum()),
                "refit_seed": refit_seed,
                "q_fold_fits": int(len(diagnostics)),
                "selected_architecture": selected_architecture,
                "architecture_fixed_from_independent_selection": True,
                "selection_rerun_on_estimation": False,
                "nonconverged_outcome_fits": int(
                    (~diagnostics["outcome_converged"].astype(bool)).sum()
                ),
                "oracle_u_use_violations": int(
                    diagnostics["oracle_u_used"].astype(bool).sum()
                ),
                "effect_evaluation_outcome_columns_read": int(
                    diagnostics["evaluation_outcome_columns_read"].sum()
                ),
                "history_retention_violations": int(
                    0
                    if selected_architecture == ANCHOR
                    else (~diagnostics["observed_history_retained"].astype(bool)).sum()
                ),
            }
        )
    target_variance = _delete_group_variance(np.asarray(delete_estimates))
    refit_se = float(np.sqrt(max(target_variance, 0.0)))
    inference: dict[str, Any] = {
        "estimate": estimate,
        "naive_se": naive_se,
        "naive_ci_lower": estimate - float(normal_critical) * naive_se,
        "naive_ci_upper": estimate + float(normal_critical) * naive_se,
        "target_delete_group_variance": target_variance,
        "source_delete_group_variance": 0.0,
        "refit_variance": target_variance,
        "refit_se": refit_se,
        "refit_ci_lower": estimate - float(normal_critical) * refit_se,
        "refit_ci_upper": estimate + float(normal_critical) * refit_se,
        "target_delete_groups": int(len(delete_estimates)),
        "source_delete_groups": 0,
        "selected_architecture": selected_architecture,
        "full_fit_seed": int(seed),
        "architecture_fixed_from_independent_selection": True,
        "selection_rerun_on_estimation": False,
        "fixed_causal_target": True,
        "full_fit_nonconverged_outcome_fits": int(
            (~full_diagnostics["outcome_converged"].astype(bool)).sum()
        ),
        "full_fit_oracle_u_use_violations": int(
            full_diagnostics["oracle_u_used"].astype(bool).sum()
        ),
        "full_fit_effect_evaluation_outcome_columns_read": int(
            full_diagnostics["evaluation_outcome_columns_read"].sum()
        ),
        "full_fit_history_retention_violations": int(
            0
            if selected_architecture == ANCHOR
            else (~full_diagnostics["observed_history_retained"].astype(bool)).sum()
        ),
    }
    inference.update(finite_v_refit_interval(inference, float(alpha)))
    return inference, pd.DataFrame(refit_rows), full_diagnostics, full_values
