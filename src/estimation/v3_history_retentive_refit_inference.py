"""Honest refit inference with a history-retentive terminal outcome model.

This Stage-5C.2 backend changes only the terminal-Q model used by the frozen
two-sample delete-group architecture.  Source qualification, role learning,
outer selection/estimation separation, and finite-V calibration live in the
runner.  Effect evaluation reads baseline history but never observed outcome.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_history_retentive_gformula import (
    fit_history_retentive_gformula,
    history_retentive_policy_contrast,
)
from src.estimation.v3_honest_refit_inference import NORMAL_975


PRIMARY_MODE = "history_additive_shared"


def crossfit_history_retentive_contrast_with_auxiliary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
    mode: str = PRIMARY_MODE,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cross-fit target contrasts, optionally augmenting fits with source data."""
    if mode != PRIMARY_MODE:
        raise ValueError("Stage-5C.2 permits only history_additive_shared")
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid target cross-fit assignments")
    if len(np.unique(assignments)) < 2:
        raise ValueError("at least two target cross-fit folds are required")
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}
    if missing := required.difference(target.columns):
        raise ValueError(f"target missing history columns: {sorted(missing)}")
    if auxiliary_source is not None:
        if missing := required.difference(auxiliary_source.columns):
            raise ValueError(f"source missing history columns: {sorted(missing)}")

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
        model, diagnostics = fit_history_retentive_gformula(
            training,
            factorized_config,
            mode,
            int(seed) + 1000 * fold,
        )
        output[valid] = history_retentive_policy_contrast(
            model,
            target.iloc[valid][["C", "S", "L0"]],
            policy,
            deltas,
            int(factorized_config["quadrature_order"]),
            int(factorized_config["batch_size"]),
        )
        rows.append(
            {
                "fold": fold,
                "target_training_rows": int(len(train)),
                "source_training_rows": int(source_rows),
                "target_validation_rows": int(len(valid)),
                "evaluation_outcome_columns_read": 0,
                **diagnostics,
            }
        )
    if np.any(~np.isfinite(output)):
        raise FloatingPointError("missing history-retentive cross-fit contrast")
    return output, pd.DataFrame(rows)


def _delete_group_variance(estimates: np.ndarray) -> float:
    values = np.asarray(estimates, dtype=float)
    if len(values) < 2 or np.any(~np.isfinite(values)):
        raise ValueError("delete-group variance needs at least two finite estimates")
    return float(
        (len(values) - 1.0)
        / len(values)
        * np.sum(np.square(values - values.mean()))
    )


def two_sample_history_retentive_delete_group_refit(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    target_groups: np.ndarray,
    source_groups: np.ndarray | None,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
    critical_value: float = NORMAL_975,
    mode: str = PRIMARY_MODE,
) -> tuple[dict[str, float | int | str | bool], pd.DataFrame, pd.DataFrame]:
    """Refit target/source delete groups and sum their variance components."""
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

    full_values, full_diagnostics = (
        crossfit_history_retentive_contrast_with_auxiliary(
            target,
            assignments,
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            int(seed),
            mode,
        )
    )
    estimate = float(np.mean(full_values))
    naive_se = float(np.std(full_values, ddof=1) / np.sqrt(len(full_values)))
    refit_rows: list[dict[str, Any]] = []

    target_estimates: list[float] = []
    for group_value in sorted(np.unique(target_groups)):
        group = int(group_value)
        keep = target_groups != group
        values, diagnostics = crossfit_history_retentive_contrast_with_auxiliary(
            target.loc[keep].reset_index(drop=True),
            assignments[keep],
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            int(seed) + 100000 + 1000 * group,
            mode,
        )
        value = float(np.mean(values))
        target_estimates.append(value)
        refit_rows.append(
            {
                "deleted_source": "target",
                "deleted_group": group,
                "estimate": value,
                "remaining_target_rows": int(keep.sum()),
                "remaining_source_rows": int(
                    0 if auxiliary_source is None else len(auxiliary_source)
                ),
                "q_mode": mode,
                "nonconverged_outcome_fits": int(
                    (~diagnostics["outcome_converged"].astype(bool)).sum()
                ),
                "history_retention_violations": int(
                    (~diagnostics["observed_history_retained"].astype(bool)).sum()
                ),
                "oracle_u_use_violations": int(
                    diagnostics["oracle_u_used"].astype(bool).sum()
                ),
                "evaluation_outcome_columns_read": int(
                    diagnostics["evaluation_outcome_columns_read"].sum()
                ),
            }
        )
    target_variance = _delete_group_variance(np.asarray(target_estimates))

    source_estimates: list[float] = []
    if auxiliary_source is not None:
        assert source_groups is not None
        for group_value in sorted(np.unique(source_groups)):
            group = int(group_value)
            keep = source_groups != group
            source_subset = auxiliary_source.loc[keep].reset_index(drop=True)
            values, diagnostics = crossfit_history_retentive_contrast_with_auxiliary(
                target,
                assignments,
                source_subset,
                policy,
                deltas,
                factorized_config,
                int(seed) + 300000 + 1000 * group,
                mode,
            )
            value = float(np.mean(values))
            source_estimates.append(value)
            refit_rows.append(
                {
                    "deleted_source": "source",
                    "deleted_group": group,
                    "estimate": value,
                    "remaining_target_rows": int(len(target)),
                    "remaining_source_rows": int(keep.sum()),
                    "q_mode": mode,
                    "nonconverged_outcome_fits": int(
                        (~diagnostics["outcome_converged"].astype(bool)).sum()
                    ),
                    "history_retention_violations": int(
                        (~diagnostics["observed_history_retained"].astype(bool)).sum()
                    ),
                    "oracle_u_use_violations": int(
                        diagnostics["oracle_u_used"].astype(bool).sum()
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
    summary: dict[str, float | int | str | bool] = {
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
        "q_mode": mode,
        "q_architecture_selected_within_replication": False,
        "full_fit_nonconverged_outcome_fits": int(
            (~full_diagnostics["outcome_converged"].astype(bool)).sum()
        ),
        "full_fit_history_retention_violations": int(
            (~full_diagnostics["observed_history_retained"].astype(bool)).sum()
        ),
        "full_fit_oracle_u_use_violations": int(
            full_diagnostics["oracle_u_used"].astype(bool).sum()
        ),
        "full_fit_evaluation_outcome_columns_read": int(
            full_diagnostics["evaluation_outcome_columns_read"].sum()
        ),
    }
    return summary, pd.DataFrame(refit_rows), full_diagnostics

