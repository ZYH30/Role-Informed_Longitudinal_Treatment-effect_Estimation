"""Two-sample delete-group inference that reruns CC-STR nuisance selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_calibration_constrained_sequential_risk import (
    METHOD_CC_STR,
    crossfit_cc_str,
)
from src.estimation.v3_history_retentive_refit_inference import (
    PRIMARY_MODE,
    _delete_group_variance,
)
from src.estimation.v3_honest_refit_inference import NORMAL_975


def crossfit_cc_str_contrast_with_auxiliary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    policy: dict[str, float],
    deltas: list[float],
    factorized_config: dict[str, Any],
    target_risk_config: dict[str, Any],
    outcome_seed: int,
    behavior_seed: int,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return CC-STR contrasts and all selection diagnostics for one refit."""
    predictions, fits, behavior, risks, selector = crossfit_cc_str(
        target,
        assignments,
        auxiliary_source,
        policy,
        deltas,
        factorized_config,
        target_risk_config,
        outcome_seed,
        behavior_seed,
    )
    values = predictions[METHOD_CC_STR]
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("nonfinite CC-STR refit contrast")
    return values, fits, behavior, risks, selector


def _refit_record(
    deleted_source: str,
    deleted_group: int,
    estimate: float,
    remaining_target_rows: int,
    remaining_source_rows: int,
    fits: pd.DataFrame,
    behavior: pd.DataFrame,
    risks: pd.DataFrame,
    selector: dict[str, Any],
) -> dict[str, Any]:
    return {
        "deleted_source": deleted_source,
        "deleted_group": int(deleted_group),
        "estimate": float(estimate),
        "remaining_target_rows": int(remaining_target_rows),
        "remaining_source_rows": int(remaining_source_rows),
        "q_mode": PRIMARY_MODE,
        "nuisance_selector": "cc_str",
        "nuisance_selection_rerun": True,
        "selector_evaluated": bool(selector["selector_evaluated"]),
        "selected_alpha": float(selector["selected_alpha"]),
        "analytic_alpha": float(selector["analytic_alpha"]),
        "departed_from_anchor": bool(selector["departed_from_anchor"]),
        "selection_reason": str(selector["selection_reason"]),
        "full_sequential_score_used": bool(
            selector["full_sequential_score_used"]
        ),
        "natural_calibration_brake_used": bool(
            selector["natural_calibration_brake_used"]
        ),
        "selection_uses_truth": bool(selector["selection_uses_truth"]),
        "alpha_brake_pass": bool(selector["alpha_brake_pass"]),
        "uncertainty_brake_pass": bool(selector["uncertainty_brake_pass"]),
        "fold_brake_pass": bool(selector["fold_brake_pass"]),
        "bias_brake_pass": bool(selector["bias_brake_pass"]),
        "weight_brake_pass": bool(selector["weight_brake_pass"]),
        "convergence_brake_pass": bool(selector["convergence_brake_pass"]),
        "log_loss_brake_pass": bool(selector["log_loss_brake_pass"]),
        "brier_brake_pass": bool(selector["brier_brake_pass"]),
        "value_stability_brake_pass": bool(
            selector["value_stability_brake_pass"]
        ),
        "q_fit_rows": int(len(fits)),
        "behavior_fit_rows": int(len(behavior)),
        "risk_rows": int(len(risks)),
        "nonconverged_outcome_fits": int(
            (~fits["outcome_converged"].astype(bool)).sum()
        ),
        "nonconverged_behavior_fits": int(
            0 if behavior.empty else (~behavior["converged"].astype(bool)).sum()
        ),
        "history_retention_violations": int(
            (~fits["observed_history_retained"].astype(bool)).sum()
        ),
        "oracle_u_use_violations": int(fits["oracle_u_used"].astype(bool).sum()),
        "evaluation_outcome_columns_read": int(
            fits["effect_evaluation_outcome_columns_read"].sum()
        ),
    }


def two_sample_cc_str_delete_group_refit(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    target_groups: np.ndarray,
    source_groups: np.ndarray | None,
    policy: dict[str, float],
    deltas: list[float],
    factorized_config: dict[str, Any],
    target_risk_config: dict[str, Any],
    outcome_seed: int,
    behavior_seed: int,
    critical_value: float = NORMAL_975,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Refit Q and CC-STR for every target/source delete group."""
    assignments = np.asarray(assignments, dtype=int)
    target_groups = np.asarray(target_groups, dtype=int)
    if len(assignments) != len(target) or len(target_groups) != len(target):
        raise ValueError("target assignment/group length mismatch")
    if auxiliary_source is None and source_groups is not None:
        raise ValueError("source groups supplied without auxiliary source")
    if auxiliary_source is not None:
        if source_groups is None or len(source_groups) != len(auxiliary_source):
            raise ValueError("source delete-group length mismatch")
        source_groups = np.asarray(source_groups, dtype=int)

    full_values, full_fits, full_behavior, full_risks, full_selector = (
        crossfit_cc_str_contrast_with_auxiliary(
            target,
            assignments,
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            target_risk_config,
            int(outcome_seed),
            int(behavior_seed),
        )
    )
    estimate = float(np.mean(full_values))
    naive_se = float(np.std(full_values, ddof=1) / np.sqrt(len(full_values)))
    refit_rows: list[dict[str, Any]] = []

    target_estimates = []
    for group_value in sorted(np.unique(target_groups)):
        group = int(group_value)
        keep = target_groups != group
        values, fits, behavior, risks, selector = (
            crossfit_cc_str_contrast_with_auxiliary(
                target.loc[keep].reset_index(drop=True),
                assignments[keep],
                auxiliary_source,
                policy,
                deltas,
                factorized_config,
                target_risk_config,
                int(outcome_seed) + 100000 + 1000 * group,
                int(behavior_seed) + 100000 + 1000 * group,
            )
        )
        value = float(np.mean(values))
        target_estimates.append(value)
        refit_rows.append(
            _refit_record(
                "target",
                group,
                value,
                int(keep.sum()),
                0 if auxiliary_source is None else len(auxiliary_source),
                fits,
                behavior,
                risks,
                selector,
            )
        )
    target_variance = _delete_group_variance(np.asarray(target_estimates))

    source_estimates = []
    if auxiliary_source is not None:
        assert source_groups is not None
        for group_value in sorted(np.unique(source_groups)):
            group = int(group_value)
            keep = source_groups != group
            source_subset = auxiliary_source.loc[keep].reset_index(drop=True)
            values, fits, behavior, risks, selector = (
                crossfit_cc_str_contrast_with_auxiliary(
                    target,
                    assignments,
                    source_subset,
                    policy,
                    deltas,
                    factorized_config,
                    target_risk_config,
                    int(outcome_seed) + 300000 + 1000 * group,
                    int(behavior_seed) + 300000 + 1000 * group,
                )
            )
            value = float(np.mean(values))
            source_estimates.append(value)
            refit_rows.append(
                _refit_record(
                    "source",
                    group,
                    value,
                    len(target),
                    int(keep.sum()),
                    fits,
                    behavior,
                    risks,
                    selector,
                )
            )
        source_variance = _delete_group_variance(np.asarray(source_estimates))
    else:
        source_variance = 0.0

    variance = target_variance + source_variance
    refit_se = float(np.sqrt(max(variance, 0.0)))
    summary = {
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
        "q_mode": PRIMARY_MODE,
        "q_architecture_selected_within_replication": False,
        "nuisance_selector": "cc_str",
        "nuisance_selection_rerun_in_full_and_all_refits": True,
        "full_fit_selector_evaluated": bool(full_selector["selector_evaluated"]),
        "full_fit_selected_alpha": float(full_selector["selected_alpha"]),
        "full_fit_analytic_alpha": float(full_selector["analytic_alpha"]),
        "full_fit_departed_from_anchor": bool(
            full_selector["departed_from_anchor"]
        ),
        "full_fit_selection_reason": str(full_selector["selection_reason"]),
        "full_fit_selection_uses_truth": bool(full_selector["selection_uses_truth"]),
        "full_fit_nonconverged_outcome_fits": int(
            (~full_fits["outcome_converged"].astype(bool)).sum()
        ),
        "full_fit_nonconverged_behavior_fits": int(
            0
            if full_behavior.empty
            else (~full_behavior["converged"].astype(bool)).sum()
        ),
        "full_fit_history_retention_violations": int(
            (~full_fits["observed_history_retained"].astype(bool)).sum()
        ),
        "full_fit_oracle_u_use_violations": int(
            full_fits["oracle_u_used"].astype(bool).sum()
        ),
        "full_fit_evaluation_outcome_columns_read": int(
            full_fits["effect_evaluation_outcome_columns_read"].sum()
        ),
    }
    return (
        summary,
        pd.DataFrame(refit_rows),
        full_fits,
        full_behavior,
        full_risks,
        full_selector,
    )

