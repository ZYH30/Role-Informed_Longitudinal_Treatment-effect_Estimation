"""Calibration-constrained sequential target-risk source borrowing.

CC-STR preserves the full-borrowing endpoint after Source Gate PASS unless a
full longitudinal residual-risk candidate also passes target calibration,
weight, convergence, and fold-value stability brakes.  Source qualification is
external to this module and remains an identification veto.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_history_retentive_sequential_score import (
    crossfit_behavior_matrix,
    crossfit_history_endpoint_components,
    sequential_target_risk_summary,
)
from src.estimation.v3_target_aware_source_shrinkage import (
    METHOD_ANCHOR,
    METHOD_TARGET,
    crossfit_target_aware_source_shrinkage,
)


METHOD_CC_STR = "cc_str_adaptive"


def _plugin(endpoint: dict[str, Any], deltas: list[float]) -> np.ndarray:
    low, high = sorted(map(float, deltas))
    return (
        endpoint["components"][high]["integrated"][:, 0]
        - endpoint["components"][low]["integrated"][:, 0]
    )


def _fold_sd(
    values: np.ndarray, assignments: np.ndarray
) -> float:
    means = [
        float(np.mean(values[assignments == fold]))
        for fold in sorted(np.unique(assignments))
    ]
    return float(np.std(means, ddof=1))


def apply_cc_str_brakes(
    score: dict[str, Any],
    candidate_value_fold_sd: float,
    anchor_value_fold_sd: float,
    fits_converged: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply the prospectively frozen CC-STR joint departure rule."""
    tolerance = float(config["numeric_tolerance"])
    checks = {
        "alpha_brake_pass": float(score["analytic_alpha"])
        <= float(config["departure_alpha_upper"]),
        "uncertainty_brake_pass": float(
            score["risk_improvement_one_sided_lower"]
        )
        > 0.0,
        "fold_brake_pass": int(score["improving_folds"])
        >= int(config["minimum_improving_folds"]),
        "bias_brake_pass": abs(float(score["analytic_bias_proxy"]))
        <= abs(float(score["anchor_bias_proxy"]))
        + float(config["bias_proxy_tolerance"])
        + tolerance,
        "weight_brake_pass": float(score["raw_weight_p99"])
        <= float(config["maximum_raw_weight_p99"])
        and float(score["capped_weight_fraction"])
        <= float(config["maximum_capped_weight_fraction"]),
        "convergence_brake_pass": bool(fits_converged),
        "log_loss_brake_pass": float(score["natural_log_loss_difference"])
        <= float(config["calibration_se_multiplier"])
        * float(score["natural_log_loss_difference_se"])
        + tolerance,
        "brier_brake_pass": float(score["natural_brier_difference"])
        <= float(config["calibration_se_multiplier"])
        * float(score["natural_brier_difference_se"])
        + tolerance,
        "value_stability_brake_pass": float(candidate_value_fold_sd)
        <= float(config["value_sd_ratio"]) * float(anchor_value_fold_sd)
        + float(config["value_sd_absolute_tolerance"])
        + tolerance,
    }
    departure = bool(all(checks.values()))
    failed = [name.removesuffix("_brake_pass") for name, value in checks.items() if not value]
    return {
        **checks,
        "departed_from_anchor": departure,
        "selected_alpha": float(score["analytic_alpha"]) if departure else 1.0,
        "selection_reason": (
            "joint_evidence_departure"
            if departure
            else "anchor_abstention:" + "|".join(failed)
        ),
    }


def crossfit_cc_str(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    policy: dict[str, float],
    deltas: list[float],
    factorized_config: dict[str, Any],
    target_risk_config: dict[str, Any],
    outcome_seed: int,
    behavior_seed: int,
) -> tuple[
    dict[str, np.ndarray],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Cross-fit CC-STR, respecting an upstream source veto."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or len(np.unique(assignments)) < 2:
        raise ValueError("invalid CC-STR cross-fit assignments")

    if auxiliary_source is None:
        old_predictions, fits, _, _, old_selector = (
            crossfit_target_aware_source_shrinkage(
                target,
                assignments,
                None,
                policy,
                deltas,
                factorized_config,
                target_risk_config,
                outcome_seed,
                behavior_seed,
            )
        )
        target_prediction = old_predictions[METHOD_TARGET]
        predictions = {
            METHOD_CC_STR: target_prediction.copy(),
            METHOD_ANCHOR: target_prediction.copy(),
            METHOD_TARGET: target_prediction.copy(),
        }
        selector = {
            **old_selector,
            "selection_reason": "source_veto_target_only",
            "full_sequential_score_used": False,
            "natural_calibration_brake_used": False,
            "candidate_value_fold_sd": float(
                old_selector["target_value_fold_sd"]
            ),
            "anchor_value_fold_sd": float(
                old_selector["target_value_fold_sd"]
            ),
            "alpha_brake_pass": True,
            "uncertainty_brake_pass": True,
            "fold_brake_pass": True,
            "log_loss_brake_pass": True,
            "brier_brake_pass": True,
            "value_stability_brake_pass": True,
            "selection_uses_truth": False,
        }
        return predictions, fits, pd.DataFrame(), pd.DataFrame(), selector

    endpoints, fits = crossfit_history_endpoint_components(
        target,
        assignments,
        auxiliary_source,
        policy,
        deltas,
        factorized_config,
        outcome_seed,
    )
    behavior, behavior_rows = crossfit_behavior_matrix(
        target,
        assignments,
        target_risk_config,
        behavior_seed,
    )
    score = sequential_target_risk_summary(
        target,
        assignments,
        endpoints,
        behavior,
        policy,
        target_risk_config,
    )
    target_plugin = _plugin(endpoints["target_only"], deltas)
    pooled_plugin = _plugin(endpoints["target_plus_source"], deltas)
    analytic_alpha = float(score["analytic_alpha"])
    candidate_plugin = target_plugin + analytic_alpha * (
        pooled_plugin - target_plugin
    )
    candidate_value_fold_sd = _fold_sd(candidate_plugin, assignments)
    anchor_value_fold_sd = _fold_sd(pooled_plugin, assignments)
    fits_converged = bool(
        fits["outcome_converged"].astype(bool).all()
        and behavior_rows["converged"].astype(bool).all()
    )
    brakes = apply_cc_str_brakes(
        score,
        candidate_value_fold_sd,
        anchor_value_fold_sd,
        fits_converged,
        target_risk_config,
    )
    selected_alpha = float(brakes["selected_alpha"])
    selected = target_plugin + selected_alpha * (
        pooled_plugin - target_plugin
    )
    predictions = {
        METHOD_CC_STR: selected,
        METHOD_ANCHOR: pooled_plugin.copy(),
        METHOD_TARGET: target_plugin.copy(),
    }
    if any(np.any(~np.isfinite(values)) for values in predictions.values()):
        raise FloatingPointError("nonfinite CC-STR prediction")

    fold_sizes = {
        int(fold): int(np.sum(assignments == fold))
        for fold in np.unique(assignments)
    }
    fits = fits.copy()
    fits["target_validation_rows"] = fits["fold"].map(fold_sizes).astype(int)
    fits["effect_evaluation_outcome_columns_read"] = 0
    behavior_rows = behavior_rows.copy()
    behavior_rows["target_validation_rows"] = (
        behavior_rows["fold"].map(fold_sizes).astype(int)
    )
    behavior_rows["target_training_rows"] = len(target) - behavior_rows[
        "target_validation_rows"
    ]
    selected_target_risk = (
        float(score["analytic_target_risk"])
        if bool(brakes["departed_from_anchor"])
        else float(score["anchor_target_risk"])
    )
    selector = {
        "selector_evaluated": True,
        **brakes,
        "analytic_alpha": analytic_alpha,
        "anchor_alpha": 1.0,
        "analytic_target_risk": float(score["analytic_target_risk"]),
        "selected_target_risk": selected_target_risk,
        "anchor_target_risk": float(score["anchor_target_risk"]),
        "risk_improvement_vs_anchor": float(
            score["risk_improvement_vs_anchor"]
        ),
        "risk_improvement_standard_error": float(
            score["risk_improvement_standard_error"]
        ),
        "risk_improvement_one_sided_lower": float(
            score["risk_improvement_one_sided_lower"]
        ),
        "improving_folds": int(score["improving_folds"]),
        "minimum_improving_folds": int(
            target_risk_config["minimum_improving_folds"]
        ),
        "analytic_bias_proxy": float(score["analytic_bias_proxy"]),
        "anchor_bias_proxy": float(score["anchor_bias_proxy"]),
        "raw_weight_p99": float(score["raw_weight_p99"]),
        "raw_weight_max": float(score["raw_weight_max"]),
        "capped_weight_fraction": float(score["capped_weight_fraction"]),
        "candidate_natural_log_loss_difference": float(
            score["natural_log_loss_difference"]
        ),
        "candidate_natural_log_loss_difference_se": float(
            score["natural_log_loss_difference_se"]
        ),
        "candidate_natural_brier_difference": float(
            score["natural_brier_difference"]
        ),
        "candidate_natural_brier_difference_se": float(
            score["natural_brier_difference_se"]
        ),
        "candidate_value_fold_sd": candidate_value_fold_sd,
        "anchor_value_fold_sd": anchor_value_fold_sd,
        "plugin_target_estimate": float(score["plugin_target_estimate"]),
        "plugin_anchor_estimate": float(score["plugin_pooled_estimate"]),
        "sdr_target_estimate": float(score["sdr_target_estimate"]),
        "sdr_anchor_estimate": float(score["sdr_pooled_estimate"]),
        "full_sequential_score_used": True,
        "natural_calibration_brake_used": True,
        "selection_uses_truth": False,
    }
    risk_rows = pd.DataFrame(
        [
            {
                "row_type": "joint_candidate",
                "label": "analytic_candidate",
                **score,
                **brakes,
                "candidate_value_fold_sd": candidate_value_fold_sd,
                "anchor_value_fold_sd": anchor_value_fold_sd,
            }
        ]
    )
    return predictions, fits, behavior_rows, risk_rows, selector

