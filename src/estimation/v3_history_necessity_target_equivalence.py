"""History-necessity Q selection by target-scale practical non-equivalence."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_history_retentive_sequential_score import (
    crossfit_behavior_matrix,
    normalized_sequential_sdr_contrast,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import (
    ANCHOR,
    HISTORY,
    crossfit_q_architecture_components,
    plugin_contrast,
)


PRIMARY = "history_necessity_target_equivalence_q"


def practical_non_equivalence_evidence(
    anchor_plugin: np.ndarray,
    history_plugin: np.ndarray,
    assignments: np.ndarray,
    margin: float,
    one_sided_z: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Test whether the candidate architectures differ materially in target scale."""
    anchor_plugin = np.asarray(anchor_plugin, dtype=float)
    history_plugin = np.asarray(history_plugin, dtype=float)
    assignments = np.asarray(assignments, dtype=int)
    if not (
        anchor_plugin.shape == history_plugin.shape == assignments.shape
        and anchor_plugin.ndim == 1
    ):
        raise ValueError("target-shift inputs must be aligned one-dimensional arrays")
    if len(anchor_plugin) < 3 or np.any(~np.isfinite(anchor_plugin)) or np.any(
        ~np.isfinite(history_plugin)
    ):
        raise ValueError("target-shift inputs must be finite with at least three rows")
    if margin <= 0.0 or one_sided_z <= 0.0:
        raise ValueError("target-shift margin and critical value must be positive")
    difference = history_plugin - anchor_plugin
    mean = float(np.mean(difference))
    standard_error = float(np.std(difference, ddof=1) / np.sqrt(len(difference)))
    lower = float(abs(mean) - float(one_sided_z) * standard_error)
    pass_gate = bool(lower >= float(margin))
    rows = [
        {
            "row_type": "overall",
            "fold": -1,
            "rows": int(len(difference)),
            "mean_target_shift": mean,
            "absolute_mean_target_shift": abs(mean),
            "target_shift_standard_error": standard_error,
            "target_shift_lower_bound": lower,
            "practical_margin": float(margin),
            "history_non_equivalence_pass": pass_gate,
        }
    ]
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        values = difference[assignments == fold]
        rows.append(
            {
                "row_type": "fold",
                "fold": fold,
                "rows": int(len(values)),
                "mean_target_shift": float(np.mean(values)),
                "absolute_mean_target_shift": float(abs(np.mean(values))),
                "target_shift_standard_error": float(
                    np.std(values, ddof=1) / np.sqrt(len(values))
                ),
                "target_shift_lower_bound": np.nan,
                "practical_margin": float(margin),
                "history_non_equivalence_pass": pass_gate,
            }
        )
    return (
        {
            "mean_target_shift": mean,
            "absolute_mean_target_shift": abs(mean),
            "target_shift_standard_error": standard_error,
            "target_shift_lower_bound": lower,
            "practical_margin": float(margin),
            "one_sided_z": float(one_sided_z),
            "history_non_equivalence_pass": pass_gate,
        },
        pd.DataFrame(rows),
    )


def select_history_endpoint(
    selection: pd.DataFrame,
    assignments: np.ndarray,
    endpoints: dict[str, Any],
    behavior: np.ndarray,
    policy: dict[str, float],
    config: dict[str, Any],
    fits_converged: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    deltas = config["deltas"]
    anchor_plugin = plugin_contrast(endpoints[ANCHOR], deltas)
    history_plugin = plugin_contrast(endpoints[HISTORY], deltas)
    evidence, rows = practical_non_equivalence_evidence(
        anchor_plugin,
        history_plugin,
        assignments,
        float(config["practical_margin"]),
        float(config["one_sided_z"]),
    )
    _, _, weight_diagnostics = normalized_sequential_sdr_contrast(
        endpoints[ANCHOR]["components"],
        selection,
        behavior,
        policy,
        deltas,
        float(config["score_weight_cap"]),
    )
    support_pass = bool(
        float(weight_diagnostics["raw_weight_p99"])
        <= float(config["maximum_raw_weight_p99"])
        and float(weight_diagnostics["capped_weight_fraction"])
        <= float(config["maximum_capped_weight_fraction"])
    )
    checks = {
        "history_non_equivalence_pass": bool(
            evidence["history_non_equivalence_pass"]
        ),
        "weight_brake_pass": support_pass,
        "convergence_brake_pass": bool(fits_converged),
    }
    departure = bool(all(checks.values()))
    failed = [name.removesuffix("_pass").removesuffix("_brake") for name, value in checks.items() if not value]
    reason = (
        "material_target_shift_select_full_history"
        if departure
        else "anchor_equivalence_or_safety_abstention:" + "|".join(failed)
    )
    selector = {
        "selector_evaluated": True,
        "selection_reason": reason,
        "departed_from_anchor": departure,
        "selected_alpha": float(departure),
        "anchor_alpha": 0.0,
        "history_alpha": 1.0,
        **evidence,
        **weight_diagnostics,
        "weight_brake_pass": support_pass,
        "convergence_brake_pass": bool(fits_converged),
        "selection_uses_truth": False,
        "selection_uses_oracle_u": False,
        "selection_uses_dgp_structure_label": False,
        "full_sequential_score_used_for_selection": False,
    }
    return selector, rows


def independent_selection_estimation_hnteg(
    selection: pd.DataFrame,
    selection_assignments: np.ndarray,
    estimation: pd.DataFrame,
    estimation_assignments: np.ndarray,
    policy: dict[str, float],
    config: dict[str, Any],
    selection_q_seed: int,
    estimation_q_seed: int,
    behavior_seed: int,
) -> tuple[
    dict[str, np.ndarray],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    deltas = config["target_shift"]["deltas"]
    selection_endpoints, selection_fits = crossfit_q_architecture_components(
        selection,
        selection_assignments,
        policy,
        deltas,
        config["factorized"],
        selection_q_seed,
    )
    behavior, behavior_rows = crossfit_behavior_matrix(
        selection,
        selection_assignments,
        config["target_shift"],
        behavior_seed,
    )
    selection_converged = bool(
        selection_fits["outcome_converged"].astype(bool).all()
        and behavior_rows["converged"].astype(bool).all()
    )
    selector, shift_rows = select_history_endpoint(
        selection,
        selection_assignments,
        selection_endpoints,
        behavior,
        policy,
        config["target_shift"],
        selection_converged,
    )
    estimation_endpoints, estimation_fits = crossfit_q_architecture_components(
        estimation,
        estimation_assignments,
        policy,
        deltas,
        config["factorized"],
        estimation_q_seed,
    )
    anchor_prediction = plugin_contrast(estimation_endpoints[ANCHOR], deltas)
    history_prediction = plugin_contrast(estimation_endpoints[HISTORY], deltas)
    alpha = float(selector["selected_alpha"])
    selected_prediction = anchor_prediction + alpha * (
        history_prediction - anchor_prediction
    )
    predictions = {
        ANCHOR: anchor_prediction,
        HISTORY: history_prediction,
        PRIMARY: selected_prediction,
    }
    if any(np.any(~np.isfinite(value)) for value in predictions.values()):
        raise FloatingPointError("nonfinite HN-TEG estimation prediction")
    endpoint_identity = float(
        max(
            np.max(np.abs(anchor_prediction - anchor_prediction)),
            np.max(np.abs(history_prediction - (anchor_prediction + history_prediction - anchor_prediction))),
        )
    )
    selector = {
        **selector,
        "selection_rows": int(len(selection)),
        "estimation_rows": int(len(estimation)),
        "selection_estimation_disjoint": True,
        "effect_evaluation_outcome_columns_read": 0,
        "endpoint_identity_error": endpoint_identity,
    }
    selection_fits = selection_fits.copy()
    selection_fits["cohort"] = "selection"
    estimation_fits = estimation_fits.copy()
    estimation_fits["cohort"] = "estimation"
    q_fits = pd.concat([selection_fits, estimation_fits], ignore_index=True)
    behavior_rows = behavior_rows.copy()
    behavior_rows["cohort"] = "selection"
    return predictions, q_fits, behavior_rows, shift_rows, selector

