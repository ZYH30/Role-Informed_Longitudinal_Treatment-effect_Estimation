"""Strictly nested residual-history augmentation for longitudinal terminal Q.

The frozen current-state shared-action g-formula is retained as an offset.  A
two-dimensional, strongly regularized correction uses only the part of L0/L1
not linearly projected on the terminal current state (C, S, L2).  Setting the
correction coefficient to zero recovers the anchor pointwise.

This module is a Stage-5D.1 component prototype.  It does not select an
architecture, read Monte Carlo truth, qualify sources, or optimize a policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.estimation.v3_factorized_gformula import (
    FactorizedGFormulaModel,
    _transition_mean as anchor_transition_mean,
    fit_factorized_gformula,
)
from src.estimation.v3_oracle_nested_q import (
    fixed_policy_probability,
    standard_normal_quadrature,
)
from src.estimation.v3_targeted_nuisance import expit_stable


PROJECTION_STATE = ("C", "S", "L2")
RESIDUAL_HISTORY = ("L0", "L1")
EPSILON = 1e-10


@dataclass(frozen=True)
class StateSufficiencyResidualHistoryModel:
    """Frozen anchor plus an offset-logistic residual-history correction."""

    anchor: FactorizedGFormulaModel
    history_projection: LinearRegression
    residual_mean: np.ndarray
    residual_scale: np.ndarray
    correction_coefficient: np.ndarray
    correction_penalty: float


def correction_penalty(n: int, p: int, multiplier: float = 1.0) -> float:
    """Predeclared dimension/sample-size penalty; no data-driven tuning."""
    if int(n) <= 0 or int(p) <= 0 or float(multiplier) <= 0.0:
        raise ValueError("n, p, and multiplier must be positive")
    return float(multiplier) * float(np.sqrt(np.log(float(p) + 1.0) / float(n)))


def _anchor_raw(
    c: np.ndarray,
    s: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
) -> np.ndarray:
    return np.column_stack([c, s, l2, a0 + a1 + a2])


def _anchor_linear_predictor_from_arrays(
    anchor: FactorizedGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
) -> np.ndarray:
    if not anchor.shared_action_effect:
        raise ValueError("SSR-HQ requires the shared-action factorized anchor")
    design = anchor.outcome_basis.transform(_anchor_raw(c, s, l2, a0, a1, a2))
    return np.asarray(anchor.outcome.decision_function(design), dtype=float)


def _projection_frame(c: np.ndarray, s: np.ndarray, l2: np.ndarray) -> np.ndarray:
    return np.column_stack([c, s, l2])


def _standardized_residual_history(
    model: StateSufficiencyResidualHistoryModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
) -> np.ndarray:
    history = np.column_stack([l0, l1])
    projection = model.history_projection.predict(_projection_frame(c, s, l2))
    return (history - projection - model.residual_mean) / model.residual_scale


def _offset_logistic_objective(
    coefficient: np.ndarray,
    offset: np.ndarray,
    correction: np.ndarray,
    outcome: np.ndarray,
    penalty: float,
) -> tuple[float, np.ndarray]:
    linear = offset + correction @ coefficient
    probability = expit_stable(linear)
    loss = float(
        np.mean(np.logaddexp(0.0, linear) - outcome * linear)
        + 0.5 * penalty * np.dot(coefficient, coefficient)
    )
    gradient = correction.T @ (probability - outcome) / len(outcome)
    gradient = np.asarray(gradient + penalty * coefficient, dtype=float)
    return loss, gradient


def fit_state_sufficiency_residual_history(
    data: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
) -> tuple[StateSufficiencyResidualHistoryModel, dict[str, Any]]:
    """Fit one SSR-HQ model using only the supplied training trajectories."""
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"missing SSR-HQ columns: {sorted(missing)}")
    if tuple(config["projection_state"]) != PROJECTION_STATE:
        raise ValueError("SSR-HQ projection state differs from frozen contract")
    if tuple(config["residual_history"]) != RESIDUAL_HISTORY:
        raise ValueError("SSR-HQ residual history differs from frozen contract")
    if bool(config["correction_intercept"]):
        raise ValueError("SSR-HQ correction intercept must remain disabled")
    if config["correction_features"] != "standardized_raw_residuals_only":
        raise ValueError("SSR-HQ correction feature family differs from contract")
    if config["correction_penalty_rule"] != "sqrt_log_p_plus_1_over_n_train":
        raise ValueError("SSR-HQ correction penalty rule differs from contract")

    anchor_config = dict(config["factorized"])
    anchor_config["shared_action_effect"] = True
    anchor, anchor_diagnostic = fit_factorized_gformula(data, anchor_config, int(seed))

    projection_x = data[list(PROJECTION_STATE)].to_numpy(dtype=float)
    history = data[list(RESIDUAL_HISTORY)].to_numpy(dtype=float)
    history_projection = LinearRegression()
    history_projection.fit(projection_x, history)
    residual = history - history_projection.predict(projection_x)
    residual_mean = residual.mean(axis=0)
    residual_scale_raw = residual.std(axis=0)
    if np.any(~np.isfinite(residual_scale_raw)) or np.any(residual_scale_raw <= EPSILON):
        raise FloatingPointError("invalid residual-history scale")
    residual_scale = np.asarray(residual_scale_raw, dtype=float)
    correction = (residual - residual_mean) / residual_scale

    c = data["C"].to_numpy(dtype=float)
    s = data["S"].to_numpy(dtype=float)
    l2 = data["L2"].to_numpy(dtype=float)
    a0 = data["A0"].to_numpy(dtype=float)
    a1 = data["A1"].to_numpy(dtype=float)
    a2 = data["A2"].to_numpy(dtype=float)
    offset = _anchor_linear_predictor_from_arrays(anchor, c, s, l2, a0, a1, a2)
    outcome = data["Y"].to_numpy(dtype=float)
    penalty = correction_penalty(
        len(data),
        correction.shape[1],
        float(config["correction_penalty_multiplier"]),
    )
    result = minimize(
        _offset_logistic_objective,
        np.zeros(correction.shape[1], dtype=float),
        args=(offset, correction, outcome, penalty),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": int(config["correction_max_iter"]),
            "ftol": float(config["correction_tolerance"]),
            "gtol": float(config["correction_tolerance"]),
        },
    )
    coefficient = np.asarray(result.x, dtype=float)
    if np.any(~np.isfinite(coefficient)):
        raise FloatingPointError("nonfinite SSR-HQ correction coefficient")

    model = StateSufficiencyResidualHistoryModel(
        anchor=anchor,
        history_projection=history_projection,
        residual_mean=np.asarray(residual_mean, dtype=float),
        residual_scale=residual_scale,
        correction_coefficient=coefficient,
        correction_penalty=penalty,
    )
    anchor_probability = expit_stable(offset)
    corrected_probability = expit_stable(offset + correction @ coefficient)
    reconstructed = (
        history_projection.predict(projection_x)
        + correction * residual_scale
        + residual_mean
    )
    diagnostics = {
        "mode": "state_sufficiency_residual_history",
        "observed_history_retained": True,
        "strictly_nested_anchor": True,
        "oracle_u_used": False,
        "projection_state": "|".join(PROJECTION_STATE),
        "residual_history": "|".join(RESIDUAL_HISTORY),
        "correction_feature_count": int(correction.shape[1]),
        "correction_penalty": penalty,
        "correction_coefficient_norm": float(np.linalg.norm(coefficient)),
        "correction_coefficient_max_abs": float(np.max(np.abs(coefficient))),
        "correction_iterations": int(result.nit),
        "correction_converged": bool(result.success),
        "correction_status": int(result.status),
        "history_reconstruction_error": float(
            np.max(np.abs(reconstructed - history))
        ),
        "zero_correction_anchor_identity_error": float(
            np.max(
                np.abs(
                    anchor_probability
                    - anchor.outcome.predict_proba(
                        anchor.outcome_basis.transform(
                            _anchor_raw(c, s, l2, a0, a1, a2)
                        )
                    )[:, 1]
                )
            )
        ),
        "anchor_outcome_feature_count": int(
            len(anchor.outcome_basis.feature_names)
        ),
        "anchor_outcome_converged": bool(anchor_diagnostic["outcome_converged"]),
        "outcome_converged": bool(
            result.success and anchor_diagnostic["outcome_converged"]
        ),
        "anchor_outcome_brier": float(
            brier_score_loss(outcome.astype(int), anchor_probability)
        ),
        "corrected_outcome_brier": float(
            brier_score_loss(outcome.astype(int), corrected_probability)
        ),
        "anchor_outcome_log_loss": float(
            log_loss(outcome.astype(int), anchor_probability, labels=[0, 1])
        ),
        "corrected_outcome_log_loss": float(
            log_loss(outcome.astype(int), corrected_probability, labels=[0, 1])
        ),
        "transition_rows": int(anchor_diagnostic["transition_rows"]),
        "transition_feature_count": int(
            anchor_diagnostic["transition_feature_count"]
        ),
        "transition_residual_sd": float(
            anchor_diagnostic["transition_residual_sd"]
        ),
    }
    return model, diagnostics


def _terminal_value(
    model: StateSufficiencyResidualHistoryModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    a2: np.ndarray | float,
    apply_correction: bool,
) -> np.ndarray:
    c, s, l0, l1, l2, a0, a1, a2 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(l2, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
        np.asarray(a2, dtype=float),
    )
    shape = c.shape
    flat = [value.reshape(-1) for value in (c, s, l0, l1, l2, a0, a1, a2)]
    offset = _anchor_linear_predictor_from_arrays(
        model.anchor, flat[0], flat[1], flat[4], flat[5], flat[6], flat[7]
    )
    if apply_correction:
        residual = _standardized_residual_history(
            model, flat[0], flat[1], flat[2], flat[3], flat[4]
        )
        offset = offset + residual @ model.correction_coefficient
    return expit_stable(offset).reshape(shape)


def _stage1_value(
    model: StateSufficiencyResidualHistoryModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    apply_correction: bool,
) -> np.ndarray:
    c, s, l0, l1, a0, a1 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
    )
    mean_l2 = anchor_transition_mean(model.anchor, c, l1, a1, stage=1)
    l2 = mean_l2[..., None] + model.anchor.transition_sd * nodes
    expand = lambda value: value[..., None]
    probability = fixed_policy_probability(expand(c), l2, expand(a1), policy, delta)
    value_zero = _terminal_value(
        model,
        expand(c),
        expand(s),
        expand(l0),
        expand(l1),
        l2,
        expand(a0),
        expand(a1),
        0.0,
        apply_correction,
    )
    value_one = _terminal_value(
        model,
        expand(c),
        expand(s),
        expand(l0),
        expand(l1),
        l2,
        expand(a0),
        expand(a1),
        1.0,
        apply_correction,
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def _stage0_value(
    model: StateSufficiencyResidualHistoryModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    a0: np.ndarray | float,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    apply_correction: bool,
) -> np.ndarray:
    c, s, l0, a0 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(a0, dtype=float),
    )
    mean_l1 = anchor_transition_mean(model.anchor, c, l0, a0, stage=0)
    l1 = mean_l1[..., None] + model.anchor.transition_sd * nodes
    expand = lambda value: value[..., None]
    probability = fixed_policy_probability(expand(c), l1, expand(a0), policy, delta)
    value_zero = _stage1_value(
        model,
        expand(c),
        expand(s),
        expand(l0),
        l1,
        expand(a0),
        0.0,
        policy,
        delta,
        nodes,
        weights,
        apply_correction,
    )
    value_one = _stage1_value(
        model,
        expand(c),
        expand(s),
        expand(l0),
        l1,
        expand(a0),
        1.0,
        policy,
        delta,
        nodes,
        weights,
        apply_correction,
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def residual_history_policy_contrast(
    model: StateSufficiencyResidualHistoryModel,
    baseline: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    quadrature_order: int,
    batch_size: int,
    apply_correction: bool = True,
) -> np.ndarray:
    """Evaluate a two-delta contrast without reading observed outcomes."""
    required = {"C", "S", "L0"}
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"baseline missing SSR-HQ columns: {sorted(missing)}")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0.0:
        raise ValueError("SSR-HQ contrast requires two positive deltas")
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
                model, c, s, l0, 0.0, policy, delta, nodes, weights,
                apply_correction,
            )
            q1 = _stage0_value(
                model, c, s, l0, 1.0, policy, delta, nodes, weights,
                apply_correction,
            )
            probability = fixed_policy_probability(c, l0, 0.0, policy, delta)
            levels[delta][start:stop] = (1.0 - probability) * q0 + probability * q1
    if any(np.any(~np.isfinite(value)) for value in levels.values()):
        raise FloatingPointError("nonfinite SSR-HQ policy contrast")
    return levels[delta_values[1]] - levels[delta_values[0]]


def crossfit_state_sufficiency_residual_history_contrast(
    data: pd.DataFrame,
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Outer-cross-fit SSR-HQ and its exact zero-correction anchor."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid SSR-HQ fold assignments")
    candidate = np.full(len(data), np.nan)
    anchor = np.full(len(data), np.nan)
    rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        model, diagnostics = fit_state_sufficiency_residual_history(
            data.iloc[train], config, int(seed) + 1000 * fold
        )
        baseline = data.iloc[valid][["C", "S", "L0"]]
        candidate[valid] = residual_history_policy_contrast(
            model,
            baseline,
            policy,
            deltas,
            int(config["factorized"]["quadrature_order"]),
            int(config["factorized"]["batch_size"]),
            apply_correction=True,
        )
        anchor[valid] = residual_history_policy_contrast(
            model,
            baseline,
            policy,
            deltas,
            int(config["factorized"]["quadrature_order"]),
            int(config["factorized"]["batch_size"]),
            apply_correction=False,
        )
        rows.append(
            {
                "fold": fold,
                "training_rows": int(len(train)),
                "validation_rows": int(len(valid)),
                "effect_evaluation_outcome_columns_read": 0,
                **diagnostics,
            }
        )
    if np.any(~np.isfinite(candidate)) or np.any(~np.isfinite(anchor)):
        raise FloatingPointError("missing cross-fit SSR-HQ predictions")
    return candidate, anchor, pd.DataFrame(rows)

