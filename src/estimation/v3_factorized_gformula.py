"""Role-safe factorized longitudinal g-formula for the Stage-2j pilot.

This module is deliberately finite-horizon and simulation-facing.  It learns a
pooled Markov transition for the current confounder and a terminal outcome
surface, then evaluates a fixed stochastic policy by backward quadrature.  It
does not optimize a policy or use Monte Carlo truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.estimation.v3_oracle_nested_q import (
    fixed_policy_probability,
    standard_normal_quadrature,
)
from src.estimation.v3_targeted_nuisance import NonlinearBasis, fit_nonlinear_basis


OUTCOME_FEATURES = ("C", "S", "L2", "A0", "A1", "A2")
ACTION_FEATURES = {"A0", "A1", "A2"}
SHARED_OUTCOME_FEATURES = ("C", "S", "L2", "A_cumulative")


@dataclass(frozen=True)
class FactorizedGFormulaModel:
    transition: LinearRegression
    transition_sd: float
    outcome_basis: NonlinearBasis
    outcome: LogisticRegression
    shared_action_effect: bool


def _transition_frame(data: pd.DataFrame, stage: int) -> np.ndarray:
    if stage not in (0, 1):
        raise ValueError("factorized transition stage must be zero or one")
    return np.column_stack(
        [
            data["C"].to_numpy(dtype=float),
            data[f"L{stage}"].to_numpy(dtype=float),
            data[f"A{stage}"].to_numpy(dtype=float),
            np.full(len(data), float(stage)),
        ]
    )


def fit_factorized_gformula(
    data: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
) -> tuple[FactorizedGFormulaModel, dict[str, Any]]:
    """Fit pooled state transition and terminal outcome models."""
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"missing factorized-gformula columns: {sorted(missing)}")

    transition_x = np.vstack(
        [_transition_frame(data, stage) for stage in (0, 1)]
    )
    transition_y = np.concatenate(
        [data["L1"].to_numpy(dtype=float), data["L2"].to_numpy(dtype=float)]
    )
    transition = LinearRegression()
    transition.fit(transition_x, transition_y)
    transition_residual = transition_y - transition.predict(transition_x)
    transition_sd = float(np.sqrt(np.mean(np.square(transition_residual))))
    if not np.isfinite(transition_sd) or transition_sd <= 0.0:
        raise FloatingPointError("invalid transition residual scale")

    shared_action_effect = bool(config.get("shared_action_effect", False))
    if shared_action_effect:
        outcome_names = list(SHARED_OUTCOME_FEATURES)
        raw = np.column_stack(
            [
                data["C"].to_numpy(dtype=float),
                data["S"].to_numpy(dtype=float),
                data["L2"].to_numpy(dtype=float),
                data[["A0", "A1", "A2"]].sum(axis=1).to_numpy(dtype=float),
            ]
        )
        passthrough = {"A_cumulative"}
    else:
        outcome_names = list(OUTCOME_FEATURES)
        raw = data[outcome_names].to_numpy(dtype=float)
        passthrough = set(ACTION_FEATURES)
    outcome_basis = fit_nonlinear_basis(
        raw,
        outcome_names,
        passthrough=passthrough,
    )
    outcome_x = outcome_basis.transform(raw)
    outcome = LogisticRegression(
        penalty="l2",
        C=float(config["outcome_logistic_c"]),
        solver="lbfgs",
        max_iter=int(config["outcome_max_iter"]),
        tol=float(config["outcome_tolerance"]),
        random_state=int(seed) % (2**32),
    )
    outcome.fit(outcome_x, data["Y"].to_numpy(dtype=int))
    outcome_probability = outcome.predict_proba(outcome_x)[:, 1]
    diagnostics = {
        "shared_action_effect": shared_action_effect,
        "transition_rows": int(len(transition_y)),
        "transition_feature_count": int(transition_x.shape[1]),
        "transition_residual_mean": float(np.mean(transition_residual)),
        "transition_residual_sd": transition_sd,
        "transition_rmse": float(np.sqrt(np.mean(np.square(transition_residual)))),
        "outcome_feature_count": int(outcome_x.shape[1]),
        "outcome_brier": float(
            brier_score_loss(data["Y"].to_numpy(dtype=int), outcome_probability)
        ),
        "outcome_log_loss": float(
            log_loss(
                data["Y"].to_numpy(dtype=int),
                np.clip(outcome_probability, 1e-12, 1.0 - 1e-12),
                labels=[0, 1],
            )
        ),
        "outcome_converged": bool(outcome.n_iter_[0] < outcome.max_iter),
    }
    return (
        FactorizedGFormulaModel(
            transition=transition,
            transition_sd=transition_sd,
            outcome_basis=outcome_basis,
            outcome=outcome,
            shared_action_effect=shared_action_effect,
        ),
        diagnostics,
    )


def _transition_mean(
    model: FactorizedGFormulaModel,
    c: np.ndarray,
    current_l: np.ndarray,
    action: np.ndarray | float,
    stage: int,
) -> np.ndarray:
    c, current_l, action = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(current_l, dtype=float),
        np.asarray(action, dtype=float),
    )
    shape = c.shape
    design = np.column_stack(
        [
            c.reshape(-1),
            current_l.reshape(-1),
            action.reshape(-1),
            np.full(c.size, float(stage)),
        ]
    )
    return model.transition.predict(design).reshape(shape)


def _terminal_value(
    model: FactorizedGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    a2: np.ndarray | float,
) -> np.ndarray:
    c, s, l2, a0, a1, a2 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l2, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
        np.asarray(a2, dtype=float),
    )
    shape = c.shape
    if model.shared_action_effect:
        raw = np.column_stack(
            [
                c.reshape(-1),
                s.reshape(-1),
                l2.reshape(-1),
                (a0 + a1 + a2).reshape(-1),
            ]
        )
    else:
        raw = np.column_stack(
            [
                c.reshape(-1),
                s.reshape(-1),
                l2.reshape(-1),
                a0.reshape(-1),
                a1.reshape(-1),
                a2.reshape(-1),
            ]
        )
    design = model.outcome_basis.transform(raw)
    return model.outcome.predict_proba(design)[:, 1].reshape(shape)


def _stage1_value(
    model: FactorizedGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l1: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    c, s, l1, a0, a1 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
    )
    mean_l2 = _transition_mean(model, c, l1, a1, stage=1)
    l2 = mean_l2[..., None] + model.transition_sd * nodes
    expand = lambda value: value[..., None]
    probability = fixed_policy_probability(
        expand(c), l2, expand(a1), policy, delta
    )
    value_zero = _terminal_value(
        model, expand(c), expand(s), l2, expand(a0), expand(a1), 0.0
    )
    value_one = _terminal_value(
        model, expand(c), expand(s), l2, expand(a0), expand(a1), 1.0
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def _stage0_value(
    model: FactorizedGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    a0: np.ndarray | float,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    c, s, l0, a0 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(a0, dtype=float),
    )
    mean_l1 = _transition_mean(model, c, l0, a0, stage=0)
    l1 = mean_l1[..., None] + model.transition_sd * nodes
    expand = lambda value: value[..., None]
    probability = fixed_policy_probability(
        expand(c), l1, expand(a0), policy, delta
    )
    value_zero = _stage1_value(
        model,
        expand(c),
        expand(s),
        l1,
        expand(a0),
        0.0,
        policy,
        delta,
        nodes,
        weights,
    )
    value_one = _stage1_value(
        model,
        expand(c),
        expand(s),
        l1,
        expand(a0),
        1.0,
        policy,
        delta,
        nodes,
        weights,
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def factorized_q_components(
    model: FactorizedGFormulaModel,
    data: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float],
    quadrature_order: int,
    batch_size: int = 256,
) -> dict[float, dict[str, np.ndarray]]:
    """Evaluate Q0/Q1/observed/policy-integrated components."""
    nodes, weights = standard_normal_quadrature(quadrature_order)
    n = len(data)
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    output = {
        float(delta): {
            name: np.full((n, 3), np.nan, dtype=float)
            for name in ("integrated", "qobs", "q0", "q1", "q_squared_error")
        }
        for delta in deltas
    }
    for start in range(0, n, int(batch_size)):
        stop = min(start + int(batch_size), n)
        block = data.iloc[start:stop]
        c = block["C"].to_numpy(dtype=float)
        s = block["S"].to_numpy(dtype=float)
        l0 = block["L0"].to_numpy(dtype=float)
        a0 = block["A0"].to_numpy(dtype=float)
        l1 = block["L1"].to_numpy(dtype=float)
        a1 = block["A1"].to_numpy(dtype=float)
        l2 = block["L2"].to_numpy(dtype=float)
        for delta_value in deltas:
            delta = float(delta_value)
            q0 = np.column_stack(
                [
                    _stage0_value(model, c, s, l0, 0.0, policy, delta, nodes, weights),
                    _stage1_value(
                        model, c, s, l1, a0, 0.0, policy, delta, nodes, weights
                    ),
                    _terminal_value(model, c, s, l2, a0, a1, 0.0),
                ]
            )
            q1 = np.column_stack(
                [
                    _stage0_value(model, c, s, l0, 1.0, policy, delta, nodes, weights),
                    _stage1_value(
                        model, c, s, l1, a0, 1.0, policy, delta, nodes, weights
                    ),
                    _terminal_value(model, c, s, l2, a0, a1, 1.0),
                ]
            )
            intervention = np.column_stack(
                [
                    fixed_policy_probability(c, l0, 0.0, policy, delta),
                    fixed_policy_probability(c, l1, a0, policy, delta),
                    fixed_policy_probability(c, l2, a1, policy, delta),
                ]
            )
            integrated = (1.0 - intervention) * q0 + intervention * q1
            qobs = np.where(actions[start:stop] == 1, q1, q0)
            values = output[delta]
            values["q0"][start:stop] = q0
            values["q1"][start:stop] = q1
            values["integrated"][start:stop] = integrated
            values["qobs"][start:stop] = qobs

    y = data["Y"].to_numpy(dtype=float)
    for delta, values in output.items():
        pseudo = y.copy()
        for stage in reversed(range(3)):
            values["q_squared_error"][:, stage] = np.square(
                pseudo - values["qobs"][:, stage]
            )
            pseudo = values["integrated"][:, stage]
        for name, matrix in values.items():
            if not np.isfinite(matrix).all():
                raise FloatingPointError(f"nonfinite factorized Q: {delta}/{name}")
            if name != "q_squared_error" and (
                float(matrix.min()) < 0.0 or float(matrix.max()) > 1.0
            ):
                raise FloatingPointError(f"factorized Q outside [0,1]: {delta}/{name}")
    return output


def crossfit_factorized_q_components(
    data: pd.DataFrame,
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float],
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[float, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Outer-cross-fit the factorized g-formula."""
    assignments = np.asarray(assignments)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid outer assignments")
    output = {
        float(delta): {
            name: np.full((len(data), 3), np.nan, dtype=float)
            for name in ("integrated", "qobs", "q0", "q1", "q_squared_error")
        }
        for delta in deltas
    }
    diagnostics: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        model, fit_diagnostic = fit_factorized_gformula(
            data.iloc[train], config, seed + 1000 * fold
        )
        fold_components = factorized_q_components(
            model,
            data.iloc[valid],
            policy,
            deltas,
            int(config["quadrature_order"]),
            int(config["batch_size"]),
        )
        for delta in map(float, deltas):
            for name, values in fold_components[delta].items():
                output[delta][name][valid] = values
        diagnostics.append({"fold": fold, **fit_diagnostic})
    for delta, values in output.items():
        for name, matrix in values.items():
            if not np.isfinite(matrix).all():
                raise AssertionError(f"missing cross-fit factorized Q {delta}/{name}")
    return output, diagnostics
