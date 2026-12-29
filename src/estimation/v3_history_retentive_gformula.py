"""History-retentive terminal-Q diagnostic for V3 Stage 5C.1.

The transition remains first-order Markov, while the terminal outcome surface
may retain the complete observed state history.  ``oracle_u_shared`` is a
simulation-only ceiling and is deliberately separated from deployable modes.
No source qualification, role selection, or Monte Carlo truth is read here.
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


VALID_MODES = {
    "history_additive_shared",
    "history_flexible_action",
    "oracle_u_shared",
}
OBSERVED_TERMINAL_HISTORY = ("C", "S", "L0", "L1", "L2")


@dataclass(frozen=True)
class HistoryRetentiveGFormulaModel:
    transition: LinearRegression
    transition_sd: float
    outcome_basis: NonlinearBasis
    outcome: LogisticRegression
    mode: str


def _transition_frame(data: pd.DataFrame, stage: int) -> np.ndarray:
    if stage not in (0, 1):
        raise ValueError("history-retentive transition stage must be zero or one")
    return np.column_stack(
        [
            data["C"].to_numpy(dtype=float),
            data[f"L{stage}"].to_numpy(dtype=float),
            data[f"A{stage}"].to_numpy(dtype=float),
            np.full(len(data), float(stage)),
        ]
    )


def _outcome_spec(
    data: pd.DataFrame, mode: str
) -> tuple[np.ndarray, list[str], set[str]]:
    if mode not in VALID_MODES:
        raise ValueError(f"unknown history-retentive mode: {mode}")
    cumulative = data[["A0", "A1", "A2"]].sum(axis=1).to_numpy(dtype=float)
    if mode == "oracle_u_shared":
        if "U_hidden" not in data:
            raise ValueError("oracle_u_shared requires simulation-only U_hidden")
        names = ["C", "S", "L2", "U_hidden", "A_cumulative"]
        raw = np.column_stack(
            [
                data["C"].to_numpy(dtype=float),
                data["S"].to_numpy(dtype=float),
                data["L2"].to_numpy(dtype=float),
                data["U_hidden"].to_numpy(dtype=float),
                cumulative,
            ]
        )
        return raw, names, {"A_cumulative"}

    names = [*OBSERVED_TERMINAL_HISTORY, "A_cumulative"]
    raw = np.column_stack(
        [data[name].to_numpy(dtype=float) for name in OBSERVED_TERMINAL_HISTORY]
        + [cumulative]
    )
    passthrough = (
        {"A_cumulative"} if mode == "history_additive_shared" else set()
    )
    return raw, names, passthrough


def fit_history_retentive_gformula(
    data: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
    seed: int,
) -> tuple[HistoryRetentiveGFormulaModel, dict[str, Any]]:
    """Fit the frozen transition and one predeclared terminal outcome surface."""
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"missing history-retentive columns: {sorted(missing)}")
    if mode not in VALID_MODES:
        raise ValueError(f"unknown history-retentive mode: {mode}")

    transition_x = np.vstack([_transition_frame(data, stage) for stage in (0, 1)])
    transition_y = np.concatenate(
        [data["L1"].to_numpy(dtype=float), data["L2"].to_numpy(dtype=float)]
    )
    transition = LinearRegression()
    transition.fit(transition_x, transition_y)
    residual = transition_y - transition.predict(transition_x)
    transition_sd = float(np.sqrt(np.mean(np.square(residual))))
    if not np.isfinite(transition_sd) or transition_sd <= 0.0:
        raise FloatingPointError("invalid transition residual scale")

    raw, names, passthrough = _outcome_spec(data, mode)
    basis = fit_nonlinear_basis(raw, names, passthrough=passthrough)
    design = basis.transform(raw)
    outcome = LogisticRegression(
        penalty="l2",
        C=float(config["outcome_logistic_c"]),
        solver="lbfgs",
        max_iter=int(config["outcome_max_iter"]),
        tol=float(config["outcome_tolerance"]),
        random_state=int(seed) % (2**32),
    )
    outcome.fit(design, data["Y"].to_numpy(dtype=int))
    probability = outcome.predict_proba(design)[:, 1]
    diagnostics = {
        "mode": mode,
        "diagnostic_only": mode == "oracle_u_shared",
        "observed_history_retained": mode != "oracle_u_shared",
        "oracle_u_used": mode == "oracle_u_shared",
        "transition_rows": int(len(transition_y)),
        "transition_feature_count": int(transition_x.shape[1]),
        "transition_residual_mean": float(np.mean(residual)),
        "transition_residual_sd": transition_sd,
        "outcome_feature_count": int(design.shape[1]),
        "outcome_brier": float(
            brier_score_loss(data["Y"].to_numpy(dtype=int), probability)
        ),
        "outcome_log_loss": float(
            log_loss(
                data["Y"].to_numpy(dtype=int),
                np.clip(probability, 1e-12, 1.0 - 1e-12),
                labels=[0, 1],
            )
        ),
        "outcome_converged": bool(outcome.n_iter_[0] < outcome.max_iter),
    }
    return (
        HistoryRetentiveGFormulaModel(
            transition=transition,
            transition_sd=transition_sd,
            outcome_basis=basis,
            outcome=outcome,
            mode=mode,
        ),
        diagnostics,
    )


def _transition_mean(
    model: HistoryRetentiveGFormulaModel,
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
    model: HistoryRetentiveGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    a2: np.ndarray | float,
    hidden_u: np.ndarray,
) -> np.ndarray:
    c, s, l0, l1, l2, a0, a1, a2, hidden_u = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(l2, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
        np.asarray(a2, dtype=float),
        np.asarray(hidden_u, dtype=float),
    )
    shape = c.shape
    cumulative = a0 + a1 + a2
    if model.mode == "oracle_u_shared":
        raw = np.column_stack(
            [
                c.reshape(-1),
                s.reshape(-1),
                l2.reshape(-1),
                hidden_u.reshape(-1),
                cumulative.reshape(-1),
            ]
        )
    else:
        raw = np.column_stack(
            [
                c.reshape(-1),
                s.reshape(-1),
                l0.reshape(-1),
                l1.reshape(-1),
                l2.reshape(-1),
                cumulative.reshape(-1),
            ]
        )
    design = model.outcome_basis.transform(raw)
    return model.outcome.predict_proba(design)[:, 1].reshape(shape)


def _stage1_value(
    model: HistoryRetentiveGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    l1: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    hidden_u: np.ndarray,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    c, s, l0, l1, a0, a1, hidden_u = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
        np.asarray(hidden_u, dtype=float),
    )
    mean_l2 = _transition_mean(model, c, l1, a1, stage=1)
    l2 = mean_l2[..., None] + model.transition_sd * nodes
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
        expand(hidden_u),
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
        expand(hidden_u),
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def _stage0_value(
    model: HistoryRetentiveGFormulaModel,
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    a0: np.ndarray | float,
    hidden_u: np.ndarray,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    c, s, l0, a0, hidden_u = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(hidden_u, dtype=float),
    )
    mean_l1 = _transition_mean(model, c, l0, a0, stage=0)
    l1 = mean_l1[..., None] + model.transition_sd * nodes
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
        expand(hidden_u),
        policy,
        delta,
        nodes,
        weights,
    )
    value_one = _stage1_value(
        model,
        expand(c),
        expand(s),
        expand(l0),
        l1,
        expand(a0),
        1.0,
        expand(hidden_u),
        policy,
        delta,
        nodes,
        weights,
    )
    return np.sum(
        weights * ((1.0 - probability) * value_zero + probability * value_one),
        axis=-1,
    )


def history_retentive_policy_contrast(
    model: HistoryRetentiveGFormulaModel,
    baseline: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    quadrature_order: int,
    batch_size: int,
) -> np.ndarray:
    """Evaluate a two-delta policy contrast without reading observed outcomes."""
    required = {"C", "S", "L0"}
    if model.mode == "oracle_u_shared":
        required.add("U_hidden")
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"baseline missing history-retentive columns: {sorted(missing)}")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0:
        raise ValueError("history-retentive contrast requires two positive deltas")
    nodes, weights = standard_normal_quadrature(int(quadrature_order))
    levels = {delta: np.full(len(baseline), np.nan) for delta in delta_values}
    for start in range(0, len(baseline), int(batch_size)):
        stop = min(start + int(batch_size), len(baseline))
        block = baseline.iloc[start:stop]
        c = block["C"].to_numpy(dtype=float)
        s = block["S"].to_numpy(dtype=float)
        l0 = block["L0"].to_numpy(dtype=float)
        hidden_u = (
            block["U_hidden"].to_numpy(dtype=float)
            if model.mode == "oracle_u_shared"
            else np.zeros(len(block), dtype=float)
        )
        for delta in delta_values:
            q0 = _stage0_value(
                model, c, s, l0, 0.0, hidden_u, policy, delta, nodes, weights
            )
            q1 = _stage0_value(
                model, c, s, l0, 1.0, hidden_u, policy, delta, nodes, weights
            )
            probability = fixed_policy_probability(c, l0, 0.0, policy, delta)
            levels[delta][start:stop] = (1.0 - probability) * q0 + probability * q1
    if any(np.any(~np.isfinite(value)) for value in levels.values()):
        raise FloatingPointError("nonfinite history-retentive policy contrast")
    return levels[delta_values[1]] - levels[delta_values[0]]


def crossfit_history_retentive_contrast(
    data: pd.DataFrame,
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    config: dict[str, Any],
    mode: str,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cross-fit one fixed diagnostic mode on target-local trajectories."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid history-retentive fold assignments")
    output = np.full(len(data), np.nan)
    rows: list[dict[str, Any]] = []
    baseline_names = ["C", "S", "L0"] + (
        ["U_hidden"] if mode == "oracle_u_shared" else []
    )
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        model, diagnostics = fit_history_retentive_gformula(
            data.iloc[train], config, mode, int(seed) + 1000 * fold
        )
        output[valid] = history_retentive_policy_contrast(
            model,
            data.iloc[valid][baseline_names],
            policy,
            deltas,
            int(config["quadrature_order"]),
            int(config["batch_size"]),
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
    if np.any(~np.isfinite(output)):
        raise FloatingPointError("missing cross-fit history-retentive predictions")
    return output, pd.DataFrame(rows)

