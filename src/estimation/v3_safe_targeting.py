"""Safe, history-valid nuisance and targeting operators for V3 Stage 2b.

The functions in this module never access Monte Carlo truth.  They operate on
cross-fitted nuisance predictions, a fixed stochastic intervention, and the
frozen history-only feature map.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import RidgeCV

from src.estimation.v3_targeted_nuisance import (
    EPSILON,
    expit_stable,
    fit_nonlinear_basis,
    logit_clipped,
    validate_feature_map,
)
from src.simulation.known_graph_dgp import expit, incremental_probability


def fixed_probability(
    data: pd.DataFrame,
    stage: int,
    policy: dict[str, float],
    delta: float,
) -> np.ndarray:
    """Evaluate the frozen stochastic intervention at one decision time."""
    previous = (
        data[f"A{stage - 1}"].to_numpy(dtype=float)
        if stage > 0
        else np.zeros(len(data), dtype=float)
    )
    linear = (
        float(policy["intercept"])
        + float(policy["c"]) * data["C"].to_numpy(dtype=float)
        + float(policy["current_l"])
        * data[f"L{stage}"].to_numpy(dtype=float)
        + float(policy["previous_a"]) * previous
    )
    reference = np.clip(
        expit(linear),
        float(policy["lower_bound"]),
        float(policy["upper_bound"]),
    )
    return incremental_probability(reference, float(delta))


def intervention_matrices(
    data: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float],
) -> dict[float, np.ndarray]:
    return {
        float(delta): np.column_stack(
            [
                fixed_probability(data, stage, policy, float(delta))
                for stage in range(3)
            ]
        )
        for delta in deltas
    }


def sample_size_truncation(n: int, constant: float = 5.0) -> float:
    if n <= 1 or constant <= 0:
        raise ValueError("n must exceed one and constant must be positive")
    return float(constant / (np.sqrt(float(n)) * np.log(float(n))))


def clip_propensity(propensity: np.ndarray, tau: float) -> np.ndarray:
    if not 0.0 < tau < 0.5:
        raise ValueError("tau must lie in (0, 0.5)")
    return np.clip(np.asarray(propensity, dtype=float), tau, 1.0 - tau)


def _fit_q_backend(
    train_x: pd.DataFrame,
    train_action: np.ndarray,
    train_target: np.ndarray,
    valid_x: pd.DataFrame,
    backend: str,
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Fit one outcome-regression backend and predict both current actions."""
    train_design = train_x.copy()
    train_design["A_current"] = np.asarray(train_action, dtype=float)

    if backend in {"shallow_lgbm", "deep_lgbm"}:
        model = lgb.LGBMRegressor(
            objective="regression_l2",
            n_estimators=int(config["n_estimators"]),
            learning_rate=float(config["learning_rate"]),
            num_leaves=int(config["num_leaves"]),
            min_child_samples=int(config["min_child_samples"]),
            max_bin=int(config["max_bin"]),
            force_col_wise=True,
            reg_lambda=float(config["reg_lambda"]),
            random_state=int(seed) % (2**32),
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(train_design, train_target)

        def predict(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            design0 = frame.copy()
            design1 = frame.copy()
            design0["A_current"] = 0.0
            design1["A_current"] = 1.0
            return (
                np.asarray(model.predict(design0), dtype=float),
                np.asarray(model.predict(design1), dtype=float),
            )

        selected_alpha: float | None = None
        expanded_features = int(train_design.shape[1])
    elif backend == "semantic_ridge":
        raw_names = [*train_x.columns.tolist(), "A_current"]
        basis = fit_nonlinear_basis(
            train_design.to_numpy(dtype=float), raw_names
        )
        model = RidgeCV(alphas=np.asarray(config["alphas"], dtype=float))
        model.fit(basis.transform(train_design.to_numpy(dtype=float)), train_target)

        def predict(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            design0 = frame.copy()
            design1 = frame.copy()
            design0["A_current"] = 0.0
            design1["A_current"] = 1.0
            return (
                np.asarray(
                    model.predict(basis.transform(design0.to_numpy(dtype=float))),
                    dtype=float,
                ),
                np.asarray(
                    model.predict(basis.transform(design1.to_numpy(dtype=float))),
                    dtype=float,
                ),
            )

        selected_alpha = float(model.alpha_)
        expanded_features = len(basis.feature_names)
    else:
        raise ValueError(f"unknown Q backend: {backend}")

    train_q0, train_q1 = predict(train_x)
    valid_q0, valid_q1 = predict(valid_x)
    if "q_bounds" in config:
        lower, upper = map(float, config["q_bounds"])
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError("Q bounds must lie in [0,1]")
        train_q0 = np.clip(train_q0, lower, upper)
        train_q1 = np.clip(train_q1, lower, upper)
        valid_q0 = np.clip(valid_q0, lower, upper)
        valid_q1 = np.clip(valid_q1, lower, upper)

    def pack(
        q0: np.ndarray, q1: np.ndarray, action: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {
            "q0": q0,
            "q1": q1,
            "qobs": np.where(np.asarray(action, dtype=int) == 1, q1, q0),
        }

    diagnostics = {
        "backend": backend,
        "selected_alpha": selected_alpha,
        "raw_feature_count": int(train_design.shape[1]),
        "expanded_feature_count": expanded_features,
    }
    return (
        pack(train_q0, train_q1, train_action),
        pack(valid_q0, valid_q1, np.zeros(len(valid_x), dtype=int)),
        diagnostics,
    )


def crossfit_q_backend(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float],
    backend: str,
    backend_config: dict[str, Any],
    seed: int,
) -> tuple[dict[float, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Cross-fit a coherent sequential Q pipeline for one backend."""
    validate_feature_map(feature_map)
    n = len(data)
    assignments = np.asarray(assignments)
    if n != len(assignments) or np.any(assignments < 0):
        raise ValueError("invalid cross-fit assignments")
    output = {
        float(delta): {
            name: np.full((n, 3), np.nan, dtype=float)
            for name in ("integrated", "qobs", "q0", "q1", "q_squared_error")
        }
        for delta in deltas
    }
    diagnostics: list[dict[str, Any]] = []
    y = data["Y"].to_numpy(dtype=float)
    q_matrices = intervention_matrices(data, policy, deltas)

    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        if len(train) == 0 or len(valid) == 0:
            raise ValueError("each fold must have training and validation rows")
        for delta in map(float, deltas):
            pseudo_train = y[train].copy()
            pseudo_valid = y[valid].copy()
            for stage in reversed(range(3)):
                features = feature_map[stage]
                action_train = data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
                action_valid = data.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
                train_prediction, valid_prediction_zero, diagnostic = _fit_q_backend(
                    data.iloc[train][features],
                    action_train,
                    pseudo_train,
                    data.iloc[valid][features],
                    backend,
                    backend_config,
                    seed + 100000 * fold + 1000 * int(round(delta * 10)) + stage,
                )
                # _fit_q_backend returns both counterfactual predictions; rebuild
                # qobs with the actual held-out action.
                q0_valid = valid_prediction_zero["q0"]
                q1_valid = valid_prediction_zero["q1"]
                qobs_valid = np.where(action_valid == 1, q1_valid, q0_valid)
                q_train = q_matrices[delta][train, stage]
                q_valid = q_matrices[delta][valid, stage]
                integrated_train = (
                    (1.0 - q_train) * train_prediction["q0"]
                    + q_train * train_prediction["q1"]
                )
                integrated_valid = (
                    (1.0 - q_valid) * q0_valid + q_valid * q1_valid
                )
                values = output[delta]
                values["q0"][valid, stage] = q0_valid
                values["q1"][valid, stage] = q1_valid
                values["qobs"][valid, stage] = qobs_valid
                values["integrated"][valid, stage] = integrated_valid
                values["q_squared_error"][valid, stage] = np.square(
                    pseudo_valid - qobs_valid
                )
                diagnostics.append(
                    {
                        "fold": fold,
                        "delta": delta,
                        "decision_time": stage,
                        **diagnostic,
                        "q0_minimum": float(np.min(q0_valid)),
                        "q0_maximum": float(np.max(q0_valid)),
                        "q1_minimum": float(np.min(q1_valid)),
                        "q1_maximum": float(np.max(q1_valid)),
                    }
                )
                pseudo_train = np.clip(integrated_train, 0.0, 1.0)
                pseudo_valid = np.clip(integrated_valid, 0.0, 1.0)

    for delta, components in output.items():
        for name, values in components.items():
            if np.isnan(values).any() or not np.isfinite(values).all():
                raise AssertionError(
                    f"missing/nonfinite cross-fit Q component {name} at {delta}"
                )
    return output, diagnostics


def equal_weight_q_ensemble(
    components: list[dict[float, dict[str, np.ndarray]]],
) -> dict[float, dict[str, np.ndarray]]:
    """Average coherent counterfactual Q predictions across fixed backends."""
    if not components:
        raise ValueError("at least one Q component is required")
    deltas = set(components[0])
    if any(set(item) != deltas for item in components[1:]):
        raise ValueError("Q component delta grids differ")
    output: dict[float, dict[str, np.ndarray]] = {}
    for delta in sorted(deltas):
        output[delta] = {}
        for name in ("integrated", "qobs", "q0", "q1"):
            output[delta][name] = np.mean(
                np.stack([item[delta][name] for item in components], axis=0), axis=0
            )
        output[delta]["q_squared_error"] = np.mean(
            np.stack(
                [item[delta]["q_squared_error"] for item in components], axis=0
            ),
            axis=0,
        )
    return output


def q_identity_error(
    data: pd.DataFrame,
    components: dict[str, np.ndarray],
    intervention: np.ndarray,
) -> float:
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    qobs = np.where(actions == 1, components["q1"], components["q0"])
    integrated = (
        (1.0 - intervention) * components["q0"]
        + intervention * components["q1"]
    )
    return float(
        max(
            np.max(np.abs(qobs - components["qobs"])),
            np.max(np.abs(integrated - components["integrated"])),
        )
    )


def _ratios(
    actions: np.ndarray, intervention: np.ndarray, propensity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ratio = np.where(
        actions == 1,
        intervention / propensity,
        (1.0 - intervention) / (1.0 - propensity),
    )
    return ratio, np.cumprod(ratio, axis=1)


def sequential_sdr_contribution(
    data: pd.DataFrame,
    components: dict[str, np.ndarray],
    intervention: np.ndarray,
    propensity: np.ndarray,
    normalized: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return standard or stage-normalized longitudinal DR contributions."""
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    y = data["Y"].to_numpy(dtype=float)
    ratio, cumulative = _ratios(actions, intervention, propensity)
    if not normalized:
        pseudo = y.copy()
        for stage in reversed(range(3)):
            pseudo = components["integrated"][:, stage] + ratio[:, stage] * (
                pseudo - components["qobs"][:, stage]
            )
        means = cumulative.mean(axis=0)
        return pseudo, {
            f"cumulative_weight_mean_t{stage}": float(means[stage])
            for stage in range(3)
        }

    next_value = np.column_stack(
        [
            components["integrated"][:, 1],
            components["integrated"][:, 2],
            y,
        ]
    )
    residual = next_value - components["qobs"]
    means = cumulative.mean(axis=0)
    if np.any(np.abs(means) <= EPSILON):
        raise FloatingPointError("zero cumulative-weight mean")
    normalized_weight = cumulative / means
    contribution = components["integrated"][:, 0] + np.sum(
        normalized_weight * residual, axis=1
    )
    return contribution, {
        f"normalized_weight_mean_t{stage}": float(
            normalized_weight[:, stage].mean()
        )
        for stage in range(3)
    }


def _solve_logistic_fluctuation(
    outcome: np.ndarray,
    offset: np.ndarray,
    clever: np.ndarray,
    maximum_absolute_epsilon: float,
    tolerance: float,
    maximum_iterations: int,
) -> tuple[float, float, bool, int]:
    outcome = np.clip(np.asarray(outcome, dtype=float), 0.0, 1.0)
    clever = np.asarray(clever, dtype=float)

    def score(epsilon: float) -> float:
        prediction = expit_stable(offset + epsilon * clever)
        return float(np.mean(clever * (outcome - prediction)))

    lower = -float(maximum_absolute_epsilon)
    upper = float(maximum_absolute_epsilon)
    score_lower = score(lower)
    score_upper = score(upper)
    if score_lower == 0.0:
        return lower, 0.0, True, 0
    if score_upper == 0.0:
        return upper, 0.0, True, 0
    if score_lower * score_upper < 0.0:
        epsilon, result = brentq(
            score,
            lower,
            upper,
            xtol=tolerance,
            maxiter=maximum_iterations,
            full_output=True,
        )
        residual = abs(score(float(epsilon)))
        return (
            float(epsilon),
            float(residual),
            bool(result.converged and residual <= max(tolerance * 10.0, 1e-7)),
            int(result.iterations),
        )
    # A boundary solution is explicit non-convergence for the pilot integrity
    # audit; it is returned for diagnosis rather than silently accepted.
    candidates = [(lower, abs(score_lower)), (upper, abs(score_upper))]
    epsilon, residual = min(candidates, key=lambda item: item[1])
    return float(epsilon), float(residual), False, 0


def sequential_tmle_contribution(
    data: pd.DataFrame,
    components: dict[str, np.ndarray],
    intervention: np.ndarray,
    propensity: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]], float]:
    """Apply a cross-fitted, bounded sequential logistic fluctuation."""
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    y = data["Y"].to_numpy(dtype=float)
    _, cumulative = _ratios(actions, intervention, propensity)
    lower, upper = map(float, config["outcome_bounds"])
    q0 = np.clip(np.asarray(components["q0"], dtype=float).copy(), lower, upper)
    q1 = np.clip(np.asarray(components["q1"], dtype=float).copy(), lower, upper)
    qobs = np.where(actions == 1, q1, q0)
    integrated = (1.0 - intervention) * q0 + intervention * q1
    target_outcome = y.copy()
    diagnostics: list[dict[str, Any]] = []

    for stage in reversed(range(3)):
        clever_observed = cumulative[:, stage]
        epsilon, residual, converged, iterations = _solve_logistic_fluctuation(
            target_outcome,
            logit_clipped(qobs[:, stage], (lower, upper)),
            clever_observed,
            float(config["maximum_absolute_epsilon"]),
            float(config["score_tolerance"]),
            int(config["maximum_iterations"]),
        )
        previous = (
            np.ones(len(data), dtype=float)
            if stage == 0
            else cumulative[:, stage - 1]
        )
        g = propensity[:, stage]
        q = intervention[:, stage]
        clever0 = previous * (1.0 - q) / (1.0 - g)
        clever1 = previous * q / g
        q0[:, stage] = expit_stable(
            logit_clipped(q0[:, stage], (lower, upper)) + epsilon * clever0
        )
        q1[:, stage] = expit_stable(
            logit_clipped(q1[:, stage], (lower, upper)) + epsilon * clever1
        )
        qobs[:, stage] = np.where(
            actions[:, stage] == 1, q1[:, stage], q0[:, stage]
        )
        integrated[:, stage] = (
            (1.0 - q) * q0[:, stage] + q * q1[:, stage]
        )
        target_outcome = integrated[:, stage]
        diagnostics.append(
            {
                "decision_time": stage,
                "epsilon": epsilon,
                "score_residual": residual,
                "converged": converged,
                "iterations": iterations,
                "maximum_clever_covariate": float(np.max(clever_observed)),
            }
        )

    targeted = {
        "q0": q0,
        "q1": q1,
        "qobs": qobs,
        "integrated": integrated,
    }
    contribution, _ = sequential_sdr_contribution(
        data, targeted, intervention, propensity, normalized=False
    )
    substitution_mean = float(np.mean(integrated[:, 0]))
    identity_error = abs(float(np.mean(contribution)) - substitution_mean)
    return contribution, diagnostics, identity_error


def cumulative_weight_diagnostics(
    data: pd.DataFrame,
    intervention: np.ndarray,
    propensity: np.ndarray,
) -> dict[str, float]:
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    _, cumulative = _ratios(actions, intervention, propensity)
    terminal = cumulative[:, -1]
    total = float(np.sum(terminal))
    ess = total * total / max(float(np.sum(np.square(terminal))), EPSILON)
    return {
        "mean": float(np.mean(terminal)),
        "p99": float(np.quantile(terminal, 0.99)),
        "maximum": float(np.max(terminal)),
        "ess_fraction": float(ess / len(terminal)),
        "extreme_frequency": float(np.mean(terminal > 100.0)),
    }
