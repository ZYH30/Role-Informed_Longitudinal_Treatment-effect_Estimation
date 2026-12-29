"""Marginal-preserving bounded dynamic residualized Q learning.

The risk-difference surface is parameterized inside its history-specific legal
interval.  Consequently Q0/Q1 remain bounded and preserve the fitted marginal
mean exactly; no post-hoc clipping of action values is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.estimation.v3_policy_recursive_q import (
    _empty_components,
    _fit_propensity_ridge,
    _fit_semantic_ridge,
    _modifier_matrix,
    _validate_components,
    deterministic_fold_assignments,
)
from src.estimation.v3_safe_targeting import intervention_matrices
from src.estimation.v3_targeted_nuisance import validate_feature_map


def _expit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    output = np.empty_like(value)
    positive = value >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    negative = np.exp(value[~positive])
    output[~positive] = negative / (1.0 + negative)
    return output


def legal_risk_difference_bounds(
    marginal: np.ndarray,
    propensity: np.ndarray,
    q_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact tau bounds implied by bounded Q0/Q1."""
    marginal = np.asarray(marginal, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    lower_q, upper_q = map(float, q_bounds)
    if np.any((marginal < lower_q) | (marginal > upper_q)):
        raise ValueError("marginal must lie inside Q bounds")
    if np.any((propensity <= 0.0) | (propensity >= 1.0)):
        raise ValueError("propensity must lie strictly inside (0,1)")
    lower = np.maximum(
        (marginal - upper_q) / propensity,
        (lower_q - marginal) / (1.0 - propensity),
    )
    upper = np.minimum(
        (marginal - lower_q) / propensity,
        (upper_q - marginal) / (1.0 - propensity),
    )
    if np.any(lower > 1e-12) or np.any(upper < -1e-12):
        raise AssertionError("zero risk difference is not in legal interval")
    return lower, upper


@dataclass(frozen=True)
class BoundedTauModel:
    modifier_mean: np.ndarray
    modifier_scale: np.ndarray
    coefficients: np.ndarray

    def linear_score(self, modifiers: np.ndarray) -> np.ndarray:
        modifiers = np.asarray(modifiers, dtype=float)
        standardized = (modifiers - self.modifier_mean) / self.modifier_scale
        design = np.column_stack([np.ones(len(modifiers)), standardized])
        return design @ self.coefficients

    def predict(
        self,
        modifiers: np.ndarray,
        marginal: np.ndarray,
        propensity: np.ndarray,
        q_bounds: tuple[float, float],
    ) -> np.ndarray:
        lower, upper = legal_risk_difference_bounds(
            marginal, propensity, q_bounds
        )
        width = upper - lower
        zero_probability = np.divide(
            -lower,
            width,
            out=np.full_like(width, 0.5),
            where=width > 1e-14,
        )
        zero_probability = np.clip(zero_probability, 1e-12, 1.0 - 1e-12)
        zero_offset = np.log(zero_probability / (1.0 - zero_probability))
        mapped = _expit(zero_offset + self.linear_score(modifiers))
        return lower + width * mapped


def _bounded_components(
    model: BoundedTauModel,
    modifiers: np.ndarray,
    marginal: np.ndarray,
    propensity: np.ndarray,
    q_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau = model.predict(modifiers, marginal, propensity, q_bounds)
    q0 = marginal - propensity * tau
    q1 = marginal + (1.0 - propensity) * tau
    return q0, q1, tau


def fit_bounded_tau_model(
    modifiers: np.ndarray,
    marginal: np.ndarray,
    propensity: np.ndarray,
    action: np.ndarray,
    target: np.ndarray,
    config: dict[str, Any],
) -> tuple[BoundedTauModel, dict[str, Any]]:
    """Fit fractional-Bernoulli loss in the legal risk-difference domain."""
    modifiers = np.asarray(modifiers, dtype=float)
    marginal = np.asarray(marginal, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    action = np.asarray(action, dtype=float)
    target = np.asarray(target, dtype=float)
    q_bounds = tuple(map(float, config["q_bounds"]))
    lower, upper = legal_risk_difference_bounds(marginal, propensity, q_bounds)
    width = upper - lower
    zero_probability = np.divide(
        -lower,
        width,
        out=np.full_like(width, 0.5),
        where=width > 1e-14,
    )
    zero_probability = np.clip(zero_probability, 1e-12, 1.0 - 1e-12)
    zero_offset = np.log(zero_probability / (1.0 - zero_probability))
    modifier_mean = modifiers.mean(axis=0)
    modifier_scale = modifiers.std(axis=0)
    modifier_scale = np.where(modifier_scale > 1e-10, modifier_scale, 1.0)
    standardized = (modifiers - modifier_mean) / modifier_scale
    design = np.column_stack([np.ones(len(modifiers)), standardized])
    ridge = float(config["ridge_constant"])
    n = len(target)

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        score = design @ coefficients
        mapped = _expit(zero_offset + score)
        tau = lower + width * mapped
        probability = marginal + (action - propensity) * tau
        clipped = np.clip(probability, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(
            target * np.log(clipped) + (1.0 - target) * np.log1p(-clipped)
        ) + 0.5 * ridge * float(coefficients @ coefficients) / n
        derivative_tau = width * mapped * (1.0 - mapped)
        derivative_probability = (action - propensity) * derivative_tau
        score_residual = (
            (probability - target)
            / (clipped * (1.0 - clipped))
            * derivative_probability
        )
        gradient = design.T @ score_residual / n + ridge * coefficients / n
        return float(loss), np.asarray(gradient, dtype=float)

    initial = np.zeros(design.shape[1], dtype=float)
    result = minimize(
        fun=lambda value: objective(value)[0],
        x0=initial,
        jac=lambda value: objective(value)[1],
        method="L-BFGS-B",
        options={
            "maxiter": int(config["maximum_iterations"]),
            "gtol": float(config["gradient_tolerance"]),
            "ftol": float(config["function_tolerance"]),
            "maxls": 50,
        },
    )
    model = BoundedTauModel(
        modifier_mean,
        modifier_scale,
        np.asarray(result.x, dtype=float),
    )
    q0, q1, tau = _bounded_components(
        model, modifiers, marginal, propensity, q_bounds
    )
    qobs = np.where(action == 1.0, q1, q0)
    marginal_error = float(
        np.max(np.abs((1.0 - propensity) * q0 + propensity * q1 - marginal))
    )
    gradient_maximum = float(np.max(np.abs(objective(result.x)[1])))
    diagnostic = {
        "optimizer_converged": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_iterations": int(result.nit),
        "optimizer_message": str(result.message),
        "maximum_gradient": gradient_maximum,
        "objective": float(result.fun),
        "marginal_reconstruction_error": marginal_error,
        "minimum_q": float(min(q0.min(), q1.min())),
        "maximum_q": float(max(q0.max(), q1.max())),
        "boundary_frequency": float(
            np.mean(
                (q0 <= q_bounds[0] + 1e-8)
                | (q0 >= q_bounds[1] - 1e-8)
                | (q1 <= q_bounds[0] + 1e-8)
                | (q1 >= q_bounds[1] - 1e-8)
            )
        ),
        "mean_tau": float(np.mean(tau)),
        "tau_sd": float(np.std(tau)),
        "observed_cross_entropy": float(
            -np.mean(
                target * np.log(np.clip(qobs, 1e-12, 1.0 - 1e-12))
                + (1.0 - target)
                * np.log1p(-np.clip(qobs, 1e-12, 1.0 - 1e-12))
            )
        ),
    }
    return model, diagnostic


def _fit_bounded_stage(
    train_frame: pd.DataFrame,
    train_action: np.ndarray,
    train_target: np.ndarray,
    valid_frame: pd.DataFrame,
    config: dict[str, Any],
    inner_assignment: np.ndarray,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    marginal_oof = np.full(len(train_frame), np.nan, dtype=float)
    propensity_oof = np.full(len(train_frame), np.nan, dtype=float)
    nuisance_convergence: list[bool] = []
    selected_alphas: list[float] = []
    marginal_clip_counts: list[float] = []
    q_bounds = tuple(map(float, config["q_bounds"]))
    for inner_value in sorted(np.unique(inner_assignment)):
        fold = int(inner_value)
        inner_train = np.flatnonzero(inner_assignment != fold)
        inner_valid = np.flatnonzero(inner_assignment == fold)
        marginal_model = _fit_semantic_ridge(
            train_frame.iloc[inner_train],
            train_target[inner_train],
            list(map(float, config["outcome_alphas"])),
        )
        propensity_model, converged = _fit_propensity_ridge(
            train_frame.iloc[inner_train],
            train_action[inner_train],
            config,
            seed + 1000 * fold,
        )
        raw_marginal = marginal_model.predict(train_frame.iloc[inner_valid])
        marginal_oof[inner_valid] = np.clip(
            raw_marginal, q_bounds[0], q_bounds[1]
        )
        propensity_oof[inner_valid] = propensity_model.predict(
            train_frame.iloc[inner_valid]
        )
        marginal_clip_counts.append(
            float(
                np.mean(
                    (raw_marginal < q_bounds[0]) | (raw_marginal > q_bounds[1])
                )
            )
        )
        nuisance_convergence.append(converged)
        selected_alphas.append(float(marginal_model.model.alpha_))
    if np.isnan(marginal_oof).any() or np.isnan(propensity_oof).any():
        raise AssertionError("incomplete bounded-DRDQ nuisance cross-fit")

    marginal_full = _fit_semantic_ridge(
        train_frame,
        train_target,
        list(map(float, config["outcome_alphas"])),
    )
    propensity_full, full_converged = _fit_propensity_ridge(
        train_frame, train_action, config, seed + 99_000
    )
    raw_marginal_valid = marginal_full.predict(valid_frame)
    marginal_valid = np.clip(raw_marginal_valid, q_bounds[0], q_bounds[1])
    propensity_valid = propensity_full.predict(valid_frame)
    train_modifiers, modifier_names = _modifier_matrix(
        train_frame, "score", marginal_oof, propensity_oof
    )
    valid_modifiers, _ = _modifier_matrix(
        valid_frame, "score", marginal_valid, propensity_valid
    )

    tau_oof = np.full(len(train_frame), np.nan, dtype=float)
    q0_oof = np.full(len(train_frame), np.nan, dtype=float)
    q1_oof = np.full(len(train_frame), np.nan, dtype=float)
    optimizer_diagnostics: list[dict[str, Any]] = []
    for inner_value in sorted(np.unique(inner_assignment)):
        fold = int(inner_value)
        inner_train = np.flatnonzero(inner_assignment != fold)
        inner_valid = np.flatnonzero(inner_assignment == fold)
        tau_model, diagnostic = fit_bounded_tau_model(
            train_modifiers[inner_train],
            marginal_oof[inner_train],
            propensity_oof[inner_train],
            train_action[inner_train],
            train_target[inner_train],
            config,
        )
        q0, q1, tau = _bounded_components(
            tau_model,
            train_modifiers[inner_valid],
            marginal_oof[inner_valid],
            propensity_oof[inner_valid],
            q_bounds,
        )
        q0_oof[inner_valid] = q0
        q1_oof[inner_valid] = q1
        tau_oof[inner_valid] = tau
        optimizer_diagnostics.append(diagnostic)
    if np.isnan(q0_oof).any() or np.isnan(q1_oof).any() or np.isnan(tau_oof).any():
        raise AssertionError("incomplete bounded-DRDQ tau cross-fit")

    tau_model, full_diagnostic = fit_bounded_tau_model(
        train_modifiers,
        marginal_oof,
        propensity_oof,
        train_action,
        train_target,
        config,
    )
    q0_valid, q1_valid, tau_valid = _bounded_components(
        tau_model,
        valid_modifiers,
        marginal_valid,
        propensity_valid,
        q_bounds,
    )
    train_qobs = np.where(train_action == 1, q1_oof, q0_oof)
    marginal_error = max(
        float(
            np.max(
                np.abs(
                    (1.0 - propensity_oof) * q0_oof
                    + propensity_oof * q1_oof
                    - marginal_oof
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    (1.0 - propensity_valid) * q0_valid
                    + propensity_valid * q1_valid
                    - marginal_valid
                )
            )
        ),
    )
    all_optimizers = [full_diagnostic, *optimizer_diagnostics]
    diagnostics = {
        "representation": "score",
        "modifier_names": "|".join(modifier_names),
        "modifier_count": len(modifier_names),
        "outcome_selected_alpha": float(marginal_full.model.alpha_),
        "mean_inner_outcome_selected_alpha": float(np.mean(selected_alphas)),
        "nuisance_converged": bool(full_converged and all(nuisance_convergence)),
        "optimizer_converged": bool(
            all(row["optimizer_converged"] for row in all_optimizers)
        ),
        "maximum_optimizer_gradient": float(
            max(row["maximum_gradient"] for row in all_optimizers)
        ),
        "maximum_marginal_reconstruction_error": marginal_error,
        "training_oof_bellman_mse": float(
            np.mean(np.square(train_target - train_qobs))
        ),
        "training_oof_marginal_mse": float(
            np.mean(np.square(train_target - marginal_oof))
        ),
        "action_residual_second_moment": float(
            np.mean(np.square(train_action - propensity_oof))
        ),
        "mean_tau": float(np.mean(tau_valid)),
        "tau_sd": float(np.std(tau_valid)),
        "training_marginal_clipping_fraction": float(
            np.mean(marginal_clip_counts)
        ),
        "validation_marginal_clipping_fraction": float(
            np.mean(
                (raw_marginal_valid < q_bounds[0])
                | (raw_marginal_valid > q_bounds[1])
            )
        ),
        "posthoc_q_clipping_fraction": 0.0,
        "maximum_boundary_frequency": float(
            max(row["boundary_frequency"] for row in all_optimizers)
        ),
    }
    return (
        {
            "q0": q0_oof,
            "q1": q1_oof,
            "qobs": train_qobs,
            "marginal": marginal_oof,
            "propensity": propensity_oof,
            "tau": tau_oof,
        },
        {
            "q0": q0_valid,
            "q1": q1_valid,
            "marginal": marginal_valid,
            "propensity": propensity_valid,
            "tau": tau_valid,
        },
        diagnostics,
    )


def crossfit_bounded_marginal_drdq(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float],
    config: dict[str, Any],
    inner_folds: int,
    seed: int,
) -> tuple[dict[float, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Cross-fit bounded marginal-preserving DRDQ through three decisions."""
    validate_feature_map(feature_map)
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid outer fold assignments")
    q_bounds = tuple(map(float, config["q_bounds"]))
    output = _empty_components(len(data), deltas)
    intervention = intervention_matrices(data, policy, deltas)
    y = data["Y"].to_numpy(dtype=float)
    diagnostics: list[dict[str, Any]] = []

    for outer_value in sorted(np.unique(assignments)):
        outer_fold = int(outer_value)
        train = np.flatnonzero(assignments != outer_fold)
        valid = np.flatnonzero(assignments == outer_fold)
        inner_assignment = deterministic_fold_assignments(
            len(train), inner_folds, seed + 100_000 * outer_fold
        )
        for delta_value in deltas:
            delta = float(delta_value)
            pseudo_train = y[train].copy()
            pseudo_valid = y[valid].copy()
            for stage in reversed(range(3)):
                features = feature_map[stage]
                action_train = data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
                action_valid = data.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
                train_prediction, valid_prediction, diagnostic = _fit_bounded_stage(
                    data.iloc[train][features],
                    action_train,
                    pseudo_train,
                    data.iloc[valid][features],
                    config,
                    inner_assignment,
                    seed
                    + 10_000_000 * outer_fold
                    + 1000 * int(round(delta * 10))
                    + stage,
                )
                qobs_valid = np.where(
                    action_valid == 1,
                    valid_prediction["q1"],
                    valid_prediction["q0"],
                )
                integrated_train = (
                    (1.0 - intervention[delta][train, stage])
                    * train_prediction["q0"]
                    + intervention[delta][train, stage] * train_prediction["q1"]
                )
                integrated_valid = (
                    (1.0 - intervention[delta][valid, stage])
                    * valid_prediction["q0"]
                    + intervention[delta][valid, stage] * valid_prediction["q1"]
                )
                values = output[delta]
                values["q0"][valid, stage] = valid_prediction["q0"]
                values["q1"][valid, stage] = valid_prediction["q1"]
                values["qobs"][valid, stage] = qobs_valid
                values["integrated"][valid, stage] = integrated_valid
                values["q_squared_error"][valid, stage] = np.square(
                    pseudo_valid - qobs_valid
                )
                diagnostics.append(
                    {
                        "outer_fold": outer_fold,
                        "delta": delta,
                        "decision_time": stage,
                        "inner_folds": int(inner_folds),
                        "raw_feature_count": len(features),
                        "validation_bellman_mse": float(
                            np.mean(np.square(pseudo_valid - qobs_valid))
                        ),
                        "mean_action_contrast": float(
                            np.mean(valid_prediction["q1"] - valid_prediction["q0"])
                        ),
                        "action_contrast_sd": float(
                            np.std(valid_prediction["q1"] - valid_prediction["q0"])
                        ),
                        **diagnostic,
                    }
                )
                pseudo_train = integrated_train
                pseudo_valid = integrated_valid

    _validate_components(output, q_bounds)
    return output, diagnostics
