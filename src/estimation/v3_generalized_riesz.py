"""Positive-domain generalized recursive Riesz estimation.

The UKL-compatible exponential link is fit only on outer-training folds. The
module does not access Monte Carlo truth or patient outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_recursive_riesz import (
    PolynomialRieszBasis,
    _counterfactual_raw,
    _fit_stage,
    fit_polynomial_riesz_basis,
)
from src.estimation.v3_targeted_nuisance import EPSILON, validate_feature_map


@dataclass(frozen=True)
class PositiveRieszStageModel:
    basis: PolynomialRieszBasis
    coefficients: np.ndarray
    maximum_absolute_linear_predictor: float

    def design(self, raw_values: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.ones(len(raw_values)), self.basis.transform(raw_values)]
        )

    def linear_predictor(self, raw_values: np.ndarray) -> np.ndarray:
        return self.design(raw_values) @ self.coefficients

    def predict(self, raw_values: np.ndarray) -> np.ndarray:
        linear = self.linear_predictor(raw_values)
        bounded = np.clip(
            linear,
            -self.maximum_absolute_linear_predictor,
            self.maximum_absolute_linear_predictor,
        )
        return np.exp(bounded)


def _objective(
    design: np.ndarray,
    moment: np.ndarray,
    coefficients: np.ndarray,
    ridge: float,
    penalty: np.ndarray,
    maximum_linear: float,
) -> float:
    linear = design @ coefficients
    if np.max(np.abs(linear)) > maximum_linear:
        return np.inf
    return float(
        np.mean(np.exp(linear))
        - moment @ coefficients
        + 0.5 * ridge * coefficients @ penalty @ coefficients
    )


def _fit_ukl_stage(
    observed_raw: np.ndarray,
    raw_zero: np.ndarray,
    raw_one: np.ndarray,
    raw_names: list[str],
    q: np.ndarray,
    alpha_previous: np.ndarray,
    degree: int,
    ridge: float,
    optimization: dict[str, Any],
) -> tuple[PositiveRieszStageModel, dict[str, Any], np.ndarray]:
    basis = fit_polynomial_riesz_basis(observed_raw, raw_names, degree)
    phi_observed = np.column_stack(
        [np.ones(len(observed_raw)), basis.transform(observed_raw)]
    )
    phi_zero = np.column_stack([np.ones(len(raw_zero)), basis.transform(raw_zero)])
    phi_one = np.column_stack([np.ones(len(raw_one)), basis.transform(raw_one)])
    phi_policy = (1.0 - q[:, None]) * phi_zero + q[:, None] * phi_one
    moment = np.mean(alpha_previous[:, None] * phi_policy, axis=0)
    penalty = np.eye(phi_observed.shape[1])
    penalty[0, 0] = 0.0
    maximum_linear = float(optimization["maximum_absolute_linear_predictor"])
    tolerance = float(optimization["gradient_tolerance"])
    minimum_step = float(optimization["minimum_step"])
    maximum_iterations = int(optimization["maximum_iterations"])
    if maximum_linear <= 0 or tolerance <= 0 or minimum_step <= 0:
        raise ValueError("invalid UKL optimization controls")

    coefficients = np.zeros(phi_observed.shape[1], dtype=float)
    coefficients[0] = float(np.log(max(np.mean(alpha_previous), EPSILON)))
    converged = False
    line_search_failed = False
    used_pinv = False
    iterations = 0
    for iteration in range(1, maximum_iterations + 1):
        iterations = iteration
        linear = phi_observed @ coefficients
        if np.max(np.abs(linear)) > maximum_linear:
            line_search_failed = True
            break
        alpha = np.exp(linear)
        gradient = (
            np.mean(alpha[:, None] * phi_observed, axis=0)
            - moment
            + ridge * penalty @ coefficients
        )
        if float(np.max(np.abs(gradient))) <= tolerance:
            converged = True
            break
        hessian = (
            phi_observed.T @ (alpha[:, None] * phi_observed)
            / len(phi_observed)
            + ridge * penalty
        )
        try:
            newton_step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            newton_step = np.linalg.pinv(hessian) @ gradient
            used_pinv = True
        direction = -newton_step
        current = _objective(
            phi_observed,
            moment,
            coefficients,
            ridge,
            penalty,
            maximum_linear,
        )
        directional_derivative = float(gradient @ direction)
        step = 1.0
        accepted = False
        while step >= minimum_step:
            candidate = coefficients + step * direction
            candidate_objective = _objective(
                phi_observed,
                moment,
                candidate,
                ridge,
                penalty,
                maximum_linear,
            )
            if np.isfinite(candidate_objective) and candidate_objective <= (
                current + 1e-4 * step * directional_derivative
            ):
                coefficients = candidate
                accepted = True
                break
            step *= 0.5
        if not accepted:
            line_search_failed = True
            break

    linear = phi_observed @ coefficients
    alpha = np.exp(np.clip(linear, -maximum_linear, maximum_linear))
    gradient = (
        np.mean(alpha[:, None] * phi_observed, axis=0)
        - moment
        + ridge * penalty @ coefficients
    )
    hessian = (
        phi_observed.T @ (alpha[:, None] * phi_observed)
        / len(phi_observed)
        + ridge * penalty
    )
    gradient_error = float(np.max(np.abs(gradient)))
    converged = bool(converged or gradient_error <= tolerance)
    model = PositiveRieszStageModel(basis, coefficients, maximum_linear)
    diagnostics = {
        "loss": "ukl",
        "ridge": float(ridge),
        "basis_dimension": int(phi_observed.shape[1]),
        "training_objective": _objective(
            phi_observed,
            moment,
            coefficients,
            ridge,
            penalty,
            maximum_linear,
        ),
        "training_gradient_error": gradient_error,
        "training_unregularized_moment_maximum": float(
            np.max(
                np.abs(
                    np.mean(alpha[:, None] * phi_observed, axis=0) - moment
                )
            )
        ),
        "training_mean": float(np.mean(alpha)),
        "previous_training_mean": float(np.mean(alpha_previous)),
        "condition_number": float(np.linalg.cond(hessian)),
        "iterations": int(iterations),
        "converged": converged,
        "line_search_failed": bool(line_search_failed),
        "used_pinv": bool(used_pinv),
        "training_linear_clip_fraction": float(
            np.mean(np.abs(linear) > maximum_linear)
        ),
    }
    return model, diagnostics, alpha


def crossfit_recursive_ukl_riesz(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    degree: int,
    ridge_constant: float,
    optimization: dict[str, Any],
) -> tuple[dict[float, np.ndarray], pd.DataFrame]:
    """Estimate positive recursive representers on outer-training complements."""
    validate_feature_map(feature_map)
    if ridge_constant < 0:
        raise ValueError("ridge_constant must be nonnegative")
    assignments = np.asarray(assignments)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid assignments")
    output = {
        float(delta): np.full((len(data), 3), np.nan, dtype=float)
        for delta in q_matrices
    }
    rows: list[dict[str, Any]] = []
    maximum_linear = float(optimization["maximum_absolute_linear_predictor"])

    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        if len(train) == 0 or len(valid) == 0:
            raise ValueError("each fold must contain training and held-out rows")
        ridge = float(ridge_constant) / np.sqrt(len(train))
        for delta in sorted(q_matrices):
            previous_train = np.ones(len(train), dtype=float)
            previous_valid = np.ones(len(valid), dtype=float)
            for stage in range(3):
                features = feature_map[stage]
                names = [*features, "A_current"]
                observed_train = _counterfactual_raw(
                    data, train, features, stage, None
                )
                zero_train = _counterfactual_raw(
                    data, train, features, stage, 0.0
                )
                one_train = _counterfactual_raw(
                    data, train, features, stage, 1.0
                )
                model, diagnostics, fitted_train = _fit_ukl_stage(
                    observed_train,
                    zero_train,
                    one_train,
                    names,
                    q_matrices[delta][train, stage],
                    previous_train,
                    degree,
                    ridge,
                    optimization,
                )

                observed_valid = _counterfactual_raw(
                    data, valid, features, stage, None
                )
                zero_valid = _counterfactual_raw(
                    data, valid, features, stage, 0.0
                )
                one_valid = _counterfactual_raw(
                    data, valid, features, stage, 1.0
                )
                prediction_valid = model.predict(observed_valid)
                phi_observed = model.design(observed_valid)
                phi_zero = model.design(zero_valid)
                phi_one = model.design(one_valid)
                q_valid = q_matrices[delta][valid, stage]
                phi_policy = (
                    (1.0 - q_valid[:, None]) * phi_zero
                    + q_valid[:, None] * phi_one
                )
                heldout_moment = np.mean(
                    prediction_valid[:, None] * phi_observed
                    - previous_valid[:, None] * phi_policy,
                    axis=0,
                )
                eta_observed = model.linear_predictor(observed_valid)
                eta_zero = model.linear_predictor(zero_valid)
                eta_one = model.linear_predictor(one_valid)
                eta_policy = (1.0 - q_valid) * eta_zero + q_valid * eta_one
                heldout_objective = float(
                    np.mean(prediction_valid)
                    - np.mean(previous_valid * eta_policy)
                )
                linear_clip_fraction = float(
                    np.mean(np.abs(eta_observed) > maximum_linear)
                )
                output[float(delta)][valid, stage] = prediction_valid
                rows.append(
                    {
                        "fold": fold,
                        "delta": float(delta),
                        "decision_time": stage,
                        "degree": int(degree),
                        "ridge_constant": float(ridge_constant),
                        "raw_feature_count": len(names),
                        "heldout_objective": heldout_objective,
                        "heldout_moment_l2": float(
                            np.sqrt(np.mean(np.square(heldout_moment)))
                        ),
                        "heldout_moment_maximum": float(
                            np.max(np.abs(heldout_moment))
                        ),
                        "heldout_minimum": float(np.min(prediction_valid)),
                        "heldout_mean": float(np.mean(prediction_valid)),
                        "heldout_sd": float(np.std(prediction_valid)),
                        "heldout_p01": float(
                            np.quantile(prediction_valid, 0.01)
                        ),
                        "heldout_p99": float(
                            np.quantile(prediction_valid, 0.99)
                        ),
                        "heldout_maximum": float(np.max(prediction_valid)),
                        "heldout_negative_fraction": float(
                            np.mean(prediction_valid < 0.0)
                        ),
                        "heldout_ess_fraction": float(
                            np.square(np.sum(prediction_valid))
                            / max(
                                len(valid)
                                * float(np.sum(np.square(prediction_valid))),
                                EPSILON,
                            )
                        ),
                        "heldout_linear_clip_fraction": linear_clip_fraction,
                        **diagnostics,
                    }
                )
                previous_train = fitted_train
                previous_valid = prediction_valid

    for delta, values in output.items():
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise FloatingPointError(
                f"nonfinite positive recursive Riesz prediction at delta={delta}"
            )
        if np.any(values <= 0.0):
            raise FloatingPointError(
                f"nonpositive UKL recursive Riesz prediction at delta={delta}"
            )
    return output, pd.DataFrame(rows)


def crossfit_recursive_sq_projected(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    degree: int,
    ridge_constant: float,
) -> tuple[dict[float, np.ndarray], pd.DataFrame]:
    """Fit SQ equations unchanged and project only held-out representers."""
    validate_feature_map(feature_map)
    if ridge_constant < 0:
        raise ValueError("ridge_constant must be nonnegative")
    assignments = np.asarray(assignments)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid assignments")
    output = {
        float(delta): np.full((len(data), 3), np.nan, dtype=float)
        for delta in q_matrices
    }
    rows: list[dict[str, Any]] = []

    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        ridge = float(ridge_constant) / np.sqrt(len(train))
        cap = float(np.sqrt(len(train)))
        for delta in sorted(q_matrices):
            previous_train = np.ones(len(train), dtype=float)
            previous_valid = np.ones(len(valid), dtype=float)
            for stage in range(3):
                features = feature_map[stage]
                names = [*features, "A_current"]
                observed_train = _counterfactual_raw(
                    data, train, features, stage, None
                )
                zero_train = _counterfactual_raw(
                    data, train, features, stage, 0.0
                )
                one_train = _counterfactual_raw(
                    data, train, features, stage, 1.0
                )
                model, diagnostics, fitted_train = _fit_stage(
                    observed_train,
                    zero_train,
                    one_train,
                    names,
                    q_matrices[delta][train, stage],
                    previous_train,
                    degree,
                    ridge,
                    "none",
                )
                observed_valid = _counterfactual_raw(
                    data, valid, features, stage, None
                )
                zero_valid = _counterfactual_raw(
                    data, valid, features, stage, 0.0
                )
                one_valid = _counterfactual_raw(
                    data, valid, features, stage, 1.0
                )
                raw_valid = model.predict(observed_valid, projected=False)
                projected_valid = np.clip(raw_valid, 0.0, cap)
                output[float(delta)][valid, stage] = projected_valid

                phi_observed = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(observed_valid)]
                )
                phi_zero = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(zero_valid)]
                )
                phi_one = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(one_valid)]
                )
                q_valid = q_matrices[delta][valid, stage]
                phi_policy = (
                    (1.0 - q_valid[:, None]) * phi_zero
                    + q_valid[:, None] * phi_one
                )
                heldout_moment = np.mean(
                    projected_valid[:, None] * phi_observed
                    - previous_valid[:, None] * phi_policy,
                    axis=0,
                )
                raw_zero = model.predict(zero_valid, projected=False)
                raw_one = model.predict(one_valid, projected=False)
                policy_prediction = (1.0 - q_valid) * raw_zero + q_valid * raw_one
                heldout_objective = float(
                    np.mean(np.square(raw_valid))
                    - 2.0 * np.mean(previous_valid * policy_prediction)
                )
                unregularized = float(
                    max(
                        float(diagnostics["normal_equation_error"]),
                        ridge
                        * float(np.max(np.abs(model.coefficients[1:])))
                        if len(model.coefficients) > 1
                        else 0.0,
                    )
                )
                rows.append(
                    {
                        "fold": fold,
                        "delta": float(delta),
                        "decision_time": stage,
                        "loss": "sq_projected",
                        "degree": int(degree),
                        "ridge_constant": float(ridge_constant),
                        "raw_feature_count": len(names),
                        "training_objective": float(
                            diagnostics["training_riesz_loss"]
                        ),
                        "training_gradient_error": float(
                            diagnostics["normal_equation_error"]
                        ),
                        "training_unregularized_moment_maximum": unregularized,
                        "training_mean": float(np.mean(fitted_train)),
                        "previous_training_mean": float(np.mean(previous_train)),
                        "condition_number": float(diagnostics["condition_number"]),
                        "iterations": 1,
                        "converged": True,
                        "line_search_failed": False,
                        "used_pinv": bool(diagnostics["used_pinv"]),
                        "training_linear_clip_fraction": 0.0,
                        "heldout_objective": heldout_objective,
                        "heldout_moment_l2": float(
                            np.sqrt(np.mean(np.square(heldout_moment)))
                        ),
                        "heldout_moment_maximum": float(
                            np.max(np.abs(heldout_moment))
                        ),
                        "heldout_minimum": float(np.min(projected_valid)),
                        "heldout_mean": float(np.mean(projected_valid)),
                        "heldout_sd": float(np.std(projected_valid)),
                        "heldout_p01": float(np.quantile(projected_valid, 0.01)),
                        "heldout_p99": float(np.quantile(projected_valid, 0.99)),
                        "heldout_maximum": float(np.max(projected_valid)),
                        "heldout_negative_fraction": float(
                            np.mean(projected_valid < 0.0)
                        ),
                        "heldout_raw_negative_fraction": float(
                            np.mean(raw_valid < 0.0)
                        ),
                        "heldout_projection_fraction": float(
                            np.mean((raw_valid < 0.0) | (raw_valid > cap))
                        ),
                        "heldout_ess_fraction": float(
                            np.square(np.sum(projected_valid))
                            / max(
                                len(valid)
                                * float(np.sum(np.square(projected_valid))),
                                EPSILON,
                            )
                        ),
                        "heldout_linear_clip_fraction": 0.0,
                        "projection_cap": cap,
                    }
                )
                previous_train = fitted_train
                previous_valid = projected_valid

    for delta, values in output.items():
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise FloatingPointError(
                f"nonfinite projected SQ Riesz prediction at delta={delta}"
            )
        if np.any(values < 0.0):
            raise FloatingPointError(
                f"negative projected SQ Riesz prediction at delta={delta}"
            )
    return output, pd.DataFrame(rows)
