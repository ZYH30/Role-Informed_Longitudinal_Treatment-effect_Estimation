"""Domain-constrained Basu-power recursive Riesz estimation.

This module is a Stage-2f extension. It leaves the frozen Stage-2e module
unchanged so its run-manifest hashes remain reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize

from src.estimation.v3_recursive_riesz import (
    PolynomialRieszBasis,
    _counterfactual_raw,
    fit_polynomial_riesz_basis,
)
from src.estimation.v3_targeted_nuisance import EPSILON, validate_feature_map


@dataclass(frozen=True)
class PowerRieszStageModel:
    basis: PolynomialRieszBasis
    coefficients: np.ndarray
    omega: float
    domain_margin: float

    @property
    def power_k(self) -> float:
        return 1.0 + 1.0 / self.omega

    def design(self, raw_values: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.ones(len(raw_values)), self.basis.transform(raw_values)]
        )

    def linear_predictor(self, raw_values: np.ndarray) -> np.ndarray:
        return self.design(raw_values) @ self.coefficients

    def domain_base(self, raw_values: np.ndarray) -> np.ndarray:
        return 1.0 + self.linear_predictor(raw_values) / self.power_k

    def predict(self, raw_values: np.ndarray) -> np.ndarray:
        base = np.maximum(self.domain_base(raw_values), self.domain_margin)
        return np.power(base, 1.0 / self.omega)


def _objective(
    observed_design: np.ndarray,
    all_design: np.ndarray,
    moment: np.ndarray,
    coefficients: np.ndarray,
    ridge: float,
    penalty: np.ndarray,
    omega: float,
    domain_margin: float,
) -> float:
    power_k = 1.0 + 1.0 / omega
    all_base = 1.0 + all_design @ coefficients / power_k
    if np.min(all_base) < domain_margin - 1e-10:
        return np.inf
    observed_base = 1.0 + observed_design @ coefficients / power_k
    observed_base = np.maximum(observed_base, domain_margin)
    value = (
        np.mean(np.power(observed_base, power_k))
        - moment @ coefficients
        + 0.5 * ridge * coefficients @ penalty @ coefficients
    )
    return float(value) if np.isfinite(value) else np.inf


def _fit_bp_stage(
    observed_raw: np.ndarray,
    raw_zero: np.ndarray,
    raw_one: np.ndarray,
    raw_names: list[str],
    q: np.ndarray,
    alpha_previous: np.ndarray,
    degree: int,
    ridge: float,
    omega: float,
    optimization: dict[str, Any],
) -> tuple[PowerRieszStageModel, dict[str, Any], np.ndarray]:
    if omega <= 0.0:
        raise ValueError("omega must be positive")
    domain_margin = float(optimization["bp_domain_margin"])
    tolerance = float(optimization["gradient_tolerance"])
    minimum_step = float(optimization["minimum_step"])
    maximum_iterations = int(optimization["maximum_iterations"])
    if not 0.0 < domain_margin < 1.0:
        raise ValueError("bp_domain_margin must be in (0, 1)")
    if tolerance <= 0.0 or minimum_step <= 0.0 or maximum_iterations <= 0:
        raise ValueError("invalid BP optimization controls")

    basis = fit_polynomial_riesz_basis(observed_raw, raw_names, degree)
    observed_design = np.column_stack(
        [np.ones(len(observed_raw)), basis.transform(observed_raw)]
    )
    zero_design = np.column_stack(
        [np.ones(len(raw_zero)), basis.transform(raw_zero)]
    )
    one_design = np.column_stack(
        [np.ones(len(raw_one)), basis.transform(raw_one)]
    )
    all_design = np.vstack([observed_design, zero_design, one_design])
    policy_design = (1.0 - q[:, None]) * zero_design + q[:, None] * one_design
    moment = np.mean(alpha_previous[:, None] * policy_design, axis=0)
    penalty = np.eye(observed_design.shape[1])
    penalty[0, 0] = 0.0
    power_k = 1.0 + 1.0 / omega

    coefficients = np.zeros(observed_design.shape[1], dtype=float)
    initial_base = max(float(np.mean(alpha_previous)) ** omega, 2.0 * domain_margin)
    coefficients[0] = power_k * (initial_base - 1.0)
    converged = False
    line_search_failed = False
    used_pinv = False
    iterations = 0
    constrained_fallback_used = False
    constrained_fallback_success = False
    optimizer_message = "damped_newton"

    for iteration in range(1, maximum_iterations + 1):
        iterations = iteration
        observed_base = 1.0 + observed_design @ coefficients / power_k
        all_base = 1.0 + all_design @ coefficients / power_k
        if np.min(all_base) < domain_margin:
            line_search_failed = True
            break
        alpha = np.power(observed_base, 1.0 / omega)
        gradient = (
            np.mean(alpha[:, None] * observed_design, axis=0)
            - moment
            + ridge * penalty @ coefficients
        )
        if float(np.max(np.abs(gradient))) <= tolerance:
            converged = True
            break
        hessian_weights = (
            np.power(observed_base, 1.0 / omega - 1.0) / (omega + 1.0)
        )
        hessian = (
            observed_design.T @ (hessian_weights[:, None] * observed_design)
            / len(observed_design)
            + ridge * penalty
        )
        try:
            newton_step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            newton_step = np.linalg.pinv(hessian) @ gradient
            used_pinv = True
        direction = -newton_step
        directional_derivative = float(gradient @ direction)
        base_change = all_design @ direction / power_k
        decreasing = base_change < 0.0
        maximum_step = 1.0
        if np.any(decreasing):
            feasible_steps = (
                (all_base[decreasing] - domain_margin)
                / (-base_change[decreasing])
            )
            maximum_step = min(
                maximum_step, 0.99 * float(np.min(feasible_steps))
            )
        step = maximum_step
        current = _objective(
            observed_design,
            all_design,
            moment,
            coefficients,
            ridge,
            penalty,
            omega,
            domain_margin,
        )
        accepted = False
        while step >= minimum_step:
            candidate = coefficients + step * direction
            candidate_value = _objective(
                observed_design,
                all_design,
                moment,
                candidate,
                ridge,
                penalty,
                omega,
                domain_margin,
            )
            if np.isfinite(candidate_value) and candidate_value <= (
                current + 1e-4 * step * directional_derivative
            ):
                coefficients = candidate
                accepted = True
                break
            step *= 0.5
        if not accepted:
            line_search_failed = True
            break

    if not converged:
        constrained_fallback_used = True

        def smooth_objective(candidate: np.ndarray) -> float:
            base = np.maximum(
                1.0 + observed_design @ candidate / power_k,
                0.5 * domain_margin,
            )
            return float(
                np.mean(np.power(base, power_k))
                - moment @ candidate
                + 0.5 * ridge * candidate @ penalty @ candidate
            )

        def smooth_gradient(candidate: np.ndarray) -> np.ndarray:
            base = np.maximum(
                1.0 + observed_design @ candidate / power_k,
                0.5 * domain_margin,
            )
            alpha_candidate = np.power(base, 1.0 / omega)
            return (
                np.mean(
                    alpha_candidate[:, None] * observed_design,
                    axis=0,
                )
                - moment
                + ridge * penalty @ candidate
            )

        constraint = LinearConstraint(
            all_design,
            lb=np.full(
                len(all_design), power_k * (domain_margin - 1.0)
            ),
            ub=np.full(len(all_design), np.inf),
        )
        result = minimize(
            smooth_objective,
            coefficients,
            jac=smooth_gradient,
            constraints=[constraint],
            method="SLSQP",
            options={
                "maxiter": maximum_iterations,
                "ftol": max(tolerance * 0.1, 1e-12),
                "disp": False,
            },
        )
        candidate_base = 1.0 + all_design @ result.x / power_k
        constrained_fallback_success = bool(
            result.success
            and np.min(candidate_base) >= domain_margin - 1e-8
            and np.isfinite(result.fun)
        )
        if constrained_fallback_success:
            coefficients = np.asarray(result.x, dtype=float)
            converged = True
            line_search_failed = False
        else:
            line_search_failed = True
        iterations += int(result.nit)
        optimizer_message = str(result.message)

    observed_base = 1.0 + observed_design @ coefficients / power_k
    all_base = 1.0 + all_design @ coefficients / power_k
    alpha = np.power(
        np.maximum(observed_base, domain_margin), 1.0 / omega
    )
    gradient = (
        np.mean(alpha[:, None] * observed_design, axis=0)
        - moment
        + ridge * penalty @ coefficients
    )
    hessian_weights = (
        np.power(
            np.maximum(observed_base, domain_margin),
            1.0 / omega - 1.0,
        )
        / (omega + 1.0)
    )
    hessian = (
        observed_design.T @ (hessian_weights[:, None] * observed_design)
        / len(observed_design)
        + ridge * penalty
    )
    gradient_error = float(np.max(np.abs(gradient)))
    converged = bool(converged or gradient_error <= tolerance)
    model = PowerRieszStageModel(
        basis, coefficients, omega, domain_margin
    )
    diagnostics = {
        "loss": "bp",
        "omega": float(omega),
        "power_k": float(power_k),
        "ridge": float(ridge),
        "basis_dimension": int(observed_design.shape[1]),
        "training_objective": _objective(
            observed_design,
            all_design,
            moment,
            coefficients,
            ridge,
            penalty,
            omega,
            domain_margin,
        ),
        "training_gradient_error": gradient_error,
        "training_unregularized_moment_maximum": float(
            np.max(
                np.abs(
                    np.mean(alpha[:, None] * observed_design, axis=0) - moment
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
        "constrained_fallback_used": constrained_fallback_used,
        "constrained_fallback_success": constrained_fallback_success,
        "optimizer_message": optimizer_message,
        "training_linear_clip_fraction": 0.0,
        "training_domain_minimum": float(np.min(all_base)),
        "training_domain_violation_fraction": float(
            np.mean(all_base < domain_margin - 1e-8)
        ),
    }
    return model, diagnostics, alpha


def crossfit_recursive_bp_riesz(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    degree: int,
    ridge_constant: float,
    omega: float,
    optimization: dict[str, Any],
) -> tuple[dict[float, np.ndarray], pd.DataFrame]:
    """Estimate domain-constrained BP recursive representers."""
    validate_feature_map(feature_map)
    if ridge_constant < 0.0:
        raise ValueError("ridge_constant must be nonnegative")
    if omega <= 0.0:
        raise ValueError("omega must be positive")
    assignments = np.asarray(assignments)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid assignments")
    output = {
        float(delta): np.full((len(data), 3), np.nan, dtype=float)
        for delta in q_matrices
    }
    rows: list[dict[str, Any]] = []
    domain_margin = float(optimization["bp_domain_margin"])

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
                model, diagnostics, fitted_train = _fit_bp_stage(
                    observed_train,
                    zero_train,
                    one_train,
                    names,
                    q_matrices[delta][train, stage],
                    previous_train,
                    degree,
                    ridge,
                    omega,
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
                observed_base = model.domain_base(observed_valid)
                zero_base = model.domain_base(zero_valid)
                one_base = model.domain_base(one_valid)
                domain_violation = (
                    (observed_base < domain_margin - 1e-10)
                    | (zero_base < domain_margin - 1e-10)
                    | (one_base < domain_margin - 1e-10)
                )
                prediction_valid = model.predict(observed_valid)
                output[float(delta)][valid, stage] = prediction_valid

                observed_design = model.design(observed_valid)
                zero_design = model.design(zero_valid)
                one_design = model.design(one_valid)
                q_valid = q_matrices[delta][valid, stage]
                policy_design = (
                    (1.0 - q_valid[:, None]) * zero_design
                    + q_valid[:, None] * one_design
                )
                heldout_moment = np.mean(
                    prediction_valid[:, None] * observed_design
                    - previous_valid[:, None] * policy_design,
                    axis=0,
                )
                eta_zero = model.linear_predictor(zero_valid)
                eta_one = model.linear_predictor(one_valid)
                eta_policy = (1.0 - q_valid) * eta_zero + q_valid * eta_one
                heldout_objective = float(
                    np.mean(
                        np.power(
                            np.maximum(observed_base, domain_margin),
                            model.power_k,
                        )
                    )
                    - np.mean(previous_valid * eta_policy)
                )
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
                        "heldout_linear_clip_fraction": 0.0,
                        "heldout_domain_minimum": float(
                            min(
                                np.min(observed_base),
                                np.min(zero_base),
                                np.min(one_base),
                            )
                        ),
                        "heldout_domain_violation_fraction": float(
                            np.mean(domain_violation)
                        ),
                        "heldout_domain_brake_fraction": float(
                            np.mean(observed_base < domain_margin - 1e-10)
                        ),
                        **diagnostics,
                    }
                )
                previous_train = fitted_train
                previous_valid = prediction_valid

    for delta, values in output.items():
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise FloatingPointError(
                f"nonfinite BP recursive Riesz prediction at delta={delta}"
            )
        if np.any(values <= 0.0):
            raise FloatingPointError(
                f"nonpositive BP recursive Riesz prediction at delta={delta}"
            )
    return output, pd.DataFrame(rows)
