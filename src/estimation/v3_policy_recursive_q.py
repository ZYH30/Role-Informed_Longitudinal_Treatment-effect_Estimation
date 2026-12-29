"""Honest policy-recursive Q and residualized difference-of-Q learners.

The routines in this module are finite-horizon, history-only estimators for the
Stage-2j known-graph pilot.  They never read Monte Carlo truth.  Outer folds
protect evaluation rows and inner folds construct out-of-fold Bellman targets
inside each outer-training block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV

from src.estimation.v3_safe_targeting import (
    _fit_q_backend,
    intervention_matrices,
)
from src.estimation.v3_targeted_nuisance import (
    NonlinearBasis,
    fit_nonlinear_basis,
    validate_feature_map,
)


COMPONENT_NAMES = ("integrated", "qobs", "q0", "q1", "q_squared_error")


def deterministic_fold_assignments(n: int, folds: int, seed: int) -> np.ndarray:
    """Return balanced deterministic fold labels without external state."""
    if n < folds or folds < 2:
        raise ValueError("inner folds require n >= folds >= 2")
    rng = np.random.default_rng(int(seed) % (2**32))
    order = rng.permutation(n)
    labels = np.empty(n, dtype=int)
    labels[order] = np.arange(n, dtype=int) % int(folds)
    return labels


def _empty_components(
    n: int, deltas: list[float]
) -> dict[float, dict[str, np.ndarray]]:
    return {
        float(delta): {
            name: np.full((n, 3), np.nan, dtype=float)
            for name in COMPONENT_NAMES
        }
        for delta in deltas
    }


def _bounded_pair(
    q0: np.ndarray, q1: np.ndarray, bounds: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, float]:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    clipped = np.mean(
        (q0 < bounds[0])
        | (q0 > bounds[1])
        | (q1 < bounds[0])
        | (q1 > bounds[1])
    )
    return (
        np.clip(q0, bounds[0], bounds[1]),
        np.clip(q1, bounds[0], bounds[1]),
        float(clipped),
    )


def _validate_components(
    output: dict[float, dict[str, np.ndarray]],
    bounds: tuple[float, float],
) -> None:
    for delta, components in output.items():
        for name, values in components.items():
            if not np.isfinite(values).all():
                raise AssertionError(f"missing/nonfinite Q component {delta}/{name}")
            if name != "q_squared_error" and (
                float(values.min()) < bounds[0] - 1e-12
                or float(values.max()) > bounds[1] + 1e-12
            ):
                raise FloatingPointError(f"Q component outside bounds {delta}/{name}")


def crossfit_honest_fqe(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float],
    backend: str,
    backend_config: dict[str, Any],
    inner_folds: int,
    seed: int,
) -> tuple[dict[float, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Outer-cross-fit Q with inner-OOF Bellman pseudo-target recursion."""
    validate_feature_map(feature_map)
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid outer fold assignments")
    bounds = tuple(map(float, backend_config.get("q_bounds", [0.0, 1.0])))
    if not 0.0 <= bounds[0] < bounds[1] <= 1.0:
        raise ValueError("Q bounds must lie in [0,1]")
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
                train_frame = data.iloc[train][features]
                valid_frame = data.iloc[valid][features]
                action_train = data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
                action_valid = data.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
                q0_oof = np.full(len(train), np.nan, dtype=float)
                q1_oof = np.full(len(train), np.nan, dtype=float)
                fold_alphas: list[float] = []
                fold_clip: list[float] = []
                for inner_value in sorted(np.unique(inner_assignment)):
                    inner_fold = int(inner_value)
                    inner_train = np.flatnonzero(inner_assignment != inner_fold)
                    inner_valid = np.flatnonzero(inner_assignment == inner_fold)
                    _, prediction, fit_diagnostic = _fit_q_backend(
                        train_frame.iloc[inner_train],
                        action_train[inner_train],
                        pseudo_train[inner_train],
                        train_frame.iloc[inner_valid],
                        backend,
                        backend_config,
                        seed
                        + 10_000_000 * outer_fold
                        + 100_000 * inner_fold
                        + 1000 * int(round(delta * 10))
                        + stage,
                    )
                    q0, q1, clipped = _bounded_pair(
                        prediction["q0"], prediction["q1"], bounds
                    )
                    q0_oof[inner_valid] = q0
                    q1_oof[inner_valid] = q1
                    fold_clip.append(clipped)
                    if fit_diagnostic["selected_alpha"] is not None:
                        fold_alphas.append(float(fit_diagnostic["selected_alpha"]))
                if np.isnan(q0_oof).any() or np.isnan(q1_oof).any():
                    raise AssertionError("incomplete inner-OOF FQE prediction")

                _, valid_prediction, full_diagnostic = _fit_q_backend(
                    train_frame,
                    action_train,
                    pseudo_train,
                    valid_frame,
                    backend,
                    backend_config,
                    seed
                    + 10_000_000 * outer_fold
                    + 1000 * int(round(delta * 10))
                    + stage,
                )
                q0_valid, q1_valid, valid_clipped = _bounded_pair(
                    valid_prediction["q0"], valid_prediction["q1"], bounds
                )
                qobs_oof = np.where(action_train == 1, q1_oof, q0_oof)
                qobs_valid = np.where(action_valid == 1, q1_valid, q0_valid)
                integrated_oof = (
                    (1.0 - intervention[delta][train, stage]) * q0_oof
                    + intervention[delta][train, stage] * q1_oof
                )
                integrated_valid = (
                    (1.0 - intervention[delta][valid, stage]) * q0_valid
                    + intervention[delta][valid, stage] * q1_valid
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
                        "outer_fold": outer_fold,
                        "delta": delta,
                        "decision_time": stage,
                        "backend": backend,
                        "inner_folds": int(inner_folds),
                        "raw_feature_count": len(features) + 1,
                        "expanded_feature_count": int(
                            full_diagnostic["expanded_feature_count"]
                        ),
                        "selected_alpha": full_diagnostic["selected_alpha"],
                        "mean_inner_selected_alpha": (
                            float(np.mean(fold_alphas)) if fold_alphas else np.nan
                        ),
                        "training_oof_bellman_mse": float(
                            np.mean(np.square(pseudo_train - qobs_oof))
                        ),
                        "validation_bellman_mse": float(
                            np.mean(np.square(pseudo_valid - qobs_valid))
                        ),
                        "training_oof_clipping_fraction": float(np.mean(fold_clip)),
                        "validation_clipping_fraction": valid_clipped,
                        "mean_action_contrast": float(np.mean(q1_valid - q0_valid)),
                        "action_contrast_sd": float(np.std(q1_valid - q0_valid)),
                        "nuisance_converged": True,
                    }
                )
                pseudo_train = integrated_oof
                pseudo_valid = integrated_valid

    _validate_components(output, bounds)
    return output, diagnostics


@dataclass(frozen=True)
class _SemanticRidge:
    basis: NonlinearBasis
    model: RidgeCV

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            self.model.predict(self.basis.transform(frame.to_numpy(dtype=float))),
            dtype=float,
        )


def _fit_semantic_ridge(
    frame: pd.DataFrame, target: np.ndarray, alphas: list[float]
) -> _SemanticRidge:
    basis = fit_nonlinear_basis(frame.to_numpy(dtype=float), frame.columns.tolist())
    model = RidgeCV(alphas=np.asarray(alphas, dtype=float))
    model.fit(basis.transform(frame.to_numpy(dtype=float)), target)
    return _SemanticRidge(basis, model)


@dataclass(frozen=True)
class _PropensityRidge:
    basis: NonlinearBasis
    model: LogisticRegression | None
    constant: float | None
    bounds: tuple[float, float]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            probability = np.full(len(frame), float(self.constant), dtype=float)
        else:
            probability = self.model.predict_proba(
                self.basis.transform(frame.to_numpy(dtype=float))
            )[:, 1]
        return np.clip(probability, self.bounds[0], self.bounds[1])


def _fit_propensity_ridge(
    frame: pd.DataFrame,
    action: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[_PropensityRidge, bool]:
    basis = fit_nonlinear_basis(frame.to_numpy(dtype=float), frame.columns.tolist())
    bounds = tuple(map(float, config["g_bounds"]))
    action = np.asarray(action, dtype=int)
    if len(np.unique(action)) < 2:
        constant = float(np.clip(np.mean(action), bounds[0], bounds[1]))
        return _PropensityRidge(basis, None, constant, bounds), True
    model = LogisticRegression(
        penalty="l2",
        C=float(config["propensity_c"]),
        solver="lbfgs",
        max_iter=int(config["maximum_iterations"]),
        tol=float(config["tolerance"]),
        random_state=int(seed) % (2**32),
    )
    model.fit(basis.transform(frame.to_numpy(dtype=float)), action)
    converged = bool(model.n_iter_[0] < model.max_iter)
    return _PropensityRidge(basis, model, None, bounds), converged


def _modifier_matrix(
    frame: pd.DataFrame,
    representation: str,
    marginal: np.ndarray,
    propensity: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if representation == "linear":
        return frame.to_numpy(dtype=float), tuple(frame.columns)
    if representation == "score":
        marginal = np.asarray(marginal, dtype=float)
        propensity = np.asarray(propensity, dtype=float)
        return (
            np.column_stack([marginal, np.square(marginal), propensity]),
            ("m", "m_squared", "g"),
        )
    raise ValueError(f"unknown DRDQ representation: {representation}")


@dataclass(frozen=True)
class _TauModel:
    modifier_mean: np.ndarray
    modifier_scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, modifiers: np.ndarray) -> np.ndarray:
        modifiers = np.asarray(modifiers, dtype=float)
        standardized = (modifiers - self.modifier_mean) / self.modifier_scale
        design = np.column_stack([np.ones(len(modifiers)), standardized])
        return design @ self.coefficients


def _fit_tau_model(
    modifiers: np.ndarray,
    action_residual: np.ndarray,
    outcome_residual: np.ndarray,
    ridge_constant: float,
) -> tuple[_TauModel, float]:
    modifiers = np.asarray(modifiers, dtype=float)
    mean = modifiers.mean(axis=0)
    scale = modifiers.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    standardized = (modifiers - mean) / scale
    basis = np.column_stack([np.ones(len(modifiers)), standardized])
    design = np.asarray(action_residual, dtype=float)[:, None] * basis
    gram = design.T @ design
    penalty = float(ridge_constant) * np.eye(design.shape[1])
    coefficients = np.linalg.solve(
        gram + penalty, design.T @ np.asarray(outcome_residual, dtype=float)
    )
    normal_error = float(
        np.max(
            np.abs(
                design.T @ (design @ coefficients - outcome_residual)
                + penalty @ coefficients
            )
        )
    )
    return _TauModel(mean, scale, coefficients), normal_error


def _crossfit_drdq_stage(
    train_frame: pd.DataFrame,
    train_action: np.ndarray,
    train_target: np.ndarray,
    valid_frame: pd.DataFrame,
    representation: str,
    config: dict[str, Any],
    inner_assignment: np.ndarray,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Fit one residualized stage and return train-OOF and valid Q pairs."""
    marginal_oof = np.full(len(train_frame), np.nan, dtype=float)
    propensity_oof = np.full(len(train_frame), np.nan, dtype=float)
    nuisance_convergence: list[bool] = []
    selected_alphas: list[float] = []
    for inner_value in sorted(np.unique(inner_assignment)):
        inner_fold = int(inner_value)
        inner_train = np.flatnonzero(inner_assignment != inner_fold)
        inner_valid = np.flatnonzero(inner_assignment == inner_fold)
        marginal_model = _fit_semantic_ridge(
            train_frame.iloc[inner_train],
            train_target[inner_train],
            list(map(float, config["outcome_alphas"])),
        )
        propensity_model, converged = _fit_propensity_ridge(
            train_frame.iloc[inner_train],
            train_action[inner_train],
            config,
            seed + 1000 * inner_fold,
        )
        marginal_oof[inner_valid] = marginal_model.predict(
            train_frame.iloc[inner_valid]
        )
        propensity_oof[inner_valid] = propensity_model.predict(
            train_frame.iloc[inner_valid]
        )
        nuisance_convergence.append(converged)
        selected_alphas.append(float(marginal_model.model.alpha_))
    if np.isnan(marginal_oof).any() or np.isnan(propensity_oof).any():
        raise AssertionError("incomplete DRDQ nuisance cross-fit")

    marginal_full = _fit_semantic_ridge(
        train_frame,
        train_target,
        list(map(float, config["outcome_alphas"])),
    )
    propensity_full, full_converged = _fit_propensity_ridge(
        train_frame, train_action, config, seed + 99_000
    )
    marginal_valid = marginal_full.predict(valid_frame)
    propensity_valid = propensity_full.predict(valid_frame)

    train_modifiers, modifier_names = _modifier_matrix(
        train_frame, representation, marginal_oof, propensity_oof
    )
    valid_modifiers, _ = _modifier_matrix(
        valid_frame, representation, marginal_valid, propensity_valid
    )
    action_residual = train_action - propensity_oof
    outcome_residual = train_target - marginal_oof
    tau_oof = np.full(len(train_frame), np.nan, dtype=float)
    fold_normal_errors: list[float] = []
    for inner_value in sorted(np.unique(inner_assignment)):
        inner_fold = int(inner_value)
        inner_train = np.flatnonzero(inner_assignment != inner_fold)
        inner_valid = np.flatnonzero(inner_assignment == inner_fold)
        tau_model, normal_error = _fit_tau_model(
            train_modifiers[inner_train],
            action_residual[inner_train],
            outcome_residual[inner_train],
            float(config["ridge_constant"]),
        )
        tau_oof[inner_valid] = tau_model.predict(train_modifiers[inner_valid])
        fold_normal_errors.append(normal_error)
    if np.isnan(tau_oof).any():
        raise AssertionError("incomplete DRDQ tau cross-fit")
    tau_model, full_normal_error = _fit_tau_model(
        train_modifiers,
        action_residual,
        outcome_residual,
        float(config["ridge_constant"]),
    )
    tau_valid = tau_model.predict(valid_modifiers)

    bounds = tuple(map(float, config["q_bounds"]))
    train_q0_raw = marginal_oof - propensity_oof * tau_oof
    train_q1_raw = marginal_oof + (1.0 - propensity_oof) * tau_oof
    valid_q0_raw = marginal_valid - propensity_valid * tau_valid
    valid_q1_raw = marginal_valid + (1.0 - propensity_valid) * tau_valid
    train_q0, train_q1, train_clip = _bounded_pair(
        train_q0_raw, train_q1_raw, bounds
    )
    valid_q0, valid_q1, valid_clip = _bounded_pair(
        valid_q0_raw, valid_q1_raw, bounds
    )
    train_qobs = np.where(train_action == 1, train_q1, train_q0)
    diagnostics = {
        "representation": representation,
        "modifier_names": "|".join(modifier_names),
        "modifier_count": len(modifier_names),
        "outcome_selected_alpha": float(marginal_full.model.alpha_),
        "mean_inner_outcome_selected_alpha": float(np.mean(selected_alphas)),
        "nuisance_converged": bool(full_converged and all(nuisance_convergence)),
        "training_oof_bellman_mse": float(
            np.mean(np.square(train_target - train_qobs))
        ),
        "training_oof_marginal_mse": float(
            np.mean(np.square(train_target - marginal_oof))
        ),
        "action_residual_second_moment": float(np.mean(np.square(action_residual))),
        "mean_tau": float(np.mean(tau_valid)),
        "tau_sd": float(np.std(tau_valid)),
        "training_oof_clipping_fraction": train_clip,
        "validation_clipping_fraction": valid_clip,
        "maximum_tau_normal_equation_error": float(
            max([full_normal_error, *fold_normal_errors])
        ),
    }
    return (
        {
            "q0": train_q0,
            "q1": train_q1,
            "qobs": train_qobs,
            "marginal": marginal_oof,
            "propensity": propensity_oof,
            "tau": tau_oof,
        },
        {
            "q0": valid_q0,
            "q1": valid_q1,
            "marginal": marginal_valid,
            "propensity": propensity_valid,
            "tau": tau_valid,
        },
        diagnostics,
    )


def crossfit_dynamic_residualized_q(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float],
    representation: str,
    config: dict[str, Any],
    inner_folds: int,
    seed: int,
) -> tuple[dict[float, dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Outer-cross-fit finite-horizon dynamic residualized difference-of-Q."""
    validate_feature_map(feature_map)
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid outer fold assignments")
    bounds = tuple(map(float, config["q_bounds"]))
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
                train_prediction, valid_prediction, diagnostic = (
                    _crossfit_drdq_stage(
                        data.iloc[train][features],
                        action_train,
                        pseudo_train,
                        data.iloc[valid][features],
                        representation,
                        config,
                        inner_assignment,
                        seed
                        + 10_000_000 * outer_fold
                        + 1000 * int(round(delta * 10))
                        + stage,
                    )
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

    _validate_components(output, bounds)
    return output, diagnostics

