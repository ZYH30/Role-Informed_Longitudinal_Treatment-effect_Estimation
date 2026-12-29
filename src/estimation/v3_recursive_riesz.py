"""Direct recursive Riesz debiasing for fixed stochastic interventions.

This module never accesses Monte Carlo truth.  It implements the empirical
recursive Riesz equation on outer-training folds and predicts representers only
on held-out trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

from src.estimation.v3_targeted_nuisance import EPSILON, validate_feature_map
from src.roles.dynamic_role_learner import stage_candidates, treatment_history


@dataclass(frozen=True)
class PolynomialRieszBasis:
    raw_names: tuple[str, ...]
    raw_mean: np.ndarray
    raw_scale: np.ndarray
    degree: int
    generated_mean: np.ndarray
    generated_scale: np.ndarray
    keep: np.ndarray

    def _generate(self, raw_values: np.ndarray) -> np.ndarray:
        standardized = (
            np.asarray(raw_values, dtype=float) - self.raw_mean
        ) / self.raw_scale
        transformer = PolynomialFeatures(degree=self.degree, include_bias=False)
        return transformer.fit_transform(standardized)

    def transform(self, raw_values: np.ndarray) -> np.ndarray:
        generated = self._generate(raw_values)
        standardized = (generated - self.generated_mean) / self.generated_scale
        return standardized[:, self.keep]

    @property
    def output_dimension(self) -> int:
        return int(self.keep.sum())


@dataclass(frozen=True)
class RieszStageModel:
    basis: PolynomialRieszBasis
    coefficients: np.ndarray
    projection: str
    cap: float

    def _project(self, values: np.ndarray) -> np.ndarray:
        if self.projection == "none":
            return np.asarray(values, dtype=float)
        if self.projection == "positive_sqrt_n":
            return np.clip(np.asarray(values, dtype=float), 0.0, self.cap)
        raise ValueError(f"unknown Riesz projection: {self.projection}")

    def predict(self, raw_values: np.ndarray, projected: bool = True) -> np.ndarray:
        design = np.column_stack(
            [np.ones(len(raw_values)), self.basis.transform(raw_values)]
        )
        values = design @ self.coefficients
        return self._project(values) if projected else values


def fit_polynomial_riesz_basis(
    raw_values: np.ndarray, raw_names: list[str], degree: int
) -> PolynomialRieszBasis:
    if degree not in {1, 2, 3}:
        raise ValueError("Riesz polynomial degree must be 1, 2, or 3")
    raw_values = np.asarray(raw_values, dtype=float)
    raw_mean = raw_values.mean(axis=0)
    raw_scale = raw_values.std(axis=0)
    raw_scale = np.where(raw_scale > EPSILON, raw_scale, 1.0)
    standardized = (raw_values - raw_mean) / raw_scale
    generated = PolynomialFeatures(
        degree=degree, include_bias=False
    ).fit_transform(standardized)
    generated_mean = generated.mean(axis=0)
    raw_generated_scale = generated.std(axis=0)
    generated_scale = np.where(raw_generated_scale > EPSILON, raw_generated_scale, 1.0)
    normalized = (generated - generated_mean) / generated_scale
    keep = raw_generated_scale > EPSILON
    seen: set[bytes] = set()
    for index in range(normalized.shape[1]):
        if not keep[index]:
            continue
        signature = np.round(normalized[:, index], 12).tobytes()
        if signature in seen:
            keep[index] = False
        else:
            seen.add(signature)
    if not keep.any():
        raise ValueError("Riesz basis has no nonconstant feature")
    return PolynomialRieszBasis(
        raw_names=tuple(raw_names),
        raw_mean=raw_mean,
        raw_scale=raw_scale,
        degree=degree,
        generated_mean=generated_mean,
        generated_scale=generated_scale,
        keep=keep,
    )


def role_outcome_representation_feature_map(
    records: pd.DataFrame,
) -> tuple[dict[int, list[str]], pd.DataFrame]:
    """Build an outcome-adapted map without changing the conservative role audit."""
    required = {
        "decision_time",
        "variable",
        "role",
        "future_signal",
        "descendant_signal",
        "nested_risk_status",
        "conditional_score_status",
        "rescue_applied",
    }
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"role records missing fields: {sorted(missing)}")
    if records.duplicated(["decision_time", "variable"]).any():
        raise ValueError("duplicate role records")
    lookup = {
        (int(row.decision_time), str(row.variable)): row
        for row in records.itertuples(index=False)
    }
    output: dict[int, list[str]] = {}
    audit: list[dict[str, Any]] = []
    for stage in range(3):
        selected: set[str] = set()
        for variable in stage_candidates()[stage]:
            row = lookup[(stage, variable)]
            role = str(row.role)
            if role in {"C", "S"}:
                keep = True
                reason = f"role_{role}"
            elif role == "abstain" and bool(row.rescue_applied):
                keep = True
                reason = "protected_nonlinear_rescue"
            elif (
                role == "abstain"
                and str(row.future_signal) == "present"
                and str(row.descendant_signal) == "present"
                and (
                    str(row.nested_risk_status) in {"present", "uncertain"}
                    or str(row.conditional_score_status) == "unsafe"
                )
            ):
                keep = True
                reason = "future_and_risk_supported_abstention"
            else:
                keep = False
                reason = "excluded_from_outcome_representation"
            if keep:
                selected.add(variable)
            audit.append(
                {
                    "decision_time": stage,
                    "variable": variable,
                    "selected": keep,
                    "reason": reason,
                    "source_role": role,
                }
            )
        output[stage] = [
            name for name in stage_candidates()[stage] if name in selected
        ] + treatment_history(stage)
    validate_feature_map(output)
    return output, pd.DataFrame(audit)


def _counterfactual_raw(
    data: pd.DataFrame,
    indices: np.ndarray,
    features: list[str],
    stage: int,
    action: float | None,
) -> np.ndarray:
    raw = data.iloc[indices][features].to_numpy(dtype=float)
    if action is None:
        current = data.iloc[indices][f"A{stage}"].to_numpy(dtype=float)
    else:
        current = np.full(len(indices), float(action))
    return np.column_stack([raw, current])


def _fit_stage(
    observed_raw: np.ndarray,
    raw_zero: np.ndarray,
    raw_one: np.ndarray,
    raw_names: list[str],
    q: np.ndarray,
    alpha_previous: np.ndarray,
    degree: int,
    ridge: float,
    projection: str,
) -> tuple[RieszStageModel, dict[str, float], np.ndarray]:
    basis = fit_polynomial_riesz_basis(observed_raw, raw_names, degree)
    phi_observed = np.column_stack(
        [np.ones(len(observed_raw)), basis.transform(observed_raw)]
    )
    phi_zero = np.column_stack(
        [np.ones(len(raw_zero)), basis.transform(raw_zero)]
    )
    phi_one = np.column_stack(
        [np.ones(len(raw_one)), basis.transform(raw_one)]
    )
    phi_policy = (1.0 - q[:, None]) * phi_zero + q[:, None] * phi_one
    gram = phi_observed.T @ phi_observed / len(observed_raw)
    moment = np.mean(alpha_previous[:, None] * phi_policy, axis=0)
    penalty = np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    system = gram + float(ridge) * penalty
    used_pinv = False
    try:
        coefficients = np.linalg.solve(system, moment)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.pinv(system) @ moment
        used_pinv = True
    cap = float(np.sqrt(len(observed_raw)))
    model = RieszStageModel(basis, coefficients, projection, cap)
    raw_prediction = phi_observed @ coefficients
    prediction = model._project(raw_prediction)
    policy_raw_prediction = phi_policy @ coefficients
    score = np.mean(raw_prediction[:, None] * phi_observed, axis=0)
    unpenalized_target = moment
    normal_residual = score + ridge * (penalty @ coefficients) - unpenalized_target
    diagnostics = {
        "ridge": float(ridge),
        "basis_dimension": int(phi_observed.shape[1]),
        "condition_number": float(np.linalg.cond(system)),
        "used_pinv": bool(used_pinv),
        "training_riesz_loss": float(
            np.mean(np.square(raw_prediction))
            - 2.0 * np.mean(alpha_previous * policy_raw_prediction)
        ),
        "normal_equation_error": float(np.max(np.abs(normal_residual))),
        "raw_negative_fraction": float(np.mean(raw_prediction < 0.0)),
        "projected_negative_fraction": float(np.mean(prediction < 0.0)),
        "raw_maximum_absolute": float(np.max(np.abs(raw_prediction))),
        "projected_maximum_absolute": float(np.max(np.abs(prediction))),
        "projection_cap": cap,
    }
    # The frozen braked candidate changes held-out evaluation only. Propagating
    # its projection through the training recursion would alter subsequent
    # normal equations and cease to be a like-for-like safety brake.
    return model, diagnostics, raw_prediction


def crossfit_recursive_riesz(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    degree: int,
    ridge_constant: float,
    projection: str,
) -> tuple[dict[float, np.ndarray], pd.DataFrame]:
    """Estimate target-specific recursive representers on outer complements."""
    validate_feature_map(feature_map)
    if ridge_constant < 0:
        raise ValueError("ridge_constant must be nonnegative")
    if projection not in {"none", "positive_sqrt_n"}:
        raise ValueError("unsupported projection")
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
        for delta in sorted(q_matrices):
            previous_train = np.ones(len(train), dtype=float)
            previous_valid = np.ones(len(valid), dtype=float)
            for stage in range(3):
                features = feature_map[stage]
                names = [*features, "A_current"]
                observed_train = _counterfactual_raw(
                    data, train, features, stage, None
                )
                zero_train = _counterfactual_raw(data, train, features, stage, 0.0)
                one_train = _counterfactual_raw(data, train, features, stage, 1.0)
                model, diagnostics, fitted_train = _fit_stage(
                    observed_train,
                    zero_train,
                    one_train,
                    names,
                    q_matrices[delta][train, stage],
                    previous_train,
                    degree,
                    ridge,
                    projection,
                )
                observed_valid = _counterfactual_raw(
                    data, valid, features, stage, None
                )
                zero_valid = _counterfactual_raw(data, valid, features, stage, 0.0)
                one_valid = _counterfactual_raw(data, valid, features, stage, 1.0)
                prediction_valid = model.predict(observed_valid)
                phi_observed_valid = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(observed_valid)]
                )
                phi_zero_valid = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(zero_valid)]
                )
                phi_one_valid = np.column_stack(
                    [np.ones(len(valid)), model.basis.transform(one_valid)]
                )
                q_valid = q_matrices[delta][valid, stage]
                phi_policy_valid = (
                    (1.0 - q_valid[:, None]) * phi_zero_valid
                    + q_valid[:, None] * phi_one_valid
                )
                heldout_moment = np.mean(
                    prediction_valid[:, None] * phi_observed_valid
                    - previous_valid[:, None] * phi_policy_valid,
                    axis=0,
                )
                heldout_policy_prediction = (
                    (1.0 - q_valid) * model.predict(zero_valid)
                    + q_valid * model.predict(one_valid)
                )
                heldout_loss = float(
                    np.mean(np.square(prediction_valid))
                    - 2.0
                    * np.mean(previous_valid * heldout_policy_prediction)
                )
                output[float(delta)][valid, stage] = prediction_valid
                rows.append(
                    {
                        "fold": fold,
                        "delta": float(delta),
                        "decision_time": stage,
                        "degree": int(degree),
                        "ridge_constant": float(ridge_constant),
                        "projection": projection,
                        "raw_feature_count": len(names),
                        "heldout_riesz_loss": heldout_loss,
                        "heldout_moment_l2": float(
                            np.sqrt(np.mean(np.square(heldout_moment)))
                        ),
                        "heldout_moment_maximum": float(
                            np.max(np.abs(heldout_moment))
                        ),
                        "heldout_mean": float(np.mean(prediction_valid)),
                        "heldout_sd": float(np.std(prediction_valid)),
                        "heldout_p01": float(np.quantile(prediction_valid, 0.01)),
                        "heldout_p99": float(np.quantile(prediction_valid, 0.99)),
                        "heldout_maximum_absolute": float(
                            np.max(np.abs(prediction_valid))
                        ),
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
                        **diagnostics,
                    }
                )
                previous_train = fitted_train
                previous_valid = prediction_valid
    for delta, values in output.items():
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise FloatingPointError(
                f"nonfinite recursive Riesz prediction at delta={delta}"
            )
    return output, pd.DataFrame(rows)


def recursive_riesz_contribution(
    data: pd.DataFrame,
    q_components: dict[str, np.ndarray],
    representer: np.ndarray,
) -> np.ndarray:
    """Apply a learned recursive representer to sequential Q residuals."""
    representer = np.asarray(representer, dtype=float)
    if representer.shape != (len(data), 3):
        raise ValueError("representer must have shape (n, 3)")
    y = data["Y"].to_numpy(dtype=float)
    next_value = np.column_stack(
        [q_components["integrated"][:, 1], q_components["integrated"][:, 2], y]
    )
    residual = next_value - q_components["qobs"]
    contribution = q_components["integrated"][:, 0] + np.sum(
        representer * residual, axis=1
    )
    if not np.isfinite(contribution).all():
        raise FloatingPointError("nonfinite recursive Riesz contribution")
    return contribution
