"""Target-aware, safe-core nuisance utilities for V3 Stage 2.

The module contains no Monte Carlo truth access.  Candidate fitting, diagnostics,
and selection use only history-valid trajectory data and fixed intervention
probabilities supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.estimation.incremental_longitudinal import effective_sample_size
from src.roles.dynamic_role_learner import stage_candidates, treatment_history


EPSILON = 1e-10


def expit_stable(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    output = np.empty_like(value)
    positive = value >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    negative = np.exp(value[~positive])
    output[~positive] = negative / (1.0 + negative)
    return output


def logit_clipped(probability: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=float), bounds[0], bounds[1])
    return np.log(probability / (1.0 - probability))


@dataclass(frozen=True)
class NonlinearBasis:
    raw_names: tuple[str, ...]
    raw_mean: np.ndarray
    raw_scale: np.ndarray
    generated_mean: np.ndarray
    generated_scale: np.ndarray
    keep: np.ndarray
    feature_names_all: tuple[str, ...]
    passthrough: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, keep in zip(self.feature_names_all, self.keep) if keep
        )

    def _generate(self, raw_values: np.ndarray) -> np.ndarray:
        values = (np.asarray(raw_values, dtype=float) - self.raw_mean) / self.raw_scale
        passthrough_set = set(self.passthrough)
        columns: list[np.ndarray] = []
        nonlinear_indices: list[int] = []
        for index, name in enumerate(self.raw_names):
            x = values[:, index]
            columns.append(x)
            if name not in passthrough_set:
                nonlinear_indices.append(index)
                columns.extend(
                    [
                        np.square(x),
                        np.tanh(1.5 * x),
                        (x > 0.0).astype(float),
                        (np.abs(x) > 1.0).astype(float),
                    ]
                )
        for left, right in combinations(nonlinear_indices, 2):
            columns.append(values[:, left] * values[:, right])
        return np.column_stack(columns)

    def transform(self, raw_values: np.ndarray) -> np.ndarray:
        generated = self._generate(raw_values)
        standardized = (generated - self.generated_mean) / self.generated_scale
        return standardized[:, self.keep]


def _basis_feature_names(
    raw_names: list[str], passthrough: set[str]
) -> tuple[str, ...]:
    names: list[str] = []
    nonlinear: list[str] = []
    for name in raw_names:
        names.append(f"{name}::raw")
        if name not in passthrough:
            nonlinear.append(name)
            names.extend(
                [
                    f"{name}::square",
                    f"{name}::tanh",
                    f"{name}::positive",
                    f"{name}::tail",
                ]
            )
    names.extend(f"{left}*{right}" for left, right in combinations(nonlinear, 2))
    return tuple(names)


def fit_nonlinear_basis(
    raw_values: np.ndarray,
    raw_names: list[str],
    passthrough: set[str] | None = None,
) -> NonlinearBasis:
    raw_values = np.asarray(raw_values, dtype=float)
    passthrough = passthrough or set()
    raw_mean = raw_values.mean(axis=0)
    raw_scale = raw_values.std(axis=0)
    raw_scale = np.where(raw_scale > EPSILON, raw_scale, 1.0)
    provisional = NonlinearBasis(
        tuple(raw_names), raw_mean, raw_scale, np.empty(0), np.empty(0),
        np.empty(0, dtype=bool), (), tuple(sorted(passthrough))
    )
    generated = provisional._generate(raw_values)
    generated_mean = generated.mean(axis=0)
    raw_generated_scale = generated.std(axis=0)
    generated_scale = np.where(raw_generated_scale > EPSILON, raw_generated_scale, 1.0)
    standardized = (generated - generated_mean) / generated_scale
    keep = raw_generated_scale > EPSILON
    seen: set[bytes] = set()
    for index in range(standardized.shape[1]):
        if not keep[index]:
            continue
        signature = np.round(standardized[:, index], 12).tobytes()
        if signature in seen:
            keep[index] = False
        else:
            seen.add(signature)
    if not keep.any():
        raise ValueError("nonlinear design has no nonconstant columns")
    return NonlinearBasis(
        tuple(raw_names), raw_mean, raw_scale, generated_mean, generated_scale,
        keep, _basis_feature_names(raw_names, passthrough), tuple(sorted(passthrough))
    )


def validate_feature_map(feature_map: dict[int, list[str]]) -> None:
    if set(feature_map) != {0, 1, 2}:
        raise ValueError("feature map must contain exactly stages 0, 1, and 2")
    for stage, features in feature_map.items():
        allowed = set(stage_candidates()[stage] + treatment_history(stage))
        if len(features) != len(set(features)):
            raise ValueError(f"duplicate feature at stage {stage}")
        if not set(features).issubset(allowed):
            raise ValueError(f"future or unknown feature at stage {stage}")
        if not set(treatment_history(stage)).issubset(features):
            raise ValueError(f"past treatment missing at stage {stage}")


def safe_feature_map_from_records(records: pd.DataFrame) -> dict[int, list[str]]:
    output: dict[int, list[str]] = {}
    for stage in range(3):
        group = records.loc[records["decision_time"].eq(stage)]
        selected = set(
            group.loc[group["adjustment_selected"].astype(bool), "variable"]
        )
        selected.update(treatment_history(stage))
        output[stage] = [
            name
            for name in stage_candidates()[stage] + treatment_history(stage)
            if name in selected
        ]
    validate_feature_map(output)
    return output


def _fit_logistic_ridge(
    x: np.ndarray, y: np.ndarray, c_value: float, seed: int
) -> tuple[LogisticRegression, bool]:
    if c_value <= 0:
        raise ValueError("ridge C must be positive")
    model = LogisticRegression(
        penalty="l2",
        C=float(c_value),
        solver="lbfgs",
        max_iter=2000,
        tol=1e-8,
        random_state=seed,
    )
    model.fit(x, y)
    converged = int(model.n_iter_[0]) < int(model.max_iter)
    return model, converged


def crossfit_stagewise_ridge(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    c_value: float,
    bounds: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    validate_feature_map(feature_map)
    prediction = np.full((len(data), 3), np.nan)
    diagnostics: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        for stage in range(3):
            names = feature_map[stage]
            train_raw = data.iloc[train][names].to_numpy(dtype=float)
            valid_raw = data.iloc[valid][names].to_numpy(dtype=float)
            basis = fit_nonlinear_basis(train_raw, names)
            x_train = basis.transform(train_raw)
            x_valid = basis.transform(valid_raw)
            model, converged = _fit_logistic_ridge(
                x_train,
                data.iloc[train][f"A{stage}"].to_numpy(dtype=int),
                c_value,
                seed + 1000 * fold + 100 * stage,
            )
            prediction[valid, stage] = np.clip(
                model.predict_proba(x_valid)[:, 1], bounds[0], bounds[1]
            )
            diagnostics.append(
                {
                    "fold": fold,
                    "decision_time": stage,
                    "route": "stagewise_ridge",
                    "hyperparameter": c_value,
                    "raw_feature_count": len(names),
                    "expanded_feature_count": x_train.shape[1],
                    "converged": converged,
                    "safe_feature_loss": 0,
                }
            )
    if np.isnan(prediction).any():
        raise AssertionError("missing stagewise-ridge cross-fit prediction")
    return prediction, diagnostics


SEMANTIC_NAMES = (
    "C",
    "S",
    "current_L",
    "lag1_L",
    "lag2_L",
    "current_Z",
    "lag1_Z",
    "lag2_Z",
    "current_K",
    "lag1_K",
    "previous_A",
    "lag2_A",
    "stage_1",
    "stage_2",
)


def semantic_long_matrix(
    data: pd.DataFrame, stage: int, selected_features: list[str]
) -> tuple[np.ndarray, dict[str, str]]:
    """Map every selected literal history feature to one semantic slot."""
    selected = set(selected_features)
    matrix = np.zeros((len(data), len(SEMANTIC_NAMES)), dtype=float)
    slot_index = {name: index for index, name in enumerate(SEMANTIC_NAMES)}
    mapping: dict[str, str] = {}

    for baseline in ("C", "S"):
        if baseline in selected:
            matrix[:, slot_index[baseline]] = data[baseline].to_numpy(dtype=float)
            mapping[baseline] = baseline
    for prefix in ("L", "Z", "K"):
        minimum = 1 if prefix == "K" else 0
        for observed_time in range(minimum, stage + 1):
            literal = f"{prefix}{observed_time}"
            if literal not in selected:
                continue
            lag = stage - observed_time
            slot = f"current_{prefix}" if lag == 0 else f"lag{lag}_{prefix}"
            if slot not in slot_index:
                raise AssertionError(f"semantic slot missing for {literal} at {stage}")
            matrix[:, slot_index[slot]] = data[literal].to_numpy(dtype=float)
            mapping[literal] = slot
    for action_time in range(stage):
        literal = f"A{action_time}"
        if literal not in selected:
            continue
        lag = stage - action_time
        slot = "previous_A" if lag == 1 else f"lag{lag}_A"
        if slot not in slot_index:
            raise AssertionError(f"semantic slot missing for {literal} at {stage}")
        matrix[:, slot_index[slot]] = data[literal].to_numpy(dtype=float)
        mapping[literal] = slot
    matrix[:, slot_index["stage_1"]] = float(stage == 1)
    matrix[:, slot_index["stage_2"]] = float(stage == 2)
    if set(mapping) != selected:
        missing = sorted(selected.difference(mapping))
        raise AssertionError(f"safe feature lost during semantic mapping: {missing}")
    return matrix, mapping


def crossfit_temporal_pool_ridge(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    c_value: float,
    bounds: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    validate_feature_map(feature_map)
    prediction = np.full((len(data), 3), np.nan)
    diagnostics: list[dict[str, Any]] = []
    passthrough = {"stage_1", "stage_2"}
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        train_parts: list[np.ndarray] = []
        response_parts: list[np.ndarray] = []
        valid_parts: dict[int, np.ndarray] = {}
        mapped = 0
        for stage in range(3):
            train_matrix, train_mapping = semantic_long_matrix(
                data.iloc[train], stage, feature_map[stage]
            )
            valid_matrix, valid_mapping = semantic_long_matrix(
                data.iloc[valid], stage, feature_map[stage]
            )
            if train_mapping != valid_mapping:
                raise AssertionError("train/validation semantic maps differ")
            mapped += len(train_mapping)
            train_parts.append(train_matrix)
            valid_parts[stage] = valid_matrix
            response_parts.append(
                data.iloc[train][f"A{stage}"].to_numpy(dtype=int)
            )
        stacked = np.vstack(train_parts)
        response = np.concatenate(response_parts)
        basis = fit_nonlinear_basis(
            stacked, list(SEMANTIC_NAMES), passthrough=passthrough
        )
        model, converged = _fit_logistic_ridge(
            basis.transform(stacked), response, c_value,
            seed + 1000 * fold,
        )
        for stage in range(3):
            prediction[valid, stage] = np.clip(
                model.predict_proba(basis.transform(valid_parts[stage]))[:, 1],
                bounds[0], bounds[1],
            )
        diagnostics.append(
            {
                "fold": fold,
                "decision_time": -1,
                "route": "temporal_pool_ridge",
                "hyperparameter": c_value,
                "raw_feature_count": len(SEMANTIC_NAMES),
                "expanded_feature_count": len(basis.feature_names),
                "converged": converged,
                "safe_feature_loss": 0,
                "mapped_safe_features": mapped,
            }
        )
    if np.isnan(prediction).any():
        raise AssertionError("missing temporal-pool cross-fit prediction")
    return prediction, diagnostics


def _standardized_raw(
    train: pd.DataFrame, valid: pd.DataFrame, names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    train_values = train[names].to_numpy(dtype=float)
    valid_values = valid[names].to_numpy(dtype=float)
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale = np.where(scale > EPSILON, scale, 1.0)
    return (train_values - mean) / scale, (valid_values - mean) / scale


def _balance_objective(
    coefficients: np.ndarray,
    design: np.ndarray,
    outcome: np.ndarray,
    balance_design: np.ndarray,
    q_values: list[np.ndarray],
    previous_weights: list[np.ndarray],
    ridge: float,
    gamma: float,
    dispersion: float,
) -> tuple[float, np.ndarray]:
    eta = design @ coefficients
    propensity = np.clip(expit_stable(eta), 1e-6, 1 - 1e-6)
    n = len(outcome)
    nll = float(np.mean(np.logaddexp(0.0, eta) - outcome * eta))
    gradient = design.T @ (propensity - outcome) / n
    penalty_vector = coefficients.copy()
    penalty_vector[0] = 0.0
    objective = nll + 0.5 * ridge * float(penalty_vector @ penalty_vector)
    gradient = gradient + ridge * penalty_vector
    balance_objective = 0.0
    balance_gradient = np.zeros_like(gradient)

    for q, previous in zip(q_values, previous_weights):
        q_observed = np.where(outcome == 1, q, 1.0 - q)
        g_observed = np.where(outcome == 1, propensity, 1.0 - propensity)
        weight = previous * q_observed / g_observed
        residual_design = (outcome - q)[:, None] * balance_design
        moment = np.mean(weight[:, None] * residual_design, axis=0)
        derivative_weight = weight * (propensity - outcome)
        moment_jacobian = (
            residual_design.T @ (derivative_weight[:, None] * design) / n
        )
        balance_objective += gamma * float(moment @ moment)
        balance_gradient += 2.0 * gamma * (moment_jacobian.T @ moment)
        second_moment = float(np.mean(np.square(weight)))
        balance_objective += dispersion * second_moment
        balance_gradient += dispersion * (
            design.T @ (2.0 * np.square(weight) * (propensity - outcome)) / n
        )
    divisor = max(len(q_values), 1)
    return (
        objective + balance_objective / divisor,
        gradient + balance_gradient / divisor,
    )


def crossfit_direct_balance(
    data: pd.DataFrame,
    feature_map: dict[int, list[str]],
    assignments: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    ridge: float,
    gamma: float,
    dispersion: float,
    bounds: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    validate_feature_map(feature_map)
    deltas = sorted(q_matrices)
    prediction = np.full((len(data), 3), np.nan)
    diagnostics: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        previous_train = [np.ones(len(train)) for _ in deltas]
        for stage in range(3):
            names = feature_map[stage]
            train_raw = data.iloc[train][names].to_numpy(dtype=float)
            valid_raw = data.iloc[valid][names].to_numpy(dtype=float)
            basis = fit_nonlinear_basis(train_raw, names)
            x_train = basis.transform(train_raw)
            x_valid = basis.transform(valid_raw)
            design_train = np.column_stack([np.ones(len(train)), x_train])
            design_valid = np.column_stack([np.ones(len(valid)), x_valid])
            balance_train, _ = _standardized_raw(
                data.iloc[train], data.iloc[valid], names
            )
            outcome = data.iloc[train][f"A{stage}"].to_numpy(dtype=float)
            initial_model, _ = _fit_logistic_ridge(
                x_train, outcome.astype(int), max(1.0 / ridge, 1e-3),
                seed + 100000 + 1000 * fold + 100 * stage,
            )
            initial = np.concatenate(
                [initial_model.intercept_, initial_model.coef_.ravel()]
            )
            objective = lambda value: _balance_objective(
                value,
                design_train,
                outcome,
                balance_train,
                [q_matrices[delta][train, stage] for delta in deltas],
                previous_train,
                ridge,
                gamma,
                dispersion,
            )
            fitted = minimize(
                objective,
                initial,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7},
            )
            train_probability = np.clip(
                expit_stable(design_train @ fitted.x), bounds[0], bounds[1]
            )
            prediction[valid, stage] = np.clip(
                expit_stable(design_valid @ fitted.x), bounds[0], bounds[1]
            )
            for delta_index, delta in enumerate(deltas):
                action = outcome.astype(int)
                q = q_matrices[delta][train, stage]
                ratio = np.where(
                    action == 1,
                    q / train_probability,
                    (1.0 - q) / (1.0 - train_probability),
                )
                previous_train[delta_index] *= ratio
            diagnostics.append(
                {
                    "fold": fold,
                    "decision_time": stage,
                    "route": "direct_balance",
                    "hyperparameter": f"{ridge}|{gamma}|{dispersion}",
                    "raw_feature_count": len(names),
                    "expanded_feature_count": x_train.shape[1],
                    "converged": bool(fitted.success),
                    "optimizer_status": int(fitted.status),
                    "optimizer_iterations": int(fitted.nit),
                    "objective": float(fitted.fun),
                    "safe_feature_loss": 0,
                }
            )
    if np.isnan(prediction).any():
        raise AssertionError("missing direct-balance cross-fit prediction")
    return prediction, diagnostics


def logit_hybrid(
    left: np.ndarray,
    right: np.ndarray,
    left_weight: float,
    bounds: tuple[float, float],
) -> np.ndarray:
    if not 0.0 <= left_weight <= 1.0:
        raise ValueError("hybrid weight must be in [0, 1]")
    linear = left_weight * logit_clipped(left, bounds)
    linear += (1.0 - left_weight) * logit_clipped(right, bounds)
    return np.clip(expit_stable(linear), bounds[0], bounds[1])


def propensity_diagnostics(
    data: pd.DataFrame, propensity: np.ndarray
) -> dict[str, float]:
    values: dict[str, float] = {}
    for stage in range(3):
        action = data[f"A{stage}"].to_numpy(dtype=int)
        probability = np.clip(propensity[:, stage], 1e-12, 1 - 1e-12)
        values[f"log_loss_t{stage}"] = float(
            log_loss(action, probability, labels=[0, 1])
        )
        values[f"calibration_t{stage}"] = float(probability.mean() - action.mean())
    return values


def evaluate_target_risk(
    data: pd.DataFrame,
    propensity: np.ndarray,
    q_matrices: dict[float, np.ndarray],
    q_components: dict[float, dict[str, np.ndarray]],
    safe_map: dict[int, list[str]],
    outcome_relevance: dict[int, dict[str, float]],
) -> dict[str, float]:
    """Evaluate a nuisance candidate without consulting causal truth."""
    validate_feature_map(safe_map)
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    y = data["Y"].to_numpy(dtype=float)
    deltas = sorted(q_matrices)
    contributions: dict[float, np.ndarray] = {}
    worst_moment = 0.0
    bias_by_delta: dict[float, float] = {}
    p99_values: list[float] = []
    maximum_values: list[float] = []
    ess_values: list[float] = []

    for delta in deltas:
        q = q_matrices[delta]
        ratio = np.where(
            actions == 1,
            q / propensity,
            (1.0 - q) / (1.0 - propensity),
        )
        cumulative = np.cumprod(ratio, axis=1)
        terminal = cumulative[:, -1]
        p99_values.append(float(np.quantile(terminal, 0.99)))
        maximum_values.append(float(np.max(terminal)))
        ess_values.append(float(effective_sample_size(terminal) / len(terminal)))
        pseudo = y.copy()
        for stage in reversed(range(3)):
            pseudo = q_components[delta]["integrated"][:, stage] + ratio[:, stage] * (
                pseudo - q_components[delta]["qobs"][:, stage]
            )
        contributions[delta] = pseudo

        stage_bias: list[float] = []
        for stage in range(3):
            moment_values: list[float] = []
            weighted_values: list[float] = []
            denominator = max(
                float(np.mean(cumulative[:, stage] * q[:, stage] * (1.0 - q[:, stage]))),
                1e-6,
            )
            for name in safe_map[stage]:
                if name.startswith("A"):
                    continue
                raw = data[name].to_numpy(dtype=float)
                scale = float(raw.std())
                if scale <= EPSILON:
                    continue
                standardized = (raw - raw.mean()) / scale
                moment = abs(
                    float(
                        np.mean(
                            cumulative[:, stage]
                            * (actions[:, stage] - q[:, stage])
                            * standardized
                        )
                        / denominator
                    )
                )
                moment_values.append(moment)
                relevance = float(outcome_relevance.get(stage, {}).get(name, 0.0))
                weighted_values.append(moment * relevance)
            if moment_values:
                worst_moment = max(worst_moment, max(moment_values))
                stage_bias.append(float(np.mean(weighted_values)))
        bias_by_delta[delta] = float(np.mean(stage_bias)) if stage_bias else 0.0

    low, high = min(deltas), max(deltas)
    contrast = contributions[high] - contributions[low]
    bias_proxy = bias_by_delta[high] + bias_by_delta[low]
    result = {
        "if_variance": float(np.var(contrast, ddof=1)),
        "if_variance_over_n": float(np.var(contrast, ddof=1) / len(contrast)),
        "worst_safe_target_moment": worst_moment,
        "outcome_weighted_bias_proxy": bias_proxy,
        "maximum_terminal_p99": max(p99_values),
        "maximum_terminal_weight": max(maximum_values),
        "minimum_terminal_ess_fraction": min(ess_values),
        "estimated_contrast": float(np.mean(contrast)),
        "nonfinite": float(
            not np.isfinite(contrast).all()
            or not all(np.isfinite(value) for value in p99_values + maximum_values)
        ),
    }
    result.update(propensity_diagnostics(data, propensity))
    return result


def candidate_is_eligible(
    candidate: dict[str, float],
    reference: dict[str, float],
    config: dict[str, float],
    implementation_valid: bool,
) -> tuple[bool, str]:
    if not implementation_valid or bool(candidate["nonfinite"]):
        return False, "implementation_or_nonfinite"
    moment_limit = reference["worst_safe_target_moment"] * (
        1.0 + config["maximum_relative_safe_moment_increase"]
    ) + config["minimum_absolute_safe_moment_margin"]
    if candidate["worst_safe_target_moment"] > moment_limit:
        return False, "safe_target_moment"
    bias_limit = reference["outcome_weighted_bias_proxy"] * (
        1.0 + config["maximum_relative_bias_proxy_increase"]
    ) + config["minimum_absolute_bias_proxy_margin"]
    if candidate["outcome_weighted_bias_proxy"] > bias_limit:
        return False, "bias_proxy"
    p99_limit = max(
        reference["maximum_terminal_p99"]
        * (1.0 + config["maximum_relative_p99_increase"]),
        config["absolute_p99_ceiling"],
    )
    if candidate["maximum_terminal_p99"] > p99_limit:
        return False, "p99_weight"
    maximum_limit = max(
        reference["maximum_terminal_weight"]
        * (1.0 + config["maximum_relative_max_weight_increase"]),
        config["absolute_max_weight_ceiling"],
    )
    if candidate["maximum_terminal_weight"] > maximum_limit:
        return False, "maximum_weight"
    return True, "eligible"


def select_lowest_target_risk(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [row for row in rows if bool(row["eligible"])]
    if not eligible:
        return None
    route_order = {"A": 0, "B": 1, "C": 2, "D": 3}
    return min(
        eligible,
        key=lambda row: (
            float(row["if_variance"]),
            float(row["outcome_weighted_bias_proxy"]),
            -float(row["minimum_terminal_ess_fraction"]),
            route_order.get(str(row["route"]), 99),
            str(row["candidate_id"]),
        ),
    )
