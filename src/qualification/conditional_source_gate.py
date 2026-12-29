"""Minimal outcome-blind conditional source qualification for Task 02-v2.1.

The module estimates source-specific observation and measurement functions on a
shared, interpretable polynomial history basis.  Counterfactual source
predictions are compared on target histories.  It intentionally does not use
outcomes, treatment propensities, current measurements as their own predictors,
or any future node.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


FORBIDDEN_GATE_COLUMNS = {"Y", "outcome_probability"}


@dataclass(frozen=True)
class ConditionalGateThresholds:
    gamma_rate: float = 0.06
    gamma_value: float = 0.15
    uncertain_lower_fraction: float = 0.75
    minimum_overlap_fraction: float = 0.80


@dataclass(frozen=True)
class IncrementalPredictabilityThresholds:
    minimum_log_loss_gain: float = 0.001
    failure_z: float = 2.40
    uncertain_z: float = 1.64
    minimum_overlap_fraction: float = 0.80


@dataclass(frozen=True)
class OrthogonalMomentThresholds:
    minimum_rate_effect: float = 0.01
    minimum_value_standardized_effect: float = 0.05
    failure_z: float = 2.40
    uncertain_z: float = 1.64
    uncertain_minimum_effect_fraction: float = 0.50
    minimum_overlap_fraction: float = 0.80


def conditional_history_features(stage: int) -> list[str]:
    """Return information available before the current measurement/action."""
    if stage not in {0, 1, 2}:
        raise ValueError("v2.1 conditional gate supports decision times 0, 1, 2")
    features = ["C", "S"]
    for previous in range(stage):
        features.extend(
            [
                f"A{previous}",
                f"R{previous}",
                f"Lproxy{previous}",
                f"Lage{previous}",
            ]
        )
    return features


def validate_gate_columns(stage: int, features: list[str]) -> None:
    if len(features) != len(set(features)):
        raise AssertionError("duplicate conditional-gate history feature")
    if FORBIDDEN_GATE_COLUMNS.intersection(features):
        raise AssertionError("conditional source gate attempted to use outcome")
    forbidden = {
        f"R{stage}",
        f"M{stage}",
        f"Lproxy{stage}",
        f"Lage{stage}",
        f"A{stage}",
    }
    for future in range(stage + 1, 4):
        forbidden.update(
            {
                f"R{future}",
                f"M{future}",
                f"Lproxy{future}",
                f"Lage{future}",
                f"A{future}",
            }
        )
    overlap = forbidden.intersection(features)
    if overlap:
        raise AssertionError(f"current/future variables in source Gate: {sorted(overlap)}")


class _HistoryBasis:
    def __init__(self, degree: int):
        self.raw_scaler = StandardScaler()
        self.polynomial = PolynomialFeatures(degree=degree, include_bias=False)
        self.basis_scaler = StandardScaler()

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_scaler.fit_transform(frame.to_numpy(dtype=float))
        basis = self.polynomial.fit_transform(raw)
        return self.basis_scaler.fit_transform(basis)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_scaler.transform(frame.to_numpy(dtype=float))
        basis = self.polynomial.transform(raw)
        return self.basis_scaler.transform(basis)


def _source_interaction_design(basis: np.ndarray, source: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=float).reshape(-1, 1)
    if len(source) != len(basis):
        raise ValueError("source indicator and history basis differ in length")
    return np.column_stack([basis, source, basis * source])


def _split_mask(frame: pd.DataFrame, model: dict[str, float | int]) -> np.ndarray:
    modulus = int(model["qualification_train_modulus"])
    remainder = int(model["qualification_train_remainder"])
    if modulus < 2 or not 0 <= remainder < modulus:
        raise ValueError("invalid deterministic qualification split")
    return frame["id"].to_numpy(dtype=np.int64) % modulus == remainder


def _fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    model: dict[str, float | int],
) -> tuple[LogisticRegression, bool]:
    if np.unique(y).size != 2:
        raise ValueError("binary Gate response has fewer than two classes")
    estimator = LogisticRegression(
        C=float(model["logistic_c"]),
        penalty="l2",
        solver="lbfgs",
        max_iter=int(model["max_logistic_iterations"]),
        random_state=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return estimator, converged


def qualify_stage(
    discovery: pd.DataFrame,
    target: pd.DataFrame,
    stage: int,
    model: dict[str, float | int],
) -> dict[str, float | int | bool | str]:
    """Estimate D_R and D_M on held-out target histories for one stage."""
    features = conditional_history_features(stage)
    validate_gate_columns(stage, features)
    required = set(features) | {"id", f"R{stage}", f"M{stage}"}
    for name, frame in (("discovery", discovery), ("target", target)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{name} data missing Gate columns: {missing}")

    discovery_train = _split_mask(discovery, model)
    target_train = _split_mask(target, model)
    target_evaluation = ~target_train
    if not discovery_train.any() or not target_train.any() or not target_evaluation.any():
        raise ValueError("empty conditional Gate split")

    training = pd.concat(
        [
            discovery.loc[discovery_train].assign(_source=0),
            target.loc[target_train].assign(_source=1),
        ],
        ignore_index=True,
    )
    evaluation = target.loc[target_evaluation].copy()
    source_train = training["_source"].to_numpy(dtype=np.int8)
    basis = _HistoryBasis(int(model["polynomial_degree"]))
    train_basis = basis.fit_transform(training[features])
    evaluation_basis = basis.transform(evaluation[features])
    train_design = _source_interaction_design(train_basis, source_train)
    evaluation_source0 = _source_interaction_design(
        evaluation_basis, np.zeros(len(evaluation_basis))
    )
    evaluation_source1 = _source_interaction_design(
        evaluation_basis, np.ones(len(evaluation_basis))
    )

    rate_model, rate_converged = _fit_logistic(
        train_design,
        training[f"R{stage}"].to_numpy(dtype=np.int8),
        model,
    )
    rate0 = rate_model.predict_proba(evaluation_source0)[:, 1]
    rate1 = rate_model.predict_proba(evaluation_source1)[:, 1]
    rate_score = float(np.mean(np.abs(rate1 - rate0)))

    observed_train = training[f"R{stage}"].eq(1) & training[f"M{stage}"].notna()
    observed_counts = training.loc[observed_train].groupby("_source").size().to_dict()
    minimum_observed = int(model["minimum_observed_training_rows_per_source_time"])
    if any(int(observed_counts.get(source, 0)) < minimum_observed for source in (0, 1)):
        raise ValueError("insufficient observed measurement rows for conditional value model")
    value_model = Ridge(alpha=float(model["ridge_alpha"]))
    value_model.fit(
        train_design[observed_train.to_numpy()],
        training.loc[observed_train, f"M{stage}"].to_numpy(dtype=float),
    )
    train_prediction = value_model.predict(train_design[observed_train.to_numpy()])
    residual = (
        training.loc[observed_train, f"M{stage}"].to_numpy(dtype=float)
        - train_prediction
    )
    residual_sd = max(
        float(np.std(residual, ddof=1)),
        float(model["minimum_measurement_residual_sd"]),
    )
    observed_evaluation = evaluation[f"R{stage}"].eq(1).to_numpy()
    if int(observed_evaluation.sum()) < minimum_observed:
        raise ValueError("insufficient target evaluation measurements")
    value0 = value_model.predict(evaluation_source0[observed_evaluation])
    value1 = value_model.predict(evaluation_source1[observed_evaluation])
    value_score = float(np.mean(np.abs(value1 - value0)) / residual_sd)

    overlap_model, overlap_converged = _fit_logistic(
        train_basis,
        source_train,
        model,
    )
    target_source_probability = overlap_model.predict_proba(evaluation_basis)[:, 1]
    overlap = (
        (target_source_probability >= float(model["overlap_lower"]))
        & (target_source_probability <= float(model["overlap_upper"]))
    )
    overlap_fraction = float(overlap.mean())

    return {
        "state_time": stage,
        "history_features": "|".join(features),
        "history_feature_count": len(features),
        "discovery_train_n": int(discovery_train.sum()),
        "target_train_n": int(target_train.sum()),
        "target_evaluation_n": int(target_evaluation.sum()),
        "discovery_observed_train_n": int(observed_counts.get(0, 0)),
        "target_observed_train_n": int(observed_counts.get(1, 0)),
        "target_observed_evaluation_n": int(observed_evaluation.sum()),
        "conditional_rate_shift_score": rate_score,
        "conditional_value_shift_score": value_score,
        "measurement_residual_sd": residual_sd,
        "target_history_overlap_fraction": overlap_fraction,
        "rate_model_converged": rate_converged,
        "overlap_model_converged": overlap_converged,
    }


def classify_conditional_gate(
    stage_results: pd.DataFrame,
    thresholds: ConditionalGateThresholds,
) -> dict[str, float | bool | str]:
    if set(stage_results["state_time"]) != {0, 1, 2} or len(stage_results) != 3:
        raise AssertionError("conditional Gate requires exactly three unique decision times")
    max_rate = float(stage_results["conditional_rate_shift_score"].max())
    max_value = float(stage_results["conditional_value_shift_score"].max())
    min_overlap = float(stage_results["target_history_overlap_fraction"].min())
    rate_fail = max_rate >= thresholds.gamma_rate
    value_fail = max_value >= thresholds.gamma_value
    rate_uncertain = max_rate >= thresholds.uncertain_lower_fraction * thresholds.gamma_rate
    value_uncertain = max_value >= thresholds.uncertain_lower_fraction * thresholds.gamma_value
    overlap_uncertain = min_overlap < thresholds.minimum_overlap_fraction
    if rate_fail or value_fail:
        state = "FAIL"
    elif rate_uncertain or value_uncertain or overlap_uncertain:
        state = "UNCERTAIN"
    else:
        state = "PASS"
    reasons: list[str] = []
    if rate_fail:
        reasons.append("conditional_rate_shift")
    if value_fail:
        reasons.append("conditional_value_shift")
    if state == "UNCERTAIN" and rate_uncertain:
        reasons.append("conditional_rate_gray_zone")
    if state == "UNCERTAIN" and value_uncertain:
        reasons.append("conditional_value_gray_zone")
    if overlap_uncertain:
        reasons.append("target_history_overlap_insufficient")
    if not reasons:
        reasons.append("conditional_interface_qualified")
    action = {
        "PASS": "transport",
        "UNCERTAIN": "ensemble_or_partial_refit",
        "FAIL": "target_local_refit_or_stop_if_unsupported",
    }[state]
    return {
        "gate_state": state,
        "gate_reason": "|".join(reasons),
        "source_action": action,
        "rate_branch_failed": rate_fail,
        "value_branch_failed": value_fail,
        "maximum_conditional_rate_shift_score": max_rate,
        "maximum_conditional_value_shift_score": max_value,
        "minimum_target_history_overlap_fraction": min_overlap,
    }


def _binary_log_loss_vector(y: np.ndarray, probability: np.ndarray, clip: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    probability = np.clip(np.asarray(probability, dtype=float), clip, 1.0 - clip)
    return -(y * np.log(probability) + (1.0 - y) * np.log(1.0 - probability))


def _source_frame(discovery: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [discovery.assign(_source=0), target.assign(_source=1)],
        ignore_index=True,
    )


def _paired_gain_summary(difference: np.ndarray) -> tuple[float, float, float]:
    difference = np.asarray(difference, dtype=float)
    if len(difference) < 2 or not np.isfinite(difference).all():
        raise ValueError("invalid paired out-of-fold loss differences")
    gain = float(difference.mean())
    standard_error = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    if standard_error == 0.0:
        z_value = np.inf if gain > 0 else (-np.inf if gain < 0 else 0.0)
    else:
        z_value = gain / standard_error
    return gain, standard_error, float(z_value)


def _oof_incremental_source_predictability(
    frame: pd.DataFrame,
    base_features: list[str],
    augmented_features: list[str],
    model: dict[str, float | int],
) -> dict[str, float | int | bool]:
    """Compare nested source classifiers using strictly out-of-fold losses."""
    folds = int(model["crossfit_folds"])
    if folds != 2:
        raise ValueError("v2.2 protocol freezes two patient-level folds")
    required = set(base_features) | set(augmented_features) | {"id", "_source"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"source-predictability frame missing columns: {missing}")
    minimum_rows = int(model["minimum_rows_per_source_fold"])
    clip = float(model["probability_clip"])
    differences: list[np.ndarray] = []
    overlap_values: list[np.ndarray] = []
    convergence: list[bool] = []
    evaluation_rows = 0
    for fold in range(folds):
        evaluation = frame["id"].to_numpy(dtype=np.int64) % folds == fold
        training = ~evaluation
        for source in (0, 1):
            if int((training & frame["_source"].eq(source).to_numpy()).sum()) < minimum_rows:
                raise ValueError("insufficient source-specific training rows")
            if int((evaluation & frame["_source"].eq(source).to_numpy()).sum()) < minimum_rows:
                raise ValueError("insufficient source-specific evaluation rows")
        train = frame.loc[training]
        evaluate = frame.loc[evaluation]
        y_train = train["_source"].to_numpy(dtype=np.int8)
        y_evaluate = evaluate["_source"].to_numpy(dtype=np.int8)

        base_basis = _HistoryBasis(int(model["polynomial_degree"]))
        x_base_train = base_basis.fit_transform(train[base_features])
        x_base_evaluate = base_basis.transform(evaluate[base_features])
        augmented_basis = _HistoryBasis(int(model["polynomial_degree"]))
        x_augmented_train = augmented_basis.fit_transform(train[augmented_features])
        x_augmented_evaluate = augmented_basis.transform(evaluate[augmented_features])
        base_model, base_converged = _fit_logistic(x_base_train, y_train, model)
        augmented_model, augmented_converged = _fit_logistic(
            x_augmented_train, y_train, model
        )
        convergence.extend([base_converged, augmented_converged])
        base_probability = base_model.predict_proba(x_base_evaluate)[:, 1]
        augmented_probability = augmented_model.predict_proba(x_augmented_evaluate)[:, 1]
        difference = _binary_log_loss_vector(
            y_evaluate, base_probability, clip
        ) - _binary_log_loss_vector(y_evaluate, augmented_probability, clip)
        differences.append(difference)
        target = y_evaluate == 1
        overlap_values.append(base_probability[target])
        evaluation_rows += len(evaluate)
    all_differences = np.concatenate(differences)
    all_overlap = np.concatenate(overlap_values)
    gain, standard_error, z_value = _paired_gain_summary(all_differences)
    overlap = (
        (all_overlap >= float(model["overlap_lower"]))
        & (all_overlap <= float(model["overlap_upper"]))
    )
    return {
        "log_loss_gain": gain,
        "log_loss_gain_se": standard_error,
        "log_loss_gain_z": z_value,
        "target_history_overlap_fraction": float(overlap.mean()),
        "oof_evaluation_rows": evaluation_rows,
        "all_models_converged": all(convergence),
    }


def incremental_source_predictability_stage(
    discovery: pd.DataFrame,
    target: pd.DataFrame,
    stage: int,
    model: dict[str, float | int],
) -> dict[str, float | int | bool | str]:
    """Compute rate/value incremental source predictability for one decision time."""
    history = conditional_history_features(stage)
    validate_gate_columns(stage, history)
    required = set(history) | {"id", f"R{stage}", f"M{stage}"}
    for name, data in (("discovery", discovery), ("target", target)):
        missing = sorted(required.difference(data.columns))
        if missing:
            raise ValueError(f"{name} data missing v2.2 Gate columns: {missing}")
    frame = _source_frame(discovery, target)
    rate = _oof_incremental_source_predictability(
        frame,
        history,
        history + [f"R{stage}"],
        model,
    )
    observed = frame[f"R{stage}"].eq(1) & frame[f"M{stage}"].notna()
    value_frame = frame.loc[observed].copy()
    value = _oof_incremental_source_predictability(
        value_frame,
        history,
        history + [f"M{stage}"],
        model,
    )
    return {
        "state_time": stage,
        "history_features": "|".join(history),
        "history_feature_count": len(history),
        "rate_log_loss_gain": rate["log_loss_gain"],
        "rate_log_loss_gain_se": rate["log_loss_gain_se"],
        "rate_log_loss_gain_z": rate["log_loss_gain_z"],
        "rate_target_history_overlap_fraction": rate[
            "target_history_overlap_fraction"
        ],
        "rate_oof_evaluation_rows": rate["oof_evaluation_rows"],
        "rate_models_converged": rate["all_models_converged"],
        "value_log_loss_gain": value["log_loss_gain"],
        "value_log_loss_gain_se": value["log_loss_gain_se"],
        "value_log_loss_gain_z": value["log_loss_gain_z"],
        "value_target_history_overlap_fraction": value[
            "target_history_overlap_fraction"
        ],
        "value_oof_evaluation_rows": value["oof_evaluation_rows"],
        "value_models_converged": value["all_models_converged"],
    }


def classify_incremental_predictability_gate(
    stage_results: pd.DataFrame,
    thresholds: IncrementalPredictabilityThresholds,
) -> dict[str, float | bool | str]:
    if set(stage_results["state_time"]) != {0, 1, 2} or len(stage_results) != 3:
        raise AssertionError("incremental Gate requires exactly three unique decision times")
    rate_fail_by_stage = (
        stage_results["rate_log_loss_gain"].ge(thresholds.minimum_log_loss_gain)
        & stage_results["rate_log_loss_gain_z"].ge(thresholds.failure_z)
    )
    value_fail_by_stage = (
        stage_results["value_log_loss_gain"].ge(thresholds.minimum_log_loss_gain)
        & stage_results["value_log_loss_gain_z"].ge(thresholds.failure_z)
    )
    rate_uncertain_by_stage = (
        stage_results["rate_log_loss_gain"].gt(0)
        & stage_results["rate_log_loss_gain_z"].ge(thresholds.uncertain_z)
    )
    value_uncertain_by_stage = (
        stage_results["value_log_loss_gain"].gt(0)
        & stage_results["value_log_loss_gain_z"].ge(thresholds.uncertain_z)
    )
    minimum_overlap = float(
        min(
            stage_results["rate_target_history_overlap_fraction"].min(),
            stage_results["value_target_history_overlap_fraction"].min(),
        )
    )
    overlap_uncertain = minimum_overlap < thresholds.minimum_overlap_fraction
    rate_fail = bool(rate_fail_by_stage.any())
    value_fail = bool(value_fail_by_stage.any())
    if rate_fail or value_fail:
        state = "FAIL"
    elif bool(rate_uncertain_by_stage.any() or value_uncertain_by_stage.any()) or overlap_uncertain:
        state = "UNCERTAIN"
    else:
        state = "PASS"
    reasons: list[str] = []
    if rate_fail:
        reasons.append("incremental_rate_source_information")
    if value_fail:
        reasons.append("incremental_value_source_information")
    if state == "UNCERTAIN" and bool(rate_uncertain_by_stage.any()):
        reasons.append("rate_information_gray_zone")
    if state == "UNCERTAIN" and bool(value_uncertain_by_stage.any()):
        reasons.append("value_information_gray_zone")
    if overlap_uncertain:
        reasons.append("target_history_overlap_insufficient")
    if not reasons:
        reasons.append("conditional_interface_qualified")
    return {
        "gate_state": state,
        "gate_reason": "|".join(reasons),
        "source_action": {
            "PASS": "transport",
            "UNCERTAIN": "ensemble_or_partial_refit",
            "FAIL": "target_local_refit_or_stop_if_unsupported",
        }[state],
        "rate_branch_failed": rate_fail,
        "value_branch_failed": value_fail,
        "rate_branch_uncertain": bool(rate_uncertain_by_stage.any()) and not rate_fail,
        "value_branch_uncertain": bool(value_uncertain_by_stage.any()) and not value_fail,
        "maximum_rate_log_loss_gain": float(stage_results["rate_log_loss_gain"].max()),
        "maximum_rate_log_loss_gain_z": float(stage_results["rate_log_loss_gain_z"].max()),
        "maximum_value_log_loss_gain": float(stage_results["value_log_loss_gain"].max()),
        "maximum_value_log_loss_gain_z": float(stage_results["value_log_loss_gain_z"].max()),
        "minimum_target_history_overlap_fraction": minimum_overlap,
    }


def _crossfit_orthogonal_moment(
    frame: pd.DataFrame,
    history_features: list[str],
    response: str,
    response_kind: str,
    model: dict[str, float | int],
) -> dict[str, float | int | bool]:
    """Cross-fit source and response nuisances, then evaluate residual covariance."""
    folds = int(model["crossfit_folds"])
    if folds < 2:
        raise ValueError("orthogonal moment Gate requires at least two folds")
    required = set(history_features) | {"id", "_source", response}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"orthogonal Gate frame missing columns: {missing}")
    if response_kind not in {"binary", "continuous"}:
        raise ValueError("response_kind must be binary or continuous")
    minimum_rows = int(model["minimum_rows_per_source_fold"])
    clip = float(model["source_probability_clip"])
    moment_parts: list[np.ndarray] = []
    residual_parts: list[np.ndarray] = []
    source_probability_parts: list[np.ndarray] = []
    source_label_parts: list[np.ndarray] = []
    convergence: list[bool] = []
    for fold in range(folds):
        evaluation = frame["id"].to_numpy(dtype=np.int64) % folds == fold
        training = ~evaluation
        for source in (0, 1):
            count = int((training & frame["_source"].eq(source).to_numpy()).sum())
            if count < minimum_rows:
                raise ValueError("insufficient source-specific nuisance training rows")
        train = frame.loc[training]
        evaluate = frame.loc[evaluation]
        if len(evaluate) == 0:
            raise ValueError("empty orthogonal-score evaluation fold")
        basis = _HistoryBasis(int(model["polynomial_degree"]))
        x_train = basis.fit_transform(train[history_features])
        x_evaluate = basis.transform(evaluate[history_features])
        source_train = train["_source"].to_numpy(dtype=np.int8)
        source_evaluate = evaluate["_source"].to_numpy(dtype=float)
        source_model, source_converged = _fit_logistic(x_train, source_train, model)
        source_probability = np.clip(
            source_model.predict_proba(x_evaluate)[:, 1], clip, 1.0 - clip
        )
        convergence.append(source_converged)
        y_train = train[response].to_numpy(dtype=float)
        y_evaluate = evaluate[response].to_numpy(dtype=float)
        if response_kind == "binary":
            response_model, response_converged = _fit_logistic(
                x_train, y_train.astype(np.int8), model
            )
            response_prediction = response_model.predict_proba(x_evaluate)[:, 1]
            convergence.append(response_converged)
        else:
            response_model = Ridge(alpha=float(model["ridge_alpha"]))
            response_model.fit(x_train, y_train)
            response_prediction = response_model.predict(x_evaluate)
            convergence.append(True)
        residual = y_evaluate - response_prediction
        moment = (source_evaluate - source_probability) * residual
        moment_parts.append(moment)
        residual_parts.append(residual)
        source_probability_parts.append(source_probability)
        source_label_parts.append(source_evaluate)

    moment = np.concatenate(moment_parts)
    residual = np.concatenate(residual_parts)
    source_probability = np.concatenate(source_probability_parts)
    source_label = np.concatenate(source_label_parts)
    if len(moment) != len(frame) or not np.isfinite(moment).all():
        raise AssertionError("orthogonal score did not cover every eligible patient")
    mean_moment = float(moment.mean())
    moment_se = float(moment.std(ddof=1) / np.sqrt(len(moment)))
    z_value = abs(mean_moment) / moment_se if moment_se > 0 else np.inf
    overlap_weight = float(np.mean(source_probability * (1.0 - source_probability)))
    if overlap_weight <= 0:
        raise ValueError("degenerate source overlap weight")
    effect = abs(mean_moment) / overlap_weight
    residual_sd = float(np.std(residual, ddof=1))
    if response_kind == "continuous":
        residual_sd = max(residual_sd, float(model["minimum_value_residual_sd"]))
        effect /= residual_sd
    target_probability = source_probability[source_label == 1]
    overlap = (
        (target_probability >= float(model["overlap_lower"]))
        & (target_probability <= float(model["overlap_upper"]))
    )
    return {
        "signed_mean_orthogonal_moment": mean_moment,
        "orthogonal_moment_se": moment_se,
        "orthogonal_moment_z": float(z_value),
        "conditional_effect_score": float(effect),
        "residual_sd": residual_sd,
        "mean_source_overlap_weight": overlap_weight,
        "target_history_overlap_fraction": float(overlap.mean()),
        "oof_evaluation_rows": len(moment),
        "all_models_converged": all(convergence),
    }


def orthogonal_moment_stage(
    discovery: pd.DataFrame,
    target: pd.DataFrame,
    stage: int,
    model: dict[str, float | int],
) -> dict[str, float | int | bool | str]:
    history = conditional_history_features(stage)
    validate_gate_columns(stage, history)
    required = set(history) | {"id", f"R{stage}", f"M{stage}"}
    for name, data in (("discovery", discovery), ("target", target)):
        missing = sorted(required.difference(data.columns))
        if missing:
            raise ValueError(f"{name} data missing orthogonal Gate columns: {missing}")
    frame = _source_frame(discovery, target)
    rate = _crossfit_orthogonal_moment(
        frame, history, f"R{stage}", "binary", model
    )
    observed = frame[f"R{stage}"].eq(1) & frame[f"M{stage}"].notna()
    value = _crossfit_orthogonal_moment(
        frame.loc[observed].copy(),
        history,
        f"M{stage}",
        "continuous",
        model,
    )
    return {
        "state_time": stage,
        "history_features": "|".join(history),
        "history_feature_count": len(history),
        "rate_signed_mean_orthogonal_moment": rate[
            "signed_mean_orthogonal_moment"
        ],
        "rate_orthogonal_moment_se": rate["orthogonal_moment_se"],
        "rate_orthogonal_moment_z": rate["orthogonal_moment_z"],
        "rate_conditional_effect_score": rate["conditional_effect_score"],
        "rate_mean_source_overlap_weight": rate["mean_source_overlap_weight"],
        "rate_target_history_overlap_fraction": rate[
            "target_history_overlap_fraction"
        ],
        "rate_oof_evaluation_rows": rate["oof_evaluation_rows"],
        "rate_models_converged": rate["all_models_converged"],
        "value_signed_mean_orthogonal_moment": value[
            "signed_mean_orthogonal_moment"
        ],
        "value_orthogonal_moment_se": value["orthogonal_moment_se"],
        "value_orthogonal_moment_z": value["orthogonal_moment_z"],
        "value_conditional_effect_score": value["conditional_effect_score"],
        "value_residual_sd": value["residual_sd"],
        "value_mean_source_overlap_weight": value["mean_source_overlap_weight"],
        "value_target_history_overlap_fraction": value[
            "target_history_overlap_fraction"
        ],
        "value_oof_evaluation_rows": value["oof_evaluation_rows"],
        "value_models_converged": value["all_models_converged"],
    }


def classify_orthogonal_moment_gate(
    stage_results: pd.DataFrame,
    thresholds: OrthogonalMomentThresholds,
) -> dict[str, float | bool | str]:
    if set(stage_results["state_time"]) != {0, 1, 2} or len(stage_results) != 3:
        raise AssertionError("orthogonal Gate requires exactly three decision times")
    rate_fail_by_stage = (
        stage_results["rate_conditional_effect_score"].ge(
            thresholds.minimum_rate_effect
        )
        & stage_results["rate_orthogonal_moment_z"].ge(thresholds.failure_z)
    )
    value_fail_by_stage = (
        stage_results["value_conditional_effect_score"].ge(
            thresholds.minimum_value_standardized_effect
        )
        & stage_results["value_orthogonal_moment_z"].ge(thresholds.failure_z)
    )
    rate_uncertain_by_stage = (
        stage_results["rate_conditional_effect_score"].ge(
            thresholds.uncertain_minimum_effect_fraction
            * thresholds.minimum_rate_effect
        )
        & stage_results["rate_orthogonal_moment_z"].ge(thresholds.uncertain_z)
    )
    value_uncertain_by_stage = (
        stage_results["value_conditional_effect_score"].ge(
            thresholds.uncertain_minimum_effect_fraction
            * thresholds.minimum_value_standardized_effect
        )
        & stage_results["value_orthogonal_moment_z"].ge(thresholds.uncertain_z)
    )
    minimum_overlap = float(
        min(
            stage_results["rate_target_history_overlap_fraction"].min(),
            stage_results["value_target_history_overlap_fraction"].min(),
        )
    )
    overlap_uncertain = minimum_overlap < thresholds.minimum_overlap_fraction
    rate_fail = bool(rate_fail_by_stage.any())
    value_fail = bool(value_fail_by_stage.any())
    if rate_fail or value_fail:
        state = "FAIL"
    elif bool(rate_uncertain_by_stage.any() or value_uncertain_by_stage.any()) or overlap_uncertain:
        state = "UNCERTAIN"
    else:
        state = "PASS"
    reasons: list[str] = []
    if rate_fail:
        reasons.append("orthogonal_rate_moment_shift")
    if value_fail:
        reasons.append("orthogonal_value_moment_shift")
    if state == "UNCERTAIN" and bool(rate_uncertain_by_stage.any()):
        reasons.append("orthogonal_rate_gray_zone")
    if state == "UNCERTAIN" and bool(value_uncertain_by_stage.any()):
        reasons.append("orthogonal_value_gray_zone")
    if overlap_uncertain:
        reasons.append("target_history_overlap_insufficient")
    if not reasons:
        reasons.append("conditional_interface_qualified")
    return {
        "gate_state": state,
        "gate_reason": "|".join(reasons),
        "source_action": {
            "PASS": "transport",
            "UNCERTAIN": "ensemble_or_partial_refit",
            "FAIL": "target_local_refit_or_stop_if_unsupported",
        }[state],
        "rate_branch_failed": rate_fail,
        "value_branch_failed": value_fail,
        "rate_branch_uncertain": bool(rate_uncertain_by_stage.any()) and not rate_fail,
        "value_branch_uncertain": bool(value_uncertain_by_stage.any()) and not value_fail,
        "maximum_rate_conditional_effect_score": float(
            stage_results["rate_conditional_effect_score"].max()
        ),
        "maximum_rate_orthogonal_moment_z": float(
            stage_results["rate_orthogonal_moment_z"].max()
        ),
        "maximum_value_conditional_effect_score": float(
            stage_results["value_conditional_effect_score"].max()
        ),
        "maximum_value_orthogonal_moment_z": float(
            stage_results["value_orthogonal_moment_z"].max()
        ),
        "minimum_target_history_overlap_fraction": minimum_overlap,
    }
