"""History-standardized orthogonal source qualification for Task 02 V3 Stage 4.

The implementation is deliberately outcome blind.  It targets source differences
in the current observation indicator and, among observed rows, the current
measurement value.  All nuisance predictions are patient-fold out of sample.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.qualification.conditional_source_gate import (
    FORBIDDEN_GATE_COLUMNS,
    conditional_history_features,
    validate_gate_columns,
)


@dataclass(frozen=True)
class HSOMTThresholds:
    rate_practical_margin: float = 0.06
    value_standardized_practical_margin: float = 0.15
    failure_familywise_alpha: float = 0.05
    equivalence_simultaneous_coverage: float = 0.90
    overlap_lower: float = 0.05
    overlap_upper: float = 0.95
    minimum_target_overlap_fraction: float = 0.80
    minimum_source_weight_ess_fraction: float = 0.25
    maximum_source_weight_clip_fraction: float = 0.01
    maximum_weighted_absolute_smd: float = 0.15


class _Basis:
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


def _fit_binary(x: np.ndarray, y: np.ndarray, model: dict[str, float | int]):
    if np.unique(y).size != 2:
        raise ValueError("binary nuisance response has fewer than two classes")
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


def _weighted_mean_variance(x: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weight = np.asarray(weight, dtype=float)
    total = float(weight.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("invalid standardization weights")
    normalized = weight / total
    mean = np.sum(x * normalized[:, None], axis=0)
    variance = np.sum((x - mean) ** 2 * normalized[:, None], axis=0)
    return mean, variance


def _maximum_weighted_smd(
    frame: pd.DataFrame,
    history: list[str],
    source_weight: np.ndarray,
) -> float:
    domain = frame["_domain"].to_numpy(dtype=np.int8)
    raw = frame[history].to_numpy(dtype=float)
    audit = np.column_stack([raw, raw**2])
    target = domain == 1
    source = ~target
    target_mean = audit[target].mean(axis=0)
    target_variance = audit[target].var(axis=0)
    source_mean, source_variance = _weighted_mean_variance(
        audit[source], source_weight
    )
    denominator = np.sqrt(0.5 * (target_variance + source_variance))
    difference = np.abs(target_mean - source_mean)
    smd = np.divide(
        difference,
        denominator,
        out=np.zeros_like(difference),
        where=denominator > 1e-12,
    )
    zero_scale_difference = (denominator <= 1e-12) & (difference > 1e-12)
    if zero_scale_difference.any():
        return float("inf")
    return float(np.max(smd))


def _two_sample_contribution(
    value: np.ndarray,
    domain: np.ndarray,
    source_weight: np.ndarray,
) -> tuple[float, np.ndarray]:
    value = np.asarray(value, dtype=float)
    domain = np.asarray(domain, dtype=np.int8)
    target = domain == 1
    source = ~target
    n = len(value)
    n_target = int(target.sum())
    if n_target == 0 or not source.any():
        raise ValueError("both source domains are required")
    weight_sum = float(source_weight.sum())
    if weight_sum <= 0:
        raise ValueError("source weights have zero mass")
    contribution = np.zeros(n, dtype=float)
    contribution[target] = n * value[target] / n_target
    contribution[source] = -n * source_weight * value[source] / weight_sum
    estimate = float(contribution.mean())
    return estimate, contribution


def _crossfit_branch(
    frame: pd.DataFrame,
    history: list[str],
    response: str,
    response_kind: str,
    model: dict[str, float | int],
    thresholds: HSOMTThresholds,
) -> dict[str, object]:
    if response_kind not in {"binary", "continuous"}:
        raise ValueError("response_kind must be binary or continuous")
    required = set(history) | {"id", "_domain", "_global_index", response}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"HS-OMT branch missing columns: {missing}")
    if frame[sorted(required)].isna().any().any():
        raise ValueError("HS-OMT branch received missing required values")

    folds = int(model["crossfit_folds"])
    minimum_rows = int(model["minimum_rows_per_source_fold"])
    n = len(frame)
    source_probability = np.full(n, np.nan, dtype=float)
    response_prediction = np.full(n, np.nan, dtype=float)
    source_convergence: list[bool] = []
    response_convergence: list[bool] = []
    identifiers = frame["id"].to_numpy(dtype=np.int64)
    domains = frame["_domain"].to_numpy(dtype=np.int8)

    for fold in range(folds):
        evaluation = identifiers % folds == fold
        training = ~evaluation
        if not evaluation.any():
            raise ValueError("empty HS-OMT evaluation fold")
        for domain in (0, 1):
            count = int((training & (domains == domain)).sum())
            if count < minimum_rows:
                raise ValueError("insufficient domain-specific nuisance rows")
        train = frame.loc[training]
        evaluate = frame.loc[evaluation]
        basis = _Basis(int(model["polynomial_degree"]))
        x_train = basis.fit_transform(train[history])
        x_evaluate = basis.transform(evaluate[history])

        source_model, source_ok = _fit_binary(
            x_train, train["_domain"].to_numpy(dtype=np.int8), model
        )
        source_probability[evaluation] = source_model.predict_proba(x_evaluate)[:, 1]
        source_convergence.append(source_ok)

        y_train = train[response].to_numpy(dtype=float)
        if response_kind == "binary":
            response_model, response_ok = _fit_binary(
                x_train, y_train.astype(np.int8), model
            )
            response_prediction[evaluation] = response_model.predict_proba(x_evaluate)[:, 1]
            response_convergence.append(response_ok)
        else:
            response_model = Ridge(alpha=float(model["ridge_alpha"]))
            response_model.fit(x_train, y_train)
            response_prediction[evaluation] = response_model.predict(x_evaluate)
            response_convergence.append(True)

    if not np.isfinite(source_probability).all() or not np.isfinite(response_prediction).all():
        raise AssertionError("cross-fitting did not cover every eligible row")

    clip = float(model["source_probability_clip"])
    clipped_probability = np.clip(source_probability, clip, 1.0 - clip)
    clip_fraction = float(
        ((source_probability < clip) | (source_probability > 1.0 - clip)).mean()
    )
    n_target = int((domains == 1).sum())
    n_source = int((domains == 0).sum())
    ratio = clipped_probability / (1.0 - clipped_probability) * (n_source / n_target)
    source_ratio = ratio[domains == 0]
    normalized_source_weight = source_ratio / source_ratio.mean()
    ess_fraction = float(
        (normalized_source_weight.sum() ** 2)
        / (np.square(normalized_source_weight).sum() * n_source)
    )

    residual = frame[response].to_numpy(dtype=float) - response_prediction
    residual_scale = 1.0
    if response_kind == "continuous":
        residual_scale = max(
            float(np.std(residual, ddof=1)),
            float(model["minimum_value_residual_sd"]),
        )

    raw_estimate, raw_contribution = _two_sample_contribution(
        frame[response].to_numpy(dtype=float) / residual_scale,
        domains,
        normalized_source_weight,
    )
    residual_only_estimate, residual_only_contribution = _two_sample_contribution(
        residual / residual_scale,
        domains,
        np.ones(n_source, dtype=float),
    )
    hs_estimate, hs_contribution = _two_sample_contribution(
        residual / residual_scale,
        domains,
        normalized_source_weight,
    )

    target_probability = source_probability[domains == 1]
    target_overlap = (
        (target_probability >= thresholds.overlap_lower)
        & (target_probability <= thresholds.overlap_upper)
    )
    diagnostics = {
        "eligible_rows": n,
        "source_rows": n_source,
        "target_rows": n_target,
        "history_features": "|".join(history),
        "history_feature_count": len(history),
        "target_history_overlap_fraction": float(target_overlap.mean()),
        "source_weight_ess_fraction": ess_fraction,
        "source_weight_p99": float(np.quantile(normalized_source_weight, 0.99)),
        "source_weight_maximum": float(np.max(normalized_source_weight)),
        "source_probability_clip_fraction": clip_fraction,
        "maximum_weighted_absolute_smd": _maximum_weighted_smd(
            frame, history, normalized_source_weight
        ),
        "response_residual_sd": residual_scale,
        "source_models_converged": all(source_convergence),
        "response_models_converged": all(response_convergence),
    }
    return {
        "global_index": frame["_global_index"].to_numpy(dtype=np.int64),
        "diagnostics": diagnostics,
        "estimates": {
            "standardization_only": raw_estimate,
            "residual_only": residual_only_estimate,
            "hs_omt": hs_estimate,
        },
        "contributions": {
            "standardization_only": raw_contribution,
            "residual_only": residual_only_contribution,
            "hs_omt": hs_contribution,
        },
    }


def _gaussian_max_calibration(
    contribution: np.ndarray,
    components: list[str],
    channels: list[str],
    thresholds: HSOMTThresholds,
    draws: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    if contribution.ndim != 2 or contribution.shape[1] != len(components):
        raise ValueError("invalid joint contribution matrix")
    if draws < 99:
        raise ValueError("at least 99 multiplier draws are required")
    n = contribution.shape[0]
    estimate = contribution.mean(axis=0)
    centered = contribution - estimate
    score_sd = centered.std(axis=0, ddof=1)
    if (score_sd <= 0).any() or not np.isfinite(score_sd).all():
        raise ValueError("degenerate HS-OMT influence contribution")
    standard_error = score_sd / np.sqrt(n)
    z_value = np.abs(estimate) / standard_error
    covariance = centered.T @ centered / n
    standardized_covariance = covariance / np.outer(score_sd, score_sd)
    standardized_covariance = 0.5 * (
        standardized_covariance + standardized_covariance.T
    )
    eigenvalue, eigenvector = np.linalg.eigh(standardized_covariance)
    eigenvalue = np.clip(eigenvalue, 1e-12, None)
    standardized_covariance = (eigenvector * eigenvalue) @ eigenvector.T
    rng = np.random.default_rng(seed)
    multiplier_z = rng.multivariate_normal(
        np.zeros(len(components)),
        standardized_covariance,
        size=draws,
        check_valid="raise",
    )
    maximum = np.max(np.abs(multiplier_z), axis=1)
    failure_critical = float(
        np.quantile(maximum, 1.0 - thresholds.failure_familywise_alpha)
    )
    equivalence_critical = float(
        np.quantile(maximum, thresholds.equivalence_simultaneous_coverage)
    )
    adjusted_p = np.asarray(
        [(1.0 + np.sum(maximum >= value)) / (draws + 1.0) for value in z_value]
    )
    margins = np.asarray(
        [
            thresholds.rate_practical_margin
            if channel == "rate"
            else thresholds.value_standardized_practical_margin
            for channel in channels
        ],
        dtype=float,
    )
    simultaneous_lower = estimate - equivalence_critical * standard_error
    simultaneous_upper = estimate + equivalence_critical * standard_error
    component_failed = (
        (np.abs(estimate) >= margins)
        & (adjusted_p <= thresholds.failure_familywise_alpha)
    )
    component_equivalent = (
        (simultaneous_lower >= -margins) & (simultaneous_upper <= margins)
    )
    rows = pd.DataFrame(
        {
            "component": components,
            "channel": channels,
            "estimate": estimate,
            "standard_error": standard_error,
            "absolute_z": z_value,
            "max_adjusted_p_value": adjusted_p,
            "practical_margin": margins,
            "simultaneous_equivalence_lower": simultaneous_lower,
            "simultaneous_equivalence_upper": simultaneous_upper,
            "component_failed": component_failed,
            "component_equivalent": component_equivalent,
        }
    )
    summary = {
        "multiplier_draws": draws,
        "failure_max_critical_value": failure_critical,
        "equivalence_max_critical_value": equivalence_critical,
        "observed_maximum_absolute_z": float(np.max(z_value)),
        "global_max_adjusted_p_value": float(
            (1.0 + np.sum(maximum >= np.max(z_value))) / (draws + 1.0)
        ),
        "minimum_score_correlation_eigenvalue": float(np.min(eigenvalue)),
    }
    return rows, summary


def _classify_method(
    calibrated: pd.DataFrame,
    diagnostics: pd.DataFrame,
    thresholds: HSOMTThresholds,
    history_sufficiency_qualified: bool,
) -> dict[str, object]:
    empirical_fail = bool(calibrated["component_failed"].any())
    empirical_pass = bool(calibrated["component_equivalent"].all())
    empirical_state = "FAIL" if empirical_fail else ("PASS" if empirical_pass else "UNCERTAIN")

    minimum_overlap = float(diagnostics["target_history_overlap_fraction"].min())
    minimum_ess = float(diagnostics["source_weight_ess_fraction"].min())
    maximum_clip = float(diagnostics["source_probability_clip_fraction"].max())
    maximum_smd = float(diagnostics["maximum_weighted_absolute_smd"].max())
    support_reasons: list[str] = []
    if minimum_overlap < thresholds.minimum_target_overlap_fraction:
        support_reasons.append("target_history_overlap_insufficient")
    if minimum_ess < thresholds.minimum_source_weight_ess_fraction:
        support_reasons.append("source_weight_ess_insufficient")
    if maximum_clip > thresholds.maximum_source_weight_clip_fraction:
        support_reasons.append("source_probability_clipping_excessive")
    if maximum_smd > thresholds.maximum_weighted_absolute_smd:
        support_reasons.append("history_balance_insufficient")
    support_qualified = not support_reasons

    reasons: list[str] = []
    if not history_sufficiency_qualified:
        state = "UNCERTAIN"
        reasons.append("observed_history_sufficiency_not_identified")
    elif not support_qualified:
        state = "UNCERTAIN"
        reasons.extend(support_reasons)
    else:
        state = empirical_state
        if state == "FAIL":
            failed_channels = sorted(
                calibrated.loc[calibrated["component_failed"], "channel"].unique()
            )
            reasons.extend([f"{channel}_conditional_incompatibility" for channel in failed_channels])
        elif state == "PASS":
            reasons.append("simultaneous_practical_equivalence")
        else:
            reasons.append("compatibility_interval_crosses_margin")
    return {
        "empirical_compatibility_state": empirical_state,
        "identification_qualified_state": state,
        "gate_state": state,
        "gate_reason": "|".join(reasons),
        "source_action": {
            "PASS": "transport_eligible",
            "UNCERTAIN": "target_local_sensitivity_or_partial_pooling",
            "FAIL": "target_local_refit_or_stop_if_unsupported",
        }[state],
        "rate_branch_failed": bool(
            calibrated.loc[calibrated["channel"].eq("rate"), "component_failed"].any()
        ),
        "value_branch_failed": bool(
            calibrated.loc[calibrated["channel"].eq("value"), "component_failed"].any()
        ),
        "all_components_equivalent": empirical_pass,
        "history_sufficiency_qualified": bool(history_sufficiency_qualified),
        "support_qualified": support_qualified,
        "minimum_target_history_overlap_fraction": minimum_overlap,
        "minimum_source_weight_ess_fraction": minimum_ess,
        "maximum_source_probability_clip_fraction": maximum_clip,
        "maximum_weighted_absolute_smd": maximum_smd,
    }


def evaluate_history_standardized_gate(
    discovery: pd.DataFrame,
    target: pd.DataFrame,
    model: dict[str, float | int],
    thresholds: HSOMTThresholds,
    multiplier_draws: int,
    multiplier_seed: int,
    history_sufficiency_qualified: bool,
    extra_history_features: list[str] | None = None,
    eligibility_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame | list[dict[str, object]]]:
    """Evaluate HS-OMT and its two ablations for one source-pair replication.

    ``eligibility_columns`` optionally supplies one pre-decision risk-set flag
    per stage. It filters only the current rate/value response branch; the
    default complete-trajectory behavior remains unchanged.
    """
    forbidden_present = FORBIDDEN_GATE_COLUMNS.intersection(extra_history_features or [])
    if forbidden_present:
        raise AssertionError(f"outcome columns requested by source Gate: {forbidden_present}")
    if eligibility_columns is not None:
        if len(eligibility_columns) != 3:
            raise ValueError("one eligibility column is required for each stage")
        if len(set(eligibility_columns)) != 3:
            raise ValueError("duplicate source-Gate eligibility column")
        forbidden_eligibility = FORBIDDEN_GATE_COLUMNS.intersection(
            eligibility_columns
        )
        if forbidden_eligibility:
            raise AssertionError(
                "outcome columns requested as source-Gate eligibility: "
                f"{forbidden_eligibility}"
            )
    frame = pd.concat(
        [discovery.assign(_domain=0), target.assign(_domain=1)],
        ignore_index=True,
    )
    if eligibility_columns is not None:
        missing_eligibility = sorted(set(eligibility_columns).difference(frame.columns))
        if missing_eligibility:
            raise ValueError(
                f"source-Gate eligibility columns missing: {missing_eligibility}"
            )
        if frame[eligibility_columns].isna().any().any():
            raise ValueError("source-Gate eligibility contains missing values")
    frame["_global_index"] = np.arange(len(frame), dtype=np.int64)
    full_n = len(frame)
    methods = ["standardization_only", "residual_only", "hs_omt"]
    components: list[str] = []
    channels: list[str] = []
    matrices = {method: np.zeros((full_n, 6), dtype=float) for method in methods}
    diagnostic_rows: list[dict[str, object]] = []
    column = 0

    for stage in range(3):
        history = conditional_history_features(stage) + list(extra_history_features or [])
        validate_gate_columns(stage, conditional_history_features(stage))
        if len(history) != len(set(history)):
            raise AssertionError("duplicate V3 Source Gate history feature")
        if eligibility_columns is None:
            stage_eligible = pd.Series(True, index=frame.index)
        else:
            stage_eligible = frame[eligibility_columns[stage]].astype(bool)
        for channel in ("rate", "value"):
            if channel == "rate":
                branch_frame = frame.loc[stage_eligible].copy()
                response = f"R{stage}"
                response_kind = "binary"
            else:
                observed = (
                    stage_eligible
                    & frame[f"R{stage}"].eq(1)
                    & frame[f"M{stage}"].notna()
                )
                branch_frame = frame.loc[observed].copy()
                response = f"M{stage}"
                response_kind = "continuous"
            result = _crossfit_branch(
                branch_frame,
                history,
                response,
                response_kind,
                model,
                thresholds,
            )
            component = f"{channel}_t{stage}"
            components.append(component)
            channels.append(channel)
            diagnostic_rows.append(
                {
                    "component": component,
                    "channel": channel,
                    "state_time": stage,
                    **result["diagnostics"],
                }
            )
            global_index = np.asarray(result["global_index"], dtype=np.int64)
            eligible_n = len(global_index)
            for method in methods:
                local = np.asarray(result["contributions"][method], dtype=float)
                matrices[method][global_index, column] = local * full_n / eligible_n
                reconstructed = float(matrices[method][:, column].mean())
                expected = float(result["estimates"][method])
                if abs(reconstructed - expected) > 1e-12:
                    raise AssertionError("embedded contribution changed branch estimand")
            column += 1

    diagnostics = pd.DataFrame(diagnostic_rows)
    component_frames: list[pd.DataFrame] = []
    decisions: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    for method_index, method in enumerate(methods):
        calibrated, bootstrap = _gaussian_max_calibration(
            matrices[method],
            components,
            channels,
            thresholds,
            multiplier_draws,
            multiplier_seed + method_index * 100_003,
        )
        calibrated.insert(0, "method", method)
        component_frames.append(calibrated)
        decisions.append(
            {
                "method": method,
                **_classify_method(
                    calibrated,
                    diagnostics,
                    thresholds,
                    history_sufficiency_qualified,
                ),
            }
        )
        bootstrap_rows.append({"method": method, **bootstrap})

    return {
        "diagnostics": diagnostics,
        "component_results": pd.concat(component_frames, ignore_index=True),
        "decisions": pd.DataFrame(decisions),
        "bootstrap": pd.DataFrame(bootstrap_rows),
    }
