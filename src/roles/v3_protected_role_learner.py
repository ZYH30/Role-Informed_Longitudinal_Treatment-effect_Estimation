"""Protected-core nonlinear rescue for V3 dynamic-role Stage 1.1.

The frozen V2 semantic interface is monotone: variables it already retains are
never removed.  Independently refitted nonlinear risk and doubly residualized
scores may only rescue a V2 non-adjustment at the variable's arrival time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.roles.dynamic_role_learner import new_stage_candidates, stage_candidates
from src.roles.v3_nonlinear_role_learner import (
    NonlinearEvidenceConfig,
    _fit_basis,
    _predict,
    _ridge_fit,
    _risk_summary,
)


PROTECTED_ROLE_METHODS = (
    "v3_protected_nested_risk_rescue",
    "v3_protected_residual_rescue",
    "v3_protected_joint_rescue",
)


@dataclass(frozen=True)
class ProtectedEvidenceConfig:
    nonlinear: NonlinearEvidenceConfig
    conditional_correlation_margin: float = 0.05
    conditional_z_threshold: float = 2.58


def _candidate_transforms(
    train_values: np.ndarray, validation_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    train_values = np.asarray(train_values, dtype=float)
    validation_values = np.asarray(validation_values, dtype=float)
    mean = float(train_values.mean())
    scale = float(train_values.std())
    if scale <= 1e-10:
        scale = 1.0
    train_x = (train_values - mean) / scale
    validation_x = (validation_values - mean) / scale

    def generate(x: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                x,
                np.square(x),
                np.tanh(1.5 * x),
                (x > 0.0).astype(float),
                (np.abs(x) > 1.0).astype(float),
            ]
        )

    train = generate(train_x)
    validation = generate(validation_x)
    feature_mean = train.mean(axis=0)
    feature_scale = train.std(axis=0)
    feature_scale = np.where(feature_scale > 1e-10, feature_scale, 1.0)
    return (
        (train - feature_mean) / feature_scale,
        (validation - feature_mean) / feature_scale,
    )


def _conditional_score_summary(
    treatment_residual: np.ndarray,
    transform_residual: np.ndarray,
    config: ProtectedEvidenceConfig,
) -> tuple[float, float, str]:
    treatment_residual = np.asarray(treatment_residual, dtype=float)
    transform_residual = np.asarray(transform_residual, dtype=float)
    treatment_scale = float(treatment_residual.std())
    if treatment_scale <= 1e-12:
        return 0.0, 0.0, "safe"
    treatment_z = (
        treatment_residual - treatment_residual.mean()
    ) / treatment_scale
    maximum_correlation = 0.0
    maximum_z = 0.0
    for column in range(transform_residual.shape[1]):
        candidate = transform_residual[:, column]
        candidate_scale = float(candidate.std())
        if candidate_scale <= 1e-12:
            continue
        candidate_z = (candidate - candidate.mean()) / candidate_scale
        product = treatment_z * candidate_z
        covariance = float(product.mean())
        standard_error = float(product.std(ddof=1) / np.sqrt(len(product)))
        z_value = (
            covariance / standard_error
            if standard_error > 1e-15
            else np.sign(covariance) * 1e12
        )
        maximum_correlation = max(maximum_correlation, abs(covariance))
        maximum_z = max(maximum_z, abs(float(z_value)))
    practical = maximum_correlation >= config.conditional_correlation_margin
    statistical = maximum_z >= config.conditional_z_threshold
    if practical and statistical:
        status = "unsafe"
    elif not practical and not statistical:
        status = "safe"
    else:
        status = "uncertain"
    return maximum_correlation, maximum_z, status


def protected_nonlinear_evidence(
    data: pd.DataFrame,
    config: ProtectedEvidenceConfig,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Compute nested treatment-risk and doubly residualized rescue evidence."""
    nonlinear = config.nonlinear
    if nonlinear.folds < 2:
        raise ValueError("at least two outer folds are required")
    if data["id"].duplicated().any():
        raise ValueError("one row per trajectory is required")
    required = {"id"}
    for stage, candidates in stage_candidates().items():
        required.update(candidates)
        required.add(f"A{stage}")
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"protected rescue data missing columns: {missing}")

    n = len(data)
    bounds = (nonlinear.binary_lower, nonlinear.binary_upper)
    fold_coverage = np.zeros((3, n), dtype=np.int8)
    evidence_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []

    for stage in range(3):
        arrivals = new_stage_candidates()[stage]
        raw_names = stage_candidates()[stage] + [
            f"A{index}" for index in range(stage)
        ]
        response = data[f"A{stage}"].to_numpy(dtype=float)
        storage: dict[str, dict[str, object]] = {
            candidate: {
                "risk_difference": np.empty(n),
                "treatment_residual": np.empty(n),
                "transform_residual": np.empty((n, 5)),
                "full_features": [],
                "reduced_features": [],
            }
            for candidate in arrivals
        }
        splitter = KFold(
            n_splits=nonlinear.folds,
            shuffle=True,
            random_state=seed + 10000 * stage,
        )
        for fold, (train, valid) in enumerate(splitter.split(data)):
            fold_coverage[stage, valid] += 1
            full_train_raw = data.iloc[train][raw_names].to_numpy(dtype=float)
            full_valid_raw = data.iloc[valid][raw_names].to_numpy(dtype=float)
            full_basis = _fit_basis(full_train_raw, raw_names)
            x_full_train = full_basis.transform(full_train_raw)
            x_full_valid = full_basis.transform(full_valid_raw)
            full_coef, full_fallback = _ridge_fit(
                x_full_train, response[train], nonlinear.ridge_alpha
            )
            full_prediction = _predict(
                x_full_valid, full_coef, True, bounds
            )
            diagnostic_rows.append(
                {
                    "decision_time": stage,
                    "fold": fold,
                    "variable": "ALL",
                    "channel": "full_treatment",
                    "training_n": len(train),
                    "validation_n": len(valid),
                    "raw_features": len(raw_names),
                    "expanded_features": len(full_basis.feature_names),
                    "constant_drops": full_basis.constant_drops,
                    "duplicate_drops": full_basis.duplicate_drops,
                    "ridge_fallback": full_fallback,
                }
            )

            for candidate in arrivals:
                reduced_names = [name for name in raw_names if name != candidate]
                reduced_train_raw = data.iloc[train][reduced_names].to_numpy(
                    dtype=float
                )
                reduced_valid_raw = data.iloc[valid][reduced_names].to_numpy(
                    dtype=float
                )
                reduced_basis = _fit_basis(reduced_train_raw, reduced_names)
                x_reduced_train = reduced_basis.transform(reduced_train_raw)
                x_reduced_valid = reduced_basis.transform(reduced_valid_raw)
                reduced_coef, reduced_fallback = _ridge_fit(
                    x_reduced_train, response[train], nonlinear.ridge_alpha
                )
                reduced_prediction = _predict(
                    x_reduced_valid, reduced_coef, True, bounds
                )
                transform_train, transform_valid = _candidate_transforms(
                    data.iloc[train][candidate].to_numpy(dtype=float),
                    data.iloc[valid][candidate].to_numpy(dtype=float),
                )
                transform_coef, transform_fallback = _ridge_fit(
                    x_reduced_train, transform_train, nonlinear.ridge_alpha
                )
                transform_prediction = _predict(
                    x_reduced_valid, transform_coef, False, bounds
                )
                item = storage[candidate]
                item["risk_difference"][valid] = np.square(
                    response[valid] - reduced_prediction
                ) - np.square(response[valid] - full_prediction)
                item["treatment_residual"][valid] = (
                    response[valid] - reduced_prediction
                )
                item["transform_residual"][valid, :] = (
                    transform_valid - transform_prediction
                )
                item["full_features"].append(len(full_basis.feature_names))
                item["reduced_features"].append(len(reduced_basis.feature_names))
                diagnostic_rows.append(
                    {
                        "decision_time": stage,
                        "fold": fold,
                        "variable": candidate,
                        "channel": "reduced_treatment_and_transform",
                        "training_n": len(train),
                        "validation_n": len(valid),
                        "raw_features": len(reduced_names),
                        "expanded_features": len(reduced_basis.feature_names),
                        "constant_drops": reduced_basis.constant_drops,
                        "duplicate_drops": reduced_basis.duplicate_drops,
                        "ridge_fallback": bool(
                            reduced_fallback or transform_fallback
                        ),
                    }
                )

        for candidate in arrivals:
            item = storage[candidate]
            risk = _risk_summary(item["risk_difference"], nonlinear)
            correlation, score_z, score_status = _conditional_score_summary(
                item["treatment_residual"],
                item["transform_residual"],
                config,
            )
            evidence_rows.append(
                {
                    "decision_time": stage,
                    "variable": candidate,
                    "nested_risk_increment": risk[0],
                    "nested_risk_se": risk[1],
                    "nested_risk_z": risk[2],
                    "nested_risk_status": risk[3],
                    "maximum_conditional_correlation": correlation,
                    "maximum_conditional_z": score_z,
                    "conditional_score_status": score_status,
                    "minimum_full_feature_count": min(item["full_features"]),
                    "minimum_reduced_feature_count": min(
                        item["reduced_features"]
                    ),
                }
            )

    evidence = pd.DataFrame(evidence_rows).sort_values(
        ["decision_time", "variable"]
    )
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values(
        ["decision_time", "fold", "channel", "variable"]
    )
    numeric = evidence.select_dtypes(include=[np.number])
    integrity = {
        "expected_evidence_rows": 10,
        "observed_evidence_rows": int(len(evidence)),
        "expected_diagnostic_rows": 65,
        "observed_diagnostic_rows": int(len(diagnostics)),
        "unique_evidence_keys": bool(
            not evidence.duplicated(["decision_time", "variable"]).any()
        ),
        "fold_coverage_minimum": int(fold_coverage.min()),
        "fold_coverage_maximum": int(fold_coverage.max()),
        "ridge_fallbacks": int(diagnostics["ridge_fallback"].sum()),
        "nonfinite_numeric_values": int((~np.isfinite(numeric)).sum().sum()),
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_evidence_rows"] == integrity["expected_evidence_rows"]
        and integrity["observed_diagnostic_rows"]
        == integrity["expected_diagnostic_rows"]
        and integrity["unique_evidence_keys"]
        and integrity["fold_coverage_minimum"] == 1
        and integrity["fold_coverage_maximum"] == 1
        and integrity["ridge_fallbacks"] == 0
        and integrity["nonfinite_numeric_values"] == 0
    )
    return evidence, diagnostics, integrity


def build_protected_role_records(
    evidence: pd.DataFrame,
    v2_roles: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    """Apply one prespecified rescue rule without weakening the V2 safe core."""
    if method not in PROTECTED_ROLE_METHODS:
        raise ValueError(f"unknown protected rescue method: {method}")
    arrivals = v2_roles.loc[v2_roles["source"].eq("learned_at_arrival")].copy()
    arrivals = arrivals.merge(
        evidence,
        on=["decision_time", "variable"],
        how="left",
        validate="one_to_one",
    )
    if arrivals["nested_risk_status"].isna().any():
        raise AssertionError("protected evidence does not cover all arrivals")
    lookup = {
        (int(row.decision_time), str(row.variable)): row
        for row in arrivals.itertuples(index=False)
    }

    rows: list[dict[str, object]] = []
    latest: dict[str, dict[str, object]] = {}
    for stage in range(3):
        for variable in stage_candidates()[stage]:
            if variable in latest:
                carried = latest[variable].copy()
                carried["decision_time"] = stage
                carried["source"] = "carried_forward"
                rows.append(carried)
                continue
            signal = lookup[(stage, variable)]
            base_role = str(signal.role)
            base_adjustment = base_role in {"C", "abstain"}
            eligible = bool(
                not base_adjustment
                and str(signal.treatment_signal) == "absent"
                and str(signal.outcome_signal) == "present"
            )
            risk_rescue = bool(
                eligible and str(signal.nested_risk_status) == "present"
            )
            residual_rescue = bool(
                eligible and str(signal.conditional_score_status) == "unsafe"
            )
            if method == "v3_protected_nested_risk_rescue":
                rescue = risk_rescue
                rescue_kind = "nested_risk_present" if rescue else "none"
            elif method == "v3_protected_residual_rescue":
                rescue = residual_rescue
                rescue_kind = "conditional_score_unsafe" if rescue else "none"
            else:
                rescue = risk_rescue or residual_rescue
                rescue_kind = (
                    "nested_risk_present"
                    if risk_rescue
                    else "conditional_score_unsafe"
                    if residual_rescue
                    else "none"
                )
            if rescue_kind == "nested_risk_present":
                role = "C"
                reason = "protected_core_nonlinear_risk_rescue"
            elif rescue_kind == "conditional_score_unsafe":
                role = "abstain"
                reason = "protected_core_conditional_score_rescue"
            else:
                role = base_role
                reason = "protected_v2_semantic_core"
            adjustment = bool(base_adjustment or rescue)
            if base_adjustment and not adjustment:
                raise AssertionError("protected rescue removed a V2 safe-core variable")
            record = {
                "method": method,
                "decision_time": stage,
                "variable": variable,
                "role": role,
                "adjustment_selected": adjustment,
                "abstain": role == "abstain",
                "role_is_derived_not_native": False,
                "source": "learned_at_arrival",
                "treatment_signal": str(signal.treatment_signal),
                "future_signal": str(signal.outcome_signal),
                "descendant_signal": str(signal.descendant_signal),
                "nested_risk_status": str(signal.nested_risk_status),
                "conditional_score_status": str(signal.conditional_score_status),
                "rescue_eligible": eligible,
                "rescue_applied": rescue,
                "rescue_kind": rescue_kind,
                "evidence": reason,
            }
            rows.append(record)
            latest[variable] = record.copy()
    output = pd.DataFrame(rows)
    expected = sum(len(stage_candidates()[stage]) for stage in range(3))
    if len(output) != expected:
        raise AssertionError("protected roles do not cover complete legal histories")
    if output.duplicated(["decision_time", "variable"]).any():
        raise AssertionError("duplicate protected role assignment")
    return output
