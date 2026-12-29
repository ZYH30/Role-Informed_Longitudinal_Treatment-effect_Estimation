"""Cross-fitted nonlinear evidence for V3 dynamic-role Stage 1.

This module is deliberately narrow: it audits treatment/future relevance for
history-valid variables at their arrival time.  It does not estimate a causal
effect and it never makes future covariates available to an earlier decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.roles.dynamic_role_learner import new_stage_candidates, stage_candidates


V3_ROLE_METHODS = (
    "v3_nonlinear_treatment",
    "v3_nonlinear_equivalence",
    "v3_nonlinear_causal_risk",
)


@dataclass(frozen=True)
class NonlinearEvidenceConfig:
    folds: int = 5
    ridge_alpha: float = 1.0
    binary_lower: float = 0.01
    binary_upper: float = 0.99
    present_margin: float = 5e-4
    present_z: float = 2.58
    equivalence_z: float = 1.645
    equivalence_margin: float = 5e-4
    residual_correlation_margin: float = 0.05
    residual_maximum_z: float = 2.58


@dataclass(frozen=True)
class _FoldBasis:
    raw_names: tuple[str, ...]
    raw_mean: np.ndarray
    raw_scale: np.ndarray
    feature_names_all: tuple[str, ...]
    involved_all: tuple[frozenset[str], ...]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    keep: np.ndarray
    constant_drops: int
    duplicate_drops: int

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, keep in zip(self.feature_names_all, self.keep) if keep
        )

    @property
    def involved(self) -> tuple[frozenset[str], ...]:
        return tuple(
            value for value, keep in zip(self.involved_all, self.keep) if keep
        )

    def _raw_standardized(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.raw_mean) / self.raw_scale

    def _generate(self, values: np.ndarray) -> np.ndarray:
        standardized = self._raw_standardized(values)
        columns: list[np.ndarray] = []
        for index in range(len(self.raw_names)):
            x = standardized[:, index]
            columns.extend(
                [
                    x,
                    np.square(x),
                    np.tanh(1.5 * x),
                    (x > 0.0).astype(float),
                    (np.abs(x) > 1.0).astype(float),
                ]
            )
        for left, right in combinations(range(len(self.raw_names)), 2):
            columns.append(standardized[:, left] * standardized[:, right])
        return np.column_stack(columns)

    def transform_all(self, values: np.ndarray) -> np.ndarray:
        generated = self._generate(values)
        return (generated - self.feature_mean) / self.feature_scale

    def transform(self, values: np.ndarray) -> np.ndarray:
        return self.transform_all(values)[:, self.keep]

    def candidate_main(self, values: np.ndarray, candidate: str) -> np.ndarray:
        transformed = self.transform_all(values)
        prefix = f"{candidate}::"
        indices = [
            index
            for index, name in enumerate(self.feature_names_all)
            if name.startswith(prefix)
        ]
        return transformed[:, indices]


def _feature_metadata(
    raw_names: list[str],
) -> tuple[tuple[str, ...], tuple[frozenset[str], ...]]:
    names: list[str] = []
    involved: list[frozenset[str]] = []
    suffixes = ("raw", "square", "tanh", "positive", "tail")
    for raw in raw_names:
        for suffix in suffixes:
            names.append(f"{raw}::{suffix}")
            involved.append(frozenset({raw}))
    for left, right in combinations(raw_names, 2):
        names.append(f"{left}*{right}")
        involved.append(frozenset({left, right}))
    return tuple(names), tuple(involved)


def _fit_basis(values: np.ndarray, raw_names: list[str]) -> _FoldBasis:
    values = np.asarray(values, dtype=float)
    raw_mean = values.mean(axis=0)
    raw_scale = values.std(axis=0)
    raw_scale = np.where(raw_scale > 1e-10, raw_scale, 1.0)
    temporary = _FoldBasis(
        tuple(raw_names),
        raw_mean,
        raw_scale,
        (),
        (),
        np.empty(0),
        np.empty(0),
        np.empty(0, dtype=bool),
        0,
        0,
    )
    generated = temporary._generate(values)
    names, involved = _feature_metadata(raw_names)
    feature_mean = generated.mean(axis=0)
    feature_scale_raw = generated.std(axis=0)
    nonconstant = feature_scale_raw > 1e-10
    feature_scale = np.where(nonconstant, feature_scale_raw, 1.0)
    standardized = (generated - feature_mean) / feature_scale

    keep = nonconstant.copy()
    seen: dict[bytes, int] = {}
    duplicate_drops = 0
    for index in range(standardized.shape[1]):
        if not keep[index]:
            continue
        signature = np.round(standardized[:, index], decimals=12).tobytes()
        if signature in seen:
            keep[index] = False
            duplicate_drops += 1
        else:
            seen[signature] = index
    if not keep.any():
        raise ValueError("nonlinear basis contains no nonconstant features")
    return _FoldBasis(
        tuple(raw_names),
        raw_mean,
        raw_scale,
        names,
        involved,
        feature_mean,
        feature_scale,
        keep,
        int((~nonconstant).sum()),
        duplicate_drops,
    )


def _ridge_fit(
    x: np.ndarray, y: np.ndarray, alpha: float
) -> tuple[np.ndarray, bool]:
    """Fit ridge with an exactly unpenalized intercept."""
    if alpha <= 0:
        raise ValueError("ridge alpha must be positive")
    design = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=float)])
    response = np.asarray(y, dtype=float)
    gram = design.T @ design
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    right = design.T @ response
    fallback = False
    try:
        coefficients = np.linalg.solve(gram + penalty, right)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.pinv(gram + penalty) @ right
        fallback = True
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("non-finite ridge coefficient")
    return coefficients, fallback


def _predict(
    x: np.ndarray,
    coefficients: np.ndarray,
    binary: bool,
    bounds: tuple[float, float],
) -> np.ndarray:
    prediction = coefficients[0] + x @ coefficients[1:]
    if binary:
        prediction = np.clip(prediction, bounds[0], bounds[1])
    return np.asarray(prediction, dtype=float)


def _candidate_ablated_prediction(
    x: np.ndarray,
    coefficients: np.ndarray,
    involved: tuple[frozenset[str], ...],
    candidate: str,
    binary: bool,
    bounds: tuple[float, float],
) -> tuple[np.ndarray, int]:
    mask = np.asarray([candidate in variables for variables in involved], dtype=bool)
    if not mask.any():
        raise AssertionError(f"candidate block missing from basis: {candidate}")
    ablated = coefficients.copy()
    if ablated.ndim == 1:
        ablated[1:][mask] = 0.0
    else:
        ablated[1:][mask, :] = 0.0
    return _predict(x, ablated, binary, bounds), int(mask.sum())


def _risk_summary(
    differences: np.ndarray, config: NonlinearEvidenceConfig
) -> tuple[float, float, float, str]:
    differences = np.asarray(differences, dtype=float)
    increment = float(differences.mean())
    standard_error = float(differences.std(ddof=1) / np.sqrt(len(differences)))
    if standard_error <= 1e-15:
        z_value = 0.0 if abs(increment) <= 1e-15 else float(
            np.sign(increment) * 1e12
        )
    else:
        z_value = float(increment / standard_error)
    if increment >= config.present_margin and z_value >= config.present_z:
        status = "present"
    elif (
        increment + config.equivalence_z * standard_error
        <= config.equivalence_margin
    ):
        status = "absent"
    else:
        status = "uncertain"
    return increment, standard_error, z_value, status


def _residual_moment_summary(
    residual: np.ndarray, transforms: np.ndarray
) -> tuple[float, float]:
    residual = np.asarray(residual, dtype=float)
    transforms = np.asarray(transforms, dtype=float)
    residual_scale = float(residual.std())
    if residual_scale <= 1e-12:
        return 0.0, 0.0
    residual_z = (residual - residual.mean()) / residual_scale
    max_correlation = 0.0
    max_z = 0.0
    for column in range(transforms.shape[1]):
        values = transforms[:, column]
        scale = float(values.std())
        if scale <= 1e-12:
            continue
        values_z = (values - values.mean()) / scale
        products = residual_z * values_z
        correlation = float(abs(products.mean()))
        product_se = float(products.std(ddof=1) / np.sqrt(len(products)))
        z_value = (
            correlation / product_se if product_se > 1e-15 else 1e12
        )
        max_correlation = max(max_correlation, correlation)
        max_z = max(max_z, float(abs(z_value)))
    return max_correlation, max_z


def nonlinear_role_evidence(
    data: pd.DataFrame,
    config: NonlinearEvidenceConfig,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Estimate cross-fitted arrival-time relevance and deletion evidence."""
    if config.folds < 2:
        raise ValueError("at least two evidence folds are required")
    if data["id"].duplicated().any():
        raise ValueError("one row per trajectory is required")
    required = {"id", "Y"}
    for stage, candidates in stage_candidates().items():
        required.update(candidates)
        required.add(f"A{stage}")
        required.add(f"L{stage + 1}")
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"nonlinear evidence data missing columns: {missing}")

    n = len(data)
    bounds = (config.binary_lower, config.binary_upper)
    evidence_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    fold_coverage = np.zeros((3, n), dtype=np.int8)

    for stage in range(3):
        candidates = stage_candidates()[stage]
        arrivals = new_stage_candidates()[stage]
        past_actions = [f"A{index}" for index in range(stage)]
        through_current_actions = [f"A{index}" for index in range(stage + 1)]
        treatment_names = candidates + past_actions
        future_names = candidates + through_current_actions
        treatment_y = data[f"A{stage}"].to_numpy(dtype=float)
        terminal_y = data["Y"].to_numpy(dtype=float)
        state_y = data[f"L{stage + 1}"].to_numpy(dtype=float)

        storage: dict[str, dict[str, object]] = {}
        for candidate in arrivals:
            storage[candidate] = {
                "treatment_d": np.empty(n),
                "terminal_d": np.empty(n),
                "state_d": np.empty(n),
                "residual": np.empty(n),
                "transforms": np.empty((n, 5)),
                "treatment_block_sizes": [],
                "future_block_sizes": [],
            }

        splitter = KFold(
            n_splits=config.folds,
            shuffle=True,
            random_state=seed + 10000 * stage,
        )
        for fold, (train, valid) in enumerate(splitter.split(data)):
            fold_coverage[stage, valid] += 1
            treatment_basis = _fit_basis(
                data.iloc[train][treatment_names].to_numpy(dtype=float),
                treatment_names,
            )
            x_t_train = treatment_basis.transform(
                data.iloc[train][treatment_names].to_numpy(dtype=float)
            )
            x_t_valid = treatment_basis.transform(
                data.iloc[valid][treatment_names].to_numpy(dtype=float)
            )
            treatment_coef, treatment_fallback = _ridge_fit(
                x_t_train, treatment_y[train], config.ridge_alpha
            )
            treatment_full = _predict(
                x_t_valid, treatment_coef, True, bounds
            )

            future_basis = _fit_basis(
                data.iloc[train][future_names].to_numpy(dtype=float),
                future_names,
            )
            x_f_train = future_basis.transform(
                data.iloc[train][future_names].to_numpy(dtype=float)
            )
            x_f_valid = future_basis.transform(
                data.iloc[valid][future_names].to_numpy(dtype=float)
            )
            future_response = np.column_stack([terminal_y[train], state_y[train]])
            future_coef, future_fallback = _ridge_fit(
                x_f_train, future_response, config.ridge_alpha
            )
            future_prediction = _predict(x_f_valid, future_coef, False, bounds)
            terminal_full = np.clip(
                future_prediction[:, 0], bounds[0], bounds[1]
            )
            state_full = future_prediction[:, 1]

            diagnostic_rows.extend(
                [
                    {
                        "decision_time": stage,
                        "fold": fold,
                        "channel": "treatment",
                        "training_n": len(train),
                        "validation_n": len(valid),
                        "raw_features": len(treatment_names),
                        "expanded_features": len(treatment_basis.feature_names),
                        "constant_drops": treatment_basis.constant_drops,
                        "duplicate_drops": treatment_basis.duplicate_drops,
                        "ridge_fallback": treatment_fallback,
                    },
                    {
                        "decision_time": stage,
                        "fold": fold,
                        "channel": "future_joint",
                        "training_n": len(train),
                        "validation_n": len(valid),
                        "raw_features": len(future_names),
                        "expanded_features": len(future_basis.feature_names),
                        "constant_drops": future_basis.constant_drops,
                        "duplicate_drops": future_basis.duplicate_drops,
                        "ridge_fallback": future_fallback,
                    },
                ]
            )

            for candidate in arrivals:
                treatment_ablated, t_block = _candidate_ablated_prediction(
                    x_t_valid,
                    treatment_coef,
                    treatment_basis.involved,
                    candidate,
                    True,
                    bounds,
                )
                terminal_ablated_raw, f_block = _candidate_ablated_prediction(
                    x_f_valid,
                    future_coef[:, 0],
                    future_basis.involved,
                    candidate,
                    True,
                    bounds,
                )
                state_ablated, f_state_block = _candidate_ablated_prediction(
                    x_f_valid,
                    future_coef[:, 1],
                    future_basis.involved,
                    candidate,
                    False,
                    bounds,
                )
                if f_block != f_state_block:
                    raise AssertionError("future response block sizes differ")
                item = storage[candidate]
                item["treatment_d"][valid] = np.square(
                    treatment_y[valid] - treatment_ablated
                ) - np.square(treatment_y[valid] - treatment_full)
                item["terminal_d"][valid] = np.square(
                    terminal_y[valid] - terminal_ablated_raw
                ) - np.square(terminal_y[valid] - terminal_full)
                item["state_d"][valid] = np.square(
                    state_y[valid] - state_ablated
                ) - np.square(state_y[valid] - state_full)
                item["residual"][valid] = treatment_y[valid] - treatment_ablated
                item["transforms"][valid, :] = treatment_basis.candidate_main(
                    data.iloc[valid][treatment_names].to_numpy(dtype=float),
                    candidate,
                )
                item["treatment_block_sizes"].append(t_block)
                item["future_block_sizes"].append(f_block)

        for candidate in arrivals:
            item = storage[candidate]
            treatment = _risk_summary(item["treatment_d"], config)
            terminal = _risk_summary(item["terminal_d"], config)
            state = _risk_summary(item["state_d"], config)
            if terminal[3] == "present" or state[3] == "present":
                future_status = "present"
            elif terminal[3] == "absent" and state[3] == "absent":
                future_status = "absent"
            else:
                future_status = "uncertain"
            maximum_correlation, maximum_moment_z = _residual_moment_summary(
                item["residual"], item["transforms"]
            )
            if treatment[3] != "absent":
                deletion_status = "uncertain"
            elif (
                maximum_correlation <= config.residual_correlation_margin
                and maximum_moment_z <= config.residual_maximum_z
            ):
                deletion_status = "safe"
            else:
                deletion_status = "unsafe"
            evidence_rows.append(
                {
                    "decision_time": stage,
                    "variable": candidate,
                    "treatment_risk_increment": treatment[0],
                    "treatment_risk_se": treatment[1],
                    "treatment_risk_z": treatment[2],
                    "treatment_status": treatment[3],
                    "terminal_risk_increment": terminal[0],
                    "terminal_risk_se": terminal[1],
                    "terminal_risk_z": terminal[2],
                    "terminal_status": terminal[3],
                    "state_risk_increment": state[0],
                    "state_risk_se": state[1],
                    "state_risk_z": state[2],
                    "state_status": state[3],
                    "future_status": future_status,
                    "maximum_residual_correlation": maximum_correlation,
                    "maximum_residual_moment_z": maximum_moment_z,
                    "deletion_risk_status": deletion_status,
                    "minimum_treatment_block_size": min(
                        item["treatment_block_sizes"]
                    ),
                    "minimum_future_block_size": min(item["future_block_sizes"]),
                }
            )

    evidence = pd.DataFrame(evidence_rows).sort_values(
        ["decision_time", "variable"]
    )
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values(
        ["decision_time", "fold", "channel"]
    )
    integrity = {
        "expected_evidence_rows": 10,
        "observed_evidence_rows": int(len(evidence)),
        "unique_evidence_keys": bool(
            not evidence.duplicated(["decision_time", "variable"]).any()
        ),
        "fold_coverage_minimum": int(fold_coverage.min()),
        "fold_coverage_maximum": int(fold_coverage.max()),
        "ridge_fallbacks": int(diagnostics["ridge_fallback"].sum()),
        "nonfinite_numeric_values": int(
            (~np.isfinite(evidence.select_dtypes(include=[np.number]))).sum().sum()
        ),
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_evidence_rows"] == integrity["expected_evidence_rows"]
        and integrity["unique_evidence_keys"]
        and integrity["fold_coverage_minimum"] == 1
        and integrity["fold_coverage_maximum"] == 1
        and integrity["ridge_fallbacks"] == 0
        and integrity["nonfinite_numeric_values"] == 0
    )
    return evidence, diagnostics, integrity


def _assign_role(
    treatment_status: str,
    future_status: str,
    descendant_status: str,
    baseline: bool,
) -> tuple[str, str]:
    if treatment_status == "uncertain" or future_status == "uncertain":
        return "abstain", "uncertain_treatment_or_future_signal"
    if treatment_status == "present" and future_status == "present":
        return "C", "treatment_and_future_relevant"
    if treatment_status == "present" and future_status == "absent":
        return "E", "instrument_like"
    if treatment_status == "absent" and future_status == "absent":
        return "E", "irrelevant"
    if baseline:
        return "S", "baseline_outcome_precision"
    if descendant_status == "uncertain":
        return "abstain", "uncertain_prior_treatment_descendant"
    if descendant_status == "present":
        return "E", "treatment_induced_or_collider_risk"
    return "S", "outcome_precision"


def build_v3_role_records(
    evidence: pd.DataFrame,
    v2_roles: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    """Apply one frozen V3 role rule and carry arrival roles forward."""
    if method not in V3_ROLE_METHODS:
        raise ValueError(f"unknown V3 role method: {method}")
    arrivals = v2_roles.loc[v2_roles["source"].eq("learned_at_arrival")].copy()
    arrivals = arrivals.merge(
        evidence,
        on=["decision_time", "variable"],
        how="left",
        validate="one_to_one",
    )
    if arrivals["treatment_status"].isna().any():
        raise AssertionError("V3 evidence does not cover all arrival variables")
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
            nonlinear_treatment = str(signal.treatment_status)
            if method == "v3_nonlinear_treatment":
                treatment_status = (
                    "present" if nonlinear_treatment == "present" else "absent"
                )
                future_status = str(signal.outcome_signal)
            else:
                treatment_status = nonlinear_treatment
                future_status = str(signal.future_status)
            descendant_status = (
                str(signal.descendant_signal) if stage > 0 else "absent"
            )
            role, reason = _assign_role(
                treatment_status,
                future_status,
                descendant_status,
                baseline=stage == 0,
            )
            if (
                method == "v3_nonlinear_causal_risk"
                and treatment_status == "absent"
                and role != "C"
                and str(signal.deletion_risk_status) != "safe"
            ):
                role = "abstain"
                reason = "deletion_risk_not_safe"
            record = {
                "method": method,
                "decision_time": stage,
                "variable": variable,
                "role": role,
                "adjustment_selected": role in {"C", "abstain"},
                "abstain": role == "abstain",
                "role_is_derived_not_native": False,
                "source": "learned_at_arrival",
                "treatment_signal": treatment_status,
                "future_signal": future_status,
                "descendant_signal": descendant_status,
                "deletion_risk_status": str(signal.deletion_risk_status),
                "evidence": reason,
            }
            rows.append(record)
            latest[variable] = record.copy()
    output = pd.DataFrame(rows)
    expected = sum(len(stage_candidates()[stage]) for stage in range(3))
    if len(output) != expected:
        raise AssertionError("V3 role records do not cover the complete legal history")
    if output.duplicated(["decision_time", "variable"]).any():
        raise AssertionError("duplicate V3 role assignment")
    return output
