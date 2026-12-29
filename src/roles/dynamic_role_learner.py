"""Auditable history-only role prototype for the frozen longitudinal DGP.

The learner is intentionally simple. It converts bootstrap-stable conditional
association signals plus a prior-treatment-descendant audit into C/S/E or
abstain decisions. It is a benchmark prototype, not a general identification
algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


ROLE_CLASSES = ("C", "S", "E")


@dataclass(frozen=True)
class RoleThresholds:
    t_statistic: float = 2.58
    present_probability: float = 0.80
    absent_probability: float = 0.20
    forced_probability: float = 0.50


def stage_candidates() -> dict[int, list[str]]:
    return {
        0: ["C", "S", "L0", "Z0"],
        1: ["C", "S", "L0", "Z0", "L1", "Z1", "K1"],
        2: [
            "C",
            "S",
            "L0",
            "Z0",
            "L1",
            "Z1",
            "K1",
            "L2",
            "Z2",
            "K2",
        ],
    }


def new_stage_candidates() -> dict[int, list[str]]:
    return {0: ["C", "S", "L0", "Z0"], 1: ["L1", "Z1", "K1"], 2: ["L2", "Z2", "K2"]}


def treatment_history(stage: int) -> list[str]:
    return [f"A{index}" for index in range(stage)]


def _design(data: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = data[columns].to_numpy(dtype=float) if columns else np.empty((len(data), 0))
    return np.column_stack([np.ones(len(data)), values])


def _ols_t_statistics(
    data: pd.DataFrame, outcome: str, predictors: list[str]
) -> dict[str, float]:
    """Return classical working-model t statistics using a pseudoinverse."""
    x = _design(data, predictors)
    y = data[outcome].to_numpy(dtype=float)
    coefficients, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ coefficients
    degrees = max(len(y) - x.shape[1], 1)
    sigma_squared = float(residual @ residual / degrees)
    covariance = sigma_squared * np.linalg.pinv(x.T @ x)
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = coefficients / standard_error
    statistic = np.where(np.isfinite(statistic), statistic, 0.0)
    return {name: float(statistic[index + 1]) for index, name in enumerate(predictors)}


def _signal_status(
    probability: float, forced: bool, thresholds: RoleThresholds
) -> str:
    if forced:
        return "present" if probability >= thresholds.forced_probability else "absent"
    if probability >= thresholds.present_probability:
        return "present"
    if probability <= thresholds.absent_probability:
        return "absent"
    return "uncertain"


def _assign_role(
    treatment_status: str,
    outcome_status: str,
    descendant_status: str,
    baseline: bool,
) -> tuple[str, str]:
    if treatment_status == "uncertain" or outcome_status == "uncertain":
        return "abstain", "uncertain_treatment_or_outcome_signal"
    if treatment_status == "present" and outcome_status == "present":
        return "C", "treatment_and_outcome_relevant"
    if treatment_status == "present" and outcome_status == "absent":
        return "E", "instrument_like"
    if treatment_status == "absent" and outcome_status == "absent":
        return "E", "irrelevant"
    if baseline:
        return "S", "baseline_outcome_precision"
    if descendant_status == "uncertain":
        return "abstain", "uncertain_prior_treatment_descendant"
    if descendant_status == "present":
        return "E", "treatment_induced_or_collider_risk"
    return "S", "outcome_precision"


def _bootstrap_signals(
    data: pd.DataFrame,
    stage: int,
    bootstraps: int,
    rng: np.random.Generator,
    thresholds: RoleThresholds,
) -> dict[str, dict[str, float]]:
    candidates = stage_candidates()[stage]
    new_candidates = new_stage_candidates()[stage]
    treatment_predictors = candidates + treatment_history(stage)
    outcome_predictors = candidates + [f"A{index}" for index in range(stage + 1)]
    counts = {
        variable: {
            "treatment": 0.0,
            "terminal_outcome": 0.0,
            "next_state": 0.0,
            "future": 0.0,
            "descendant": 0.0,
        }
        for variable in new_candidates
    }
    full_treatment = _ols_t_statistics(data, f"A{stage}", treatment_predictors)
    full_outcome = _ols_t_statistics(data, "Y", outcome_predictors)
    full_state = _ols_t_statistics(data, f"L{stage + 1}", outcome_predictors)
    full_descendant: dict[str, float] = {}
    prior_predictors = stage_candidates().get(stage - 1, []) + treatment_history(stage + 1)
    if stage > 0:
        for variable in new_candidates:
            full_descendant[variable] = _ols_t_statistics(
                data, variable, prior_predictors
            )[f"A{stage - 1}"]

    for _ in range(bootstraps):
        indices = rng.integers(0, len(data), size=len(data))
        sample = data.iloc[indices]
        treatment_statistics = _ols_t_statistics(
            sample, f"A{stage}", treatment_predictors
        )
        outcome_statistics = _ols_t_statistics(sample, "Y", outcome_predictors)
        state_statistics = _ols_t_statistics(
            sample, f"L{stage + 1}", outcome_predictors
        )
        descendant_statistics: dict[str, float] = {}
        if stage > 0:
            for variable in new_candidates:
                descendant_statistics[variable] = _ols_t_statistics(
                    sample, variable, prior_predictors
                )[f"A{stage - 1}"]
        for variable in new_candidates:
            counts[variable]["treatment"] += float(
                abs(treatment_statistics[variable]) >= thresholds.t_statistic
            )
            terminal_signal = abs(outcome_statistics[variable]) >= thresholds.t_statistic
            state_signal = abs(state_statistics[variable]) >= thresholds.t_statistic
            counts[variable]["terminal_outcome"] += float(terminal_signal)
            counts[variable]["next_state"] += float(state_signal)
            counts[variable]["future"] += float(terminal_signal or state_signal)
            if stage > 0:
                counts[variable]["descendant"] += float(
                    abs(descendant_statistics[variable]) >= thresholds.t_statistic
                )

    output: dict[str, dict[str, float]] = {}
    for variable in new_candidates:
        output[variable] = {
            "treatment_probability": counts[variable]["treatment"] / bootstraps,
            "outcome_probability": counts[variable]["future"] / bootstraps,
            "terminal_outcome_probability": counts[variable]["terminal_outcome"] / bootstraps,
            "next_state_probability": counts[variable]["next_state"] / bootstraps,
            "descendant_probability": (
                counts[variable]["descendant"] / bootstraps if stage > 0 else 0.0
            ),
            "full_treatment_t": full_treatment[variable],
            "full_outcome_t": full_outcome[variable],
            "full_state_t": full_state[variable],
            "full_descendant_t": full_descendant.get(variable, 0.0),
        }
    return output


def learn_dynamic_roles(
    data: pd.DataFrame,
    bootstraps: int = 20,
    seed: int = 20260827,
    forced: bool = False,
    thresholds: RoleThresholds | None = None,
) -> pd.DataFrame:
    """Learn stage-specific roles without exposing future candidate variables."""
    if bootstraps <= 0:
        raise ValueError("bootstraps must be positive")
    thresholds = thresholds or RoleThresholds()
    required = {"id", "Y"}
    for stage, candidates in stage_candidates().items():
        required.update(candidates)
        required.add(f"A{stage}")
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"role discovery data missing columns: {missing}")
    if data["id"].duplicated().any():
        raise ValueError("role discovery requires one row per subject")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    latest: dict[str, dict[str, object]] = {}
    for stage in range(3):
        signals = _bootstrap_signals(data, stage, bootstraps, rng, thresholds)
        for variable in stage_candidates()[stage]:
            if variable in latest:
                carried = latest[variable].copy()
                carried.update(
                    {
                        "decision_time": stage,
                        "source": "carried_forward",
                        "temporal_status": "observed_history",
                    }
                )
                rows.append(carried)
                continue
            signal = signals[variable]
            treatment_status = _signal_status(
                signal["treatment_probability"], forced, thresholds
            )
            outcome_status = _signal_status(
                signal["outcome_probability"], forced, thresholds
            )
            descendant_status = _signal_status(
                signal["descendant_probability"], forced, thresholds
            ) if stage > 0 else "absent"
            role, reason = _assign_role(
                treatment_status,
                outcome_status,
                descendant_status,
                baseline=stage == 0,
            )
            probabilities = [
                signal["treatment_probability"],
                signal["outcome_probability"],
            ]
            if stage > 0 and treatment_status == "absent" and outcome_status == "present":
                probabilities.append(signal["descendant_probability"])
            confidence = min(max(value, 1.0 - value) for value in probabilities)
            record: dict[str, object] = {
                "decision_time": stage,
                "variable": variable,
                "role": role,
                "confidence": confidence,
                "source": "learned_at_arrival",
                "temporal_status": "baseline" if stage == 0 else "newly_observed_history",
                "treatment_signal": treatment_status,
                "outcome_signal": outcome_status,
                "descendant_signal": descendant_status,
                "treatment_selection_probability": signal["treatment_probability"],
                "outcome_selection_probability": signal["outcome_probability"],
                "terminal_outcome_selection_probability": signal[
                    "terminal_outcome_probability"
                ],
                "next_state_selection_probability": signal["next_state_probability"],
                "descendant_selection_probability": signal["descendant_probability"],
                "full_treatment_t": signal["full_treatment_t"],
                "full_outcome_t": signal["full_outcome_t"],
                "full_state_t": signal["full_state_t"],
                "full_descendant_t": signal["full_descendant_t"],
                "evidence": reason,
                "allowed_adjustment": role == "C",
                "allowed_outcome_q": role in {"C", "S"},
                "allowed_reference_propensity": treatment_status == "present",
                "allowed_policy_state": False,
                "abstention_reason": reason if role == "abstain" else "",
            }
            rows.append(record)
            latest[variable] = record.copy()
        for action in treatment_history(stage):
            rows.append(
                {
                    "decision_time": stage,
                    "variable": action,
                    "role": "treatment_history",
                    "confidence": 1.0,
                    "source": "temporal_contract",
                    "temporal_status": "past_action",
                    "treatment_signal": "not_relearned",
                    "outcome_signal": "not_relearned",
                    "descendant_signal": "not_applicable",
                    "treatment_selection_probability": np.nan,
                    "outcome_selection_probability": np.nan,
                    "terminal_outcome_selection_probability": np.nan,
                    "next_state_selection_probability": np.nan,
                    "descendant_selection_probability": np.nan,
                    "full_treatment_t": np.nan,
                    "full_outcome_t": np.nan,
                    "full_state_t": np.nan,
                    "full_descendant_t": np.nan,
                    "evidence": "fixed_treatment_history",
                    "allowed_adjustment": True,
                    "allowed_outcome_q": True,
                    "allowed_reference_propensity": True,
                    "allowed_policy_state": False,
                    "abstention_reason": "",
                }
            )
    return pd.DataFrame(rows)


def role_q_features(roles: pd.DataFrame) -> dict[int, list[str]]:
    output: dict[int, list[str]] = {}
    for stage, group in roles.groupby("decision_time", sort=True):
        selected = group.loc[group["allowed_outcome_q"], "variable"].tolist()
        allowed = set(stage_candidates()[int(stage)] + treatment_history(int(stage)))
        if not set(selected).issubset(allowed):
            raise AssertionError("role learner selected a future or unavailable Q variable")
        output[int(stage)] = selected
    return output


def role_adjustment_features(roles: pd.DataFrame) -> dict[int, list[str]]:
    """Return C roles plus fixed treatment history for propensity adjustment."""
    output: dict[int, list[str]] = {}
    for stage, group in roles.groupby("decision_time", sort=True):
        selected = group.loc[
            group["allowed_adjustment"] | group["role"].eq("treatment_history"),
            "variable",
        ].tolist()
        allowed = set(stage_candidates()[int(stage)] + treatment_history(int(stage)))
        if not set(selected).issubset(allowed):
            raise AssertionError("role learner selected a future adjustment variable")
        output[int(stage)] = selected
    return output


def role_recovery(learned: pd.DataFrame, truth: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    truth_roles = truth.loc[truth["role"].isin(ROLE_CLASSES)].copy()
    merged = truth_roles.merge(
        learned[["decision_time", "variable", "role"]],
        on=["decision_time", "variable"],
        how="left",
        validate="one_to_one",
        suffixes=("_truth", "_predicted"),
    )
    if merged["role_predicted"].isna().any():
        raise AssertionError("learned roles did not cover every oracle candidate")
    class_rows: list[dict[str, object]] = []
    for role in ROLE_CLASSES:
        truth_positive = merged["role_truth"].eq(role)
        predicted_positive = merged["role_predicted"].eq(role)
        true_positive = int((truth_positive & predicted_positive).sum())
        precision = true_positive / int(predicted_positive.sum()) if predicted_positive.any() else 0.0
        recall = true_positive / int(truth_positive.sum()) if truth_positive.any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        class_rows.append(
            {
                "role": role,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(truth_positive.sum()),
                "predicted_n": int(predicted_positive.sum()),
            }
        )
    by_class = pd.DataFrame(class_rows)
    summary = {
        "macro_f1": float(by_class["f1"].mean()),
        "accuracy": float(merged["role_truth"].eq(merged["role_predicted"]).mean()),
        "abstention_rate": float(merged["role_predicted"].eq("abstain").mean()),
        "history_only_violations": 0.0,
    }
    return by_class, summary
