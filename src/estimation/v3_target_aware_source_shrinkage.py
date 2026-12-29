"""History-safe, target-aware source shrinkage for V3 Stage 5C.2B.

The frozen history-additive g-formula is fitted at two endpoints: target-only
and target plus a source that has already passed source qualification.  A
one-dimensional convex blend is chosen with a target-local residual/variance
proxy and an anchor brake.  This module never decides whether a source is
identifiable; a caller must enforce PASS/UNCERTAIN/FAIL before supplying an
auxiliary source.

The trajectory-ratio calculation is used only to tune the nuisance blend.  It
does not alter the fixed stochastic intervention or the final g-formula
estimand.  ``U_hidden`` and Monte Carlo truth are neither required nor read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.estimation.v3_history_retentive_gformula import (
    OBSERVED_TERMINAL_HISTORY,
    _terminal_value,
    fit_history_retentive_gformula,
    history_retentive_policy_contrast,
)
from src.estimation.v3_oracle_nested_q import fixed_policy_probability
from src.estimation.v3_targeted_nuisance import (
    NonlinearBasis,
    fit_nonlinear_basis,
)


HISTORY_MODE = "history_additive_shared"
METHOD_ADAPTIVE = "hs_tabs_adaptive"
METHOD_ANCHOR = "history_full_borrow_anchor"
METHOD_TARGET = "history_target_only"


@dataclass(frozen=True)
class BehaviorStageModel:
    """One history-valid treatment mechanism used only in target-risk scoring."""

    stage: int
    raw_names: tuple[str, ...]
    basis: NonlinearBasis
    regression: LogisticRegression


def _require_observed_history(data: pd.DataFrame) -> None:
    required = {
        "C",
        "S",
        "L0",
        "A0",
        "L1",
        "A1",
        "L2",
        "A2",
        "Y",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"history-safe shrinkage missing columns: {missing}")


def _behavior_names(stage: int) -> tuple[list[str], set[str]]:
    """Return an admissible pre-action panel; treatment-induced K is excluded."""
    if stage not in (0, 1, 2):
        raise ValueError("behavior stage must be 0, 1, or 2")
    names = ["C", *[f"L{index}" for index in range(stage + 1)]]
    names.extend(f"A{index}" for index in range(stage))
    names.append(f"Z{stage}")
    passthrough = {f"A{index}" for index in range(stage)} | {f"Z{stage}"}
    return names, passthrough


def _behavior_raw(data: pd.DataFrame, stage: int) -> tuple[np.ndarray, list[str], set[str]]:
    names, passthrough = _behavior_names(stage)
    missing = sorted(set(names).difference(data.columns))
    if missing:
        raise ValueError(f"behavior stage {stage} missing columns: {missing}")
    return data[names].to_numpy(dtype=float), names, passthrough


def fit_behavior_stage(
    data: pd.DataFrame,
    stage: int,
    config: dict[str, Any],
    seed: int,
) -> tuple[BehaviorStageModel, dict[str, Any]]:
    """Fit a nonlinear but history-valid behavior model for one decision time."""
    raw, names, passthrough = _behavior_raw(data, stage)
    action = data[f"A{stage}"].to_numpy(dtype=int)
    if np.unique(action).size != 2:
        raise ValueError(f"behavior stage {stage} has a constant action")
    basis = fit_nonlinear_basis(raw, names, passthrough=passthrough)
    design = basis.transform(raw)
    regression = LogisticRegression(
        penalty="l2",
        C=float(config["behavior_logistic_c"]),
        solver="lbfgs",
        max_iter=int(config["behavior_max_iter"]),
        tol=float(config["behavior_tolerance"]),
        random_state=int(seed) % (2**32),
    )
    regression.fit(design, action)
    probability = regression.predict_proba(design)[:, 1]
    diagnostic = {
        "stage": int(stage),
        "feature_names": "|".join(names),
        "feature_count": int(design.shape[1]),
        "history_only": True,
        "contains_treatment_induced_k": False,
        "training_log_loss": float(
            log_loss(action, np.clip(probability, 1e-12, 1.0 - 1e-12), labels=[0, 1])
        ),
        "training_brier": float(brier_score_loss(action, probability)),
        "converged": bool(regression.n_iter_[0] < regression.max_iter),
    }
    return BehaviorStageModel(stage, tuple(names), basis, regression), diagnostic


def predict_behavior_probability(
    model: BehaviorStageModel, data: pd.DataFrame
) -> np.ndarray:
    raw, names, _ = _behavior_raw(data, model.stage)
    if tuple(names) != model.raw_names:
        raise AssertionError("behavior feature order changed between fit and prediction")
    probability = model.regression.predict_proba(model.basis.transform(raw))[:, 1]
    if np.any(~np.isfinite(probability)):
        raise FloatingPointError("nonfinite behavior probability")
    return probability


def crossfit_policy_ratio_weights(
    target: pd.DataFrame,
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Construct cross-fitted raw and score-only policy trajectory ratios."""
    _require_observed_history(target)
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid behavior cross-fit assignments")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0.0:
        raise ValueError("target-risk scoring requires two positive deltas")
    behavior = np.full((len(target), 3), np.nan, dtype=float)
    rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        for stage in range(3):
            model, diagnostic = fit_behavior_stage(
                target.iloc[train],
                stage,
                config,
                int(seed) + 10000 * fold + 100 * stage,
            )
            probability = predict_behavior_probability(model, target.iloc[valid])
            behavior[valid, stage] = probability
            action = target.iloc[valid][f"A{stage}"].to_numpy(dtype=int)
            rows.append(
                {
                    "fold": fold,
                    "stage": stage,
                    "training_rows": int(len(train)),
                    "validation_rows": int(len(valid)),
                    "validation_log_loss": float(
                        log_loss(
                            action,
                            np.clip(probability, 1e-12, 1.0 - 1e-12),
                            labels=[0, 1],
                        )
                    ),
                    "validation_brier": float(brier_score_loss(action, probability)),
                    **diagnostic,
                }
            )
    if np.any(~np.isfinite(behavior)):
        raise FloatingPointError("missing cross-fitted behavior probability")

    floor = float(config["behavior_probability_floor"])
    if not 0.0 < floor < 0.5:
        raise ValueError("behavior probability floor must lie in (0, 0.5)")
    behavior = np.clip(behavior, floor, 1.0 - floor)
    actions = target[["A0", "A1", "A2"]].to_numpy(dtype=int)
    c = target["C"].to_numpy(dtype=float)
    raw_weights: dict[float, np.ndarray] = {}
    score_weights: dict[float, np.ndarray] = {}
    cap = float(config["score_weight_cap"])
    if cap <= 0.0:
        raise ValueError("score weight cap must be positive")
    for delta in delta_values:
        cumulative = np.ones(len(target), dtype=float)
        for stage in range(3):
            current_l = target[f"L{stage}"].to_numpy(dtype=float)
            previous_a = (
                np.zeros(len(target), dtype=float)
                if stage == 0
                else target[f"A{stage - 1}"].to_numpy(dtype=float)
            )
            intervention = fixed_policy_probability(
                c, current_l, previous_a, policy, float(delta)
            )
            q_observed = np.where(actions[:, stage] == 1, intervention, 1.0 - intervention)
            g_observed = np.where(
                actions[:, stage] == 1,
                behavior[:, stage],
                1.0 - behavior[:, stage],
            )
            cumulative *= q_observed / g_observed
        if np.any(~np.isfinite(cumulative)) or np.any(cumulative <= 0.0):
            raise FloatingPointError("invalid raw trajectory ratio")
        raw_weights[delta] = cumulative
        scored = np.minimum(cumulative, cap)
        scored /= float(np.mean(scored))
        score_weights[delta] = scored

    raw_all = np.concatenate([raw_weights[delta] for delta in delta_values])
    summary = {
        "raw": raw_weights,
        "score": score_weights,
        "contrast": score_weights[delta_values[1]] - score_weights[delta_values[0]],
        "raw_weight_p99": float(np.quantile(raw_all, 0.99)),
        "raw_weight_max": float(np.max(raw_all)),
        "capped_weight_fraction": float(np.mean(raw_all > cap)),
        "score_weight_cap": cap,
        "deltas": tuple(delta_values),
    }
    return summary, pd.DataFrame(rows)


def natural_outcome_probability(model: Any, data: pd.DataFrame) -> np.ndarray:
    """Predict observed-path terminal outcome without accessing ``Y``."""
    required = {*OBSERVED_TERMINAL_HISTORY, "A0", "A1", "A2"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"natural outcome prediction missing columns: {missing}")
    zeros = np.zeros(len(data), dtype=float)
    probability = _terminal_value(
        model,
        data["C"].to_numpy(dtype=float),
        data["S"].to_numpy(dtype=float),
        data["L0"].to_numpy(dtype=float),
        data["L1"].to_numpy(dtype=float),
        data["L2"].to_numpy(dtype=float),
        data["A0"].to_numpy(dtype=float),
        data["A1"].to_numpy(dtype=float),
        data["A2"].to_numpy(dtype=float),
        zeros,
    )
    if np.any(~np.isfinite(probability)):
        raise FloatingPointError("nonfinite natural outcome probability")
    return probability


def _risk_components(
    alpha: float,
    y: np.ndarray,
    target_contrast: np.ndarray,
    pooled_contrast: np.ndarray,
    target_natural: np.ndarray,
    pooled_natural: np.ndarray,
    weight_contrast: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    alpha = float(alpha)
    contrast = target_contrast + alpha * (pooled_contrast - target_contrast)
    natural = target_natural + alpha * (pooled_natural - target_natural)
    correction = weight_contrast * (y - natural)
    score = contrast + correction
    bias_proxy = float(np.mean(correction))
    score_variance = float(np.var(score, ddof=0))
    risk = bias_proxy**2 + score_variance / len(y)
    probability = np.clip(natural, 1e-12, 1.0 - 1e-12)
    return (
        {
            "alpha": alpha,
            "bias_proxy": bias_proxy,
            "absolute_bias_proxy": abs(bias_proxy),
            "influence_proxy_variance": score_variance,
            "target_risk": float(risk),
            "natural_log_loss": float(log_loss(y, probability, labels=[0, 1])),
            "natural_brier": float(brier_score_loss(y, probability)),
            "mean_policy_contrast": float(np.mean(contrast)),
        },
        correction,
        score,
    )


def _risk_influence(
    correction: np.ndarray, score: np.ndarray, bias_proxy: float
) -> np.ndarray:
    """Delta-method influence proxy for B^2 + Var(Z)/n."""
    centered_score = score - float(np.mean(score))
    score_variance = float(np.mean(np.square(centered_score)))
    n = len(score)
    return (
        2.0 * float(bias_proxy) * (correction - float(bias_proxy))
        + (np.square(centered_score) - score_variance) / n
    )


def select_target_aware_source_alpha(
    y: np.ndarray,
    target_contrast: np.ndarray,
    pooled_contrast: np.ndarray,
    target_natural: np.ndarray,
    pooled_natural: np.ndarray,
    weight_contrast: np.ndarray,
    assignments: np.ndarray,
    raw_weight_p99: float,
    raw_weight_max: float,
    capped_weight_fraction: float,
    fits_converged: bool,
    config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Choose a convex source coefficient with a full-borrowing anchor brake."""
    arrays = [
        np.asarray(value, dtype=float)
        for value in (
            y,
            target_contrast,
            pooled_contrast,
            target_natural,
            pooled_natural,
            weight_contrast,
        )
    ]
    lengths = {len(value) for value in arrays}
    if len(lengths) != 1 or next(iter(lengths)) < 3:
        raise ValueError("target-risk arrays must have one common length >=3")
    if any(np.any(~np.isfinite(value)) for value in arrays):
        raise FloatingPointError("nonfinite target-risk input")
    y, target_contrast, pooled_contrast, target_natural, pooled_natural, weight_contrast = arrays
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(y) or np.any(assignments < 0):
        raise ValueError("invalid target-risk fold assignments")
    n = len(y)

    u0 = weight_contrast * (y - target_natural)
    du = -weight_contrast * (pooled_natural - target_natural)
    z0 = target_contrast + u0
    dz = (pooled_contrast - target_contrast) + du
    b0 = float(np.mean(u0))
    db = float(np.mean(du))
    z0_centered = z0 - float(np.mean(z0))
    dz_centered = dz - float(np.mean(dz))
    variance0 = float(np.mean(np.square(z0_centered)))
    covariance = float(np.mean(z0_centered * dz_centered))
    variance_delta = float(np.mean(np.square(dz_centered)))
    linear = 2.0 * b0 * db + 2.0 * covariance / n
    quadratic = db**2 + variance_delta / n
    tolerance = float(config["numeric_tolerance"])
    candidates = [0.0, 1.0]
    if quadratic > tolerance:
        candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))
    evaluated = []
    for value in sorted(set(candidates)):
        components, correction, score = _risk_components(
            value,
            y,
            target_contrast,
            pooled_contrast,
            target_natural,
            pooled_natural,
            weight_contrast,
        )
        evaluated.append((components, correction, score))
    best_components, best_correction, best_score = min(
        evaluated, key=lambda item: (item[0]["target_risk"], -item[0]["alpha"])
    )
    anchor_components, anchor_correction, anchor_score = next(
        item for item in evaluated if np.isclose(item[0]["alpha"], 1.0)
    )
    analytic_alpha = float(best_components["alpha"])
    improvement = float(
        anchor_components["target_risk"] - best_components["target_risk"]
    )
    improvement_if = _risk_influence(
        anchor_correction, anchor_score, anchor_components["bias_proxy"]
    ) - _risk_influence(
        best_correction, best_score, best_components["bias_proxy"]
    )
    improvement_se = float(np.std(improvement_if, ddof=1) / np.sqrt(n))
    lower = improvement - float(config["one_sided_z"]) * improvement_se

    improving_folds = 0
    fold_rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        mask = assignments == fold
        best_fold, _, _ = _risk_components(
            analytic_alpha,
            y[mask],
            target_contrast[mask],
            pooled_contrast[mask],
            target_natural[mask],
            pooled_natural[mask],
            weight_contrast[mask],
        )
        anchor_fold, _, _ = _risk_components(
            1.0,
            y[mask],
            target_contrast[mask],
            pooled_contrast[mask],
            target_natural[mask],
            pooled_natural[mask],
            weight_contrast[mask],
        )
        fold_improvement = float(
            anchor_fold["target_risk"] - best_fold["target_risk"]
        )
        improving_folds += int(fold_improvement > tolerance)
        fold_rows.append(
            {
                "row_type": "fold_direction",
                "label": f"fold_{fold}",
                "fold": fold,
                "alpha": analytic_alpha,
                "target_risk": float(best_fold["target_risk"]),
                "anchor_target_risk": float(anchor_fold["target_risk"]),
                "risk_improvement_vs_anchor": fold_improvement,
            }
        )

    alpha_evidence = analytic_alpha <= float(config["departure_alpha_upper"])
    uncertainty_evidence = lower > 0.0
    fold_evidence = improving_folds >= int(config["minimum_improving_folds"])
    bias_evidence = best_components["absolute_bias_proxy"] <= (
        anchor_components["absolute_bias_proxy"]
        + float(config["bias_proxy_tolerance"])
        + tolerance
    )
    weight_evidence = (
        float(raw_weight_p99) <= float(config["maximum_raw_weight_p99"])
        and float(capped_weight_fraction)
        <= float(config["maximum_capped_weight_fraction"])
    )
    departure = bool(
        alpha_evidence
        and uncertainty_evidence
        and fold_evidence
        and bias_evidence
        and weight_evidence
        and bool(fits_converged)
    )
    selected_alpha = analytic_alpha if departure else 1.0
    selected_components, _, _ = _risk_components(
        selected_alpha,
        y,
        target_contrast,
        pooled_contrast,
        target_natural,
        pooled_natural,
        weight_contrast,
    )
    if selected_components["target_risk"] > anchor_components["target_risk"] + tolerance:
        raise AssertionError("anchor brake selected a higher target risk")

    failed_reasons = [
        name
        for name, passed in (
            ("alpha", alpha_evidence),
            ("uncertainty", uncertainty_evidence),
            ("fold", fold_evidence),
            ("bias", bias_evidence),
            ("weight", weight_evidence),
            ("convergence", bool(fits_converged)),
        )
        if not passed
    ]
    reason = "target_risk_departure" if departure else (
        "analytic_anchor" if not alpha_evidence and not failed_reasons[1:] else
        "anchor_brake:" + "|".join(failed_reasons)
    )
    fold_means = [
        float(
            np.mean(
                target_contrast[assignments == fold]
                + selected_alpha
                * (pooled_contrast[assignments == fold] - target_contrast[assignments == fold])
            )
        )
        for fold in sorted(np.unique(assignments))
    ]
    summary: dict[str, Any] = {
        "selector_evaluated": True,
        "selection_reason": reason,
        "selection_uses_natural_log_loss": False,
        "analytic_alpha": analytic_alpha,
        "selected_alpha": float(selected_alpha),
        "anchor_alpha": 1.0,
        "departed_from_anchor": departure,
        "analytic_target_risk": float(best_components["target_risk"]),
        "selected_target_risk": float(selected_components["target_risk"]),
        "anchor_target_risk": float(anchor_components["target_risk"]),
        "risk_improvement_vs_anchor": improvement,
        "risk_improvement_standard_error": improvement_se,
        "risk_improvement_one_sided_lower": lower,
        "improving_folds": int(improving_folds),
        "minimum_improving_folds": int(config["minimum_improving_folds"]),
        "selected_bias_proxy": float(selected_components["bias_proxy"]),
        "anchor_bias_proxy": float(anchor_components["bias_proxy"]),
        "bias_brake_pass": bool(bias_evidence),
        "weight_brake_pass": bool(weight_evidence),
        "convergence_brake_pass": bool(fits_converged),
        "raw_weight_p99": float(raw_weight_p99),
        "raw_weight_max": float(raw_weight_max),
        "capped_weight_fraction": float(capped_weight_fraction),
        "selected_natural_log_loss": float(selected_components["natural_log_loss"]),
        "anchor_natural_log_loss": float(anchor_components["natural_log_loss"]),
        "selected_natural_brier": float(selected_components["natural_brier"]),
        "anchor_natural_brier": float(anchor_components["natural_brier"]),
        "selected_influence_proxy_variance": float(
            selected_components["influence_proxy_variance"]
        ),
        "anchor_influence_proxy_variance": float(
            anchor_components["influence_proxy_variance"]
        ),
        "target_value_fold_sd": float(np.std(fold_means, ddof=1)),
    }
    risk_rows = []
    for label, components in (
        ("target_only", _risk_components(
            0.0, y, target_contrast, pooled_contrast, target_natural,
            pooled_natural, weight_contrast
        )[0]),
        ("full_borrow_anchor", anchor_components),
        ("analytic_optimum", best_components),
        ("selected", selected_components),
    ):
        risk_rows.append({"row_type": "risk", "label": label, "fold": -1, **components})
    return summary, pd.DataFrame(risk_rows + fold_rows)


def crossfit_target_aware_source_shrinkage(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    target_risk_config: dict[str, Any],
    outcome_seed: int,
    behavior_seed: int,
) -> tuple[
    dict[str, np.ndarray],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Cross-fit target/pooled endpoints and apply the target-aware anchor brake."""
    _require_observed_history(target)
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid source-shrinkage cross-fit assignments")
    if len(np.unique(assignments)) < 2:
        raise ValueError("source shrinkage requires at least two folds")
    if auxiliary_source is not None:
        _require_observed_history(auxiliary_source)

    target_contrast = np.full(len(target), np.nan)
    target_natural = np.full(len(target), np.nan)
    pooled_contrast = np.full(len(target), np.nan)
    pooled_natural = np.full(len(target), np.nan)
    fit_rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        target_training = target.iloc[train]
        channels: list[tuple[str, pd.DataFrame]] = [("target_only", target_training)]
        if auxiliary_source is not None:
            channels.append(
                (
                    "target_plus_source",
                    pd.concat([target_training, auxiliary_source], ignore_index=True),
                )
            )
        for channel_index, (channel, training) in enumerate(channels):
            model, diagnostic = fit_history_retentive_gformula(
                training,
                factorized_config,
                HISTORY_MODE,
                int(outcome_seed) + 10000 * channel_index + 1000 * fold,
            )
            contrast = history_retentive_policy_contrast(
                model,
                target.iloc[valid][["C", "S", "L0"]],
                policy,
                deltas,
                int(factorized_config["quadrature_order"]),
                int(factorized_config["batch_size"]),
            )
            natural = natural_outcome_probability(model, target.iloc[valid])
            if channel == "target_only":
                target_contrast[valid] = contrast
                target_natural[valid] = natural
            else:
                pooled_contrast[valid] = contrast
                pooled_natural[valid] = natural
            fit_rows.append(
                {
                    "fold": fold,
                    "channel": channel,
                    "target_training_rows": int(len(train)),
                    "source_training_rows": int(
                        0 if channel == "target_only" else len(auxiliary_source)
                    ),
                    "target_validation_rows": int(len(valid)),
                    "effect_evaluation_outcome_columns_read": 0,
                    **diagnostic,
                }
            )
    if np.any(~np.isfinite(target_contrast)) or np.any(~np.isfinite(target_natural)):
        raise FloatingPointError("missing target-only cross-fit prediction")

    if auxiliary_source is None:
        predictions = {
            METHOD_ADAPTIVE: target_contrast.copy(),
            METHOD_ANCHOR: target_contrast.copy(),
            METHOD_TARGET: target_contrast.copy(),
        }
        summary = {
            "selector_evaluated": False,
            "selection_reason": "source_veto_target_only",
            "selection_uses_natural_log_loss": False,
            "analytic_alpha": 0.0,
            "selected_alpha": 0.0,
            "anchor_alpha": 0.0,
            "departed_from_anchor": False,
            "analytic_target_risk": np.nan,
            "selected_target_risk": np.nan,
            "anchor_target_risk": np.nan,
            "risk_improvement_vs_anchor": 0.0,
            "risk_improvement_standard_error": np.nan,
            "risk_improvement_one_sided_lower": np.nan,
            "improving_folds": 0,
            "minimum_improving_folds": int(
                target_risk_config["minimum_improving_folds"]
            ),
            "selected_bias_proxy": np.nan,
            "anchor_bias_proxy": np.nan,
            "bias_brake_pass": True,
            "weight_brake_pass": True,
            "convergence_brake_pass": bool(
                all(bool(row["outcome_converged"]) for row in fit_rows)
            ),
            "raw_weight_p99": np.nan,
            "raw_weight_max": np.nan,
            "capped_weight_fraction": np.nan,
            "selected_natural_log_loss": np.nan,
            "anchor_natural_log_loss": np.nan,
            "selected_natural_brier": np.nan,
            "anchor_natural_brier": np.nan,
            "selected_influence_proxy_variance": np.nan,
            "anchor_influence_proxy_variance": np.nan,
            "target_value_fold_sd": float(
                np.std(
                    [
                        np.mean(target_contrast[assignments == fold])
                        for fold in sorted(np.unique(assignments))
                    ],
                    ddof=1,
                )
            ),
        }
        return (
            predictions,
            pd.DataFrame(fit_rows),
            pd.DataFrame(),
            pd.DataFrame(),
            summary,
        )

    if np.any(~np.isfinite(pooled_contrast)) or np.any(~np.isfinite(pooled_natural)):
        raise FloatingPointError("missing pooled cross-fit prediction")
    weights, behavior_rows = crossfit_policy_ratio_weights(
        target,
        assignments,
        policy,
        deltas,
        target_risk_config,
        int(behavior_seed),
    )
    fits_converged = bool(
        all(bool(row["outcome_converged"]) for row in fit_rows)
        and behavior_rows["converged"].astype(bool).all()
    )
    summary, risk_rows = select_target_aware_source_alpha(
        target["Y"].to_numpy(dtype=float),
        target_contrast,
        pooled_contrast,
        target_natural,
        pooled_natural,
        weights["contrast"],
        assignments,
        float(weights["raw_weight_p99"]),
        float(weights["raw_weight_max"]),
        float(weights["capped_weight_fraction"]),
        fits_converged,
        target_risk_config,
    )
    selected_alpha = float(summary["selected_alpha"])
    predictions = {
        METHOD_ADAPTIVE: target_contrast
        + selected_alpha * (pooled_contrast - target_contrast),
        METHOD_ANCHOR: pooled_contrast.copy(),
        METHOD_TARGET: target_contrast.copy(),
    }
    if any(np.any(~np.isfinite(value)) for value in predictions.values()):
        raise FloatingPointError("nonfinite source-shrinkage contrast")
    return (
        predictions,
        pd.DataFrame(fit_rows),
        behavior_rows,
        risk_rows,
        summary,
    )
