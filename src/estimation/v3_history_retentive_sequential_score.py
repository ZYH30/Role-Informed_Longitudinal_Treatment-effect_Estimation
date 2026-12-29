"""Sequential target-risk diagnostics for history-retentive g-formula models.

This module evaluates the full three-stage Q recursion for a fitted
history-retentive model and forms a normalized sequential-DR score on target
trajectories.  It is a post-failure development component for Stage 5C.2B; it
does not alter any frozen Stage-5C.2B pilot file or result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_history_retentive_gformula import (
    _stage0_value,
    _stage1_value,
    _terminal_value,
    fit_history_retentive_gformula,
)
from src.estimation.v3_oracle_nested_q import (
    fixed_policy_probability,
    standard_normal_quadrature,
)
from src.estimation.v3_target_aware_source_shrinkage import (
    HISTORY_MODE,
    fit_behavior_stage,
    natural_outcome_probability,
    predict_behavior_probability,
)


COMPONENT_NAMES = ("integrated", "qobs", "q0", "q1")


def history_retentive_q_components(
    model: Any,
    data: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    quadrature_order: int,
    batch_size: int,
) -> dict[float, dict[str, np.ndarray]]:
    """Evaluate history-valid Q0/Q1/observed/integrated values at all stages."""
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"sequential Q components missing columns: {missing}")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0.0:
        raise ValueError("sequential score requires two positive deltas")
    nodes, weights = standard_normal_quadrature(int(quadrature_order))
    output = {
        delta: {
            name: np.full((len(data), 3), np.nan, dtype=float)
            for name in COMPONENT_NAMES
        }
        for delta in delta_values
    }
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)
    for start in range(0, len(data), int(batch_size)):
        stop = min(start + int(batch_size), len(data))
        block = data.iloc[start:stop]
        c = block["C"].to_numpy(dtype=float)
        s = block["S"].to_numpy(dtype=float)
        l0 = block["L0"].to_numpy(dtype=float)
        a0 = block["A0"].to_numpy(dtype=float)
        l1 = block["L1"].to_numpy(dtype=float)
        a1 = block["A1"].to_numpy(dtype=float)
        l2 = block["L2"].to_numpy(dtype=float)
        hidden = np.zeros(len(block), dtype=float)
        for delta in delta_values:
            q0 = np.column_stack(
                [
                    _stage0_value(
                        model,
                        c,
                        s,
                        l0,
                        0.0,
                        hidden,
                        policy,
                        delta,
                        nodes,
                        weights,
                    ),
                    _stage1_value(
                        model,
                        c,
                        s,
                        l0,
                        l1,
                        a0,
                        0.0,
                        hidden,
                        policy,
                        delta,
                        nodes,
                        weights,
                    ),
                    _terminal_value(
                        model,
                        c,
                        s,
                        l0,
                        l1,
                        l2,
                        a0,
                        a1,
                        0.0,
                        hidden,
                    ),
                ]
            )
            q1 = np.column_stack(
                [
                    _stage0_value(
                        model,
                        c,
                        s,
                        l0,
                        1.0,
                        hidden,
                        policy,
                        delta,
                        nodes,
                        weights,
                    ),
                    _stage1_value(
                        model,
                        c,
                        s,
                        l0,
                        l1,
                        a0,
                        1.0,
                        hidden,
                        policy,
                        delta,
                        nodes,
                        weights,
                    ),
                    _terminal_value(
                        model,
                        c,
                        s,
                        l0,
                        l1,
                        l2,
                        a0,
                        a1,
                        1.0,
                        hidden,
                    ),
                ]
            )
            intervention = intervention_matrix(block, policy, delta)
            integrated = (1.0 - intervention) * q0 + intervention * q1
            qobs = np.where(actions[start:stop] == 1, q1, q0)
            output[delta]["q0"][start:stop] = q0
            output[delta]["q1"][start:stop] = q1
            output[delta]["integrated"][start:stop] = integrated
            output[delta]["qobs"][start:stop] = qobs
    for delta, values in output.items():
        for name, matrix in values.items():
            if np.any(~np.isfinite(matrix)):
                raise FloatingPointError(
                    f"nonfinite history sequential Q: {delta}/{name}"
                )
            if float(matrix.min()) < 0.0 or float(matrix.max()) > 1.0:
                raise FloatingPointError(
                    f"history sequential Q outside [0,1]: {delta}/{name}"
                )
    return output


def intervention_matrix(
    data: pd.DataFrame, policy: dict[str, float], delta: float
) -> np.ndarray:
    c = data["C"].to_numpy(dtype=float)
    return np.column_stack(
        [
            fixed_policy_probability(
                c,
                data["L0"].to_numpy(dtype=float),
                np.zeros(len(data), dtype=float),
                policy,
                float(delta),
            ),
            fixed_policy_probability(
                c,
                data["L1"].to_numpy(dtype=float),
                data["A0"].to_numpy(dtype=float),
                policy,
                float(delta),
            ),
            fixed_policy_probability(
                c,
                data["L2"].to_numpy(dtype=float),
                data["A1"].to_numpy(dtype=float),
                policy,
                float(delta),
            ),
        ]
    )


def crossfit_behavior_matrix(
    target: pd.DataFrame,
    assignments: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return target-only cross-fitted behavior probabilities by stage."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid behavior assignments")
    output = np.full((len(target), 3), np.nan, dtype=float)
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
            output[valid, stage] = predict_behavior_probability(
                model, target.iloc[valid]
            )
            rows.append({"fold": fold, "stage": stage, **diagnostic})
    if np.any(~np.isfinite(output)):
        raise FloatingPointError("missing cross-fitted behavior matrix")
    floor = float(config["behavior_probability_floor"])
    return np.clip(output, floor, 1.0 - floor), pd.DataFrame(rows)


def crossfit_history_endpoint_components(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Cross-fit target-only and pooled history-Q endpoint components."""
    assignments = np.asarray(assignments, dtype=int)
    endpoints = {}
    for endpoint in ("target_only", "target_plus_source"):
        endpoints[endpoint] = {
            "natural": np.full(len(target), np.nan),
            "components": {
                float(delta): {
                    name: np.full((len(target), 3), np.nan)
                    for name in COMPONENT_NAMES
                }
                for delta in deltas
            },
        }
    rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        target_training = target.iloc[train]
        channels = (
            ("target_only", target_training),
            (
                "target_plus_source",
                pd.concat(
                    [target_training, auxiliary_source],
                    ignore_index=True,
                ),
            ),
        )
        for channel_index, (channel, training) in enumerate(channels):
            model, diagnostic = fit_history_retentive_gformula(
                training,
                factorized_config,
                HISTORY_MODE,
                int(seed) + 10000 * channel_index + 1000 * fold,
            )
            block = target.iloc[valid]
            endpoints[channel]["natural"][valid] = natural_outcome_probability(
                model, block
            )
            components = history_retentive_q_components(
                model,
                block,
                policy,
                deltas,
                int(factorized_config["quadrature_order"]),
                int(factorized_config["batch_size"]),
            )
            for delta in map(float, deltas):
                for name in COMPONENT_NAMES:
                    endpoints[channel]["components"][delta][name][valid] = (
                        components[delta][name]
                    )
            rows.append(
                {
                    "fold": fold,
                    "channel": channel,
                    "target_training_rows": int(len(train)),
                    "source_training_rows": int(
                        0
                        if channel == "target_only"
                        else len(auxiliary_source)
                    ),
                    **diagnostic,
                }
            )
    for endpoint in endpoints.values():
        if np.any(~np.isfinite(endpoint["natural"])):
            raise FloatingPointError("missing endpoint natural prediction")
        for values in endpoint["components"].values():
            if any(
                np.any(~np.isfinite(values[name]))
                for name in COMPONENT_NAMES
            ):
                raise FloatingPointError("missing endpoint Q component")
    return endpoints, pd.DataFrame(rows)


def normalized_sequential_sdr_contrast(
    components_by_delta: dict[float, dict[str, np.ndarray]],
    target: pd.DataFrame,
    behavior: np.ndarray,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    weight_cap: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return plug-in contrast and a capped normalized sequential-DR score."""
    actions = target[["A0", "A1", "A2"]].to_numpy(dtype=int)
    delta_values = sorted(map(float, deltas))
    contributions = {}
    plugins = {}
    raw_weights = []
    capped_count = 0
    total_count = 0
    for delta in delta_values:
        values = components_by_delta[delta]
        intervention = intervention_matrix(target, policy, delta)
        q_observed_probability = np.where(
            actions == 1, intervention, 1.0 - intervention
        )
        g_observed_probability = np.where(
            actions == 1, behavior, 1.0 - behavior
        )
        stage_ratio = q_observed_probability / g_observed_probability
        cumulative = np.cumprod(stage_ratio, axis=1)
        raw_weights.append(cumulative.reshape(-1))
        capped_count += int(np.sum(cumulative > float(weight_cap)))
        total_count += int(cumulative.size)
        stabilized = np.minimum(cumulative, float(weight_cap))
        stabilized /= np.mean(stabilized, axis=0, keepdims=True)
        next_value = np.column_stack(
            [
                values["integrated"][:, 1],
                values["integrated"][:, 2],
                target["Y"].to_numpy(dtype=float),
            ]
        )
        contribution = values["integrated"][:, 0] + np.sum(
            stabilized * (next_value - values["qobs"]), axis=1
        )
        contributions[delta] = contribution
        plugins[delta] = values["integrated"][:, 0]
    raw = np.concatenate(raw_weights)
    low, high = delta_values
    plugin = plugins[high] - plugins[low]
    score = contributions[high] - contributions[low]
    diagnostics = {
        "raw_weight_p99": float(np.quantile(raw, 0.99)),
        "raw_weight_max": float(np.max(raw)),
        "capped_weight_fraction": float(capped_count / total_count),
    }
    return plugin, score, diagnostics


def blend_endpoint_components(
    target_endpoint: dict[str, Any],
    pooled_endpoint: dict[str, Any],
    alpha: float,
) -> dict[float, dict[str, np.ndarray]]:
    alpha = float(alpha)
    output = {}
    for delta in target_endpoint["components"]:
        output[delta] = {}
        for name in COMPONENT_NAMES:
            target_value = target_endpoint["components"][delta][name]
            pooled_value = pooled_endpoint["components"][delta][name]
            output[delta][name] = target_value + alpha * (
                pooled_value - target_value
            )
    return output


def _risk(
    alpha: float,
    plugin_target: np.ndarray,
    plugin_pooled: np.ndarray,
    score_target: np.ndarray,
    score_pooled: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    plugin = plugin_target + float(alpha) * (
        plugin_pooled - plugin_target
    )
    score = score_target + float(alpha) * (score_pooled - score_target)
    correction = score - plugin
    bias = float(np.mean(correction))
    variance = float(np.var(score, ddof=0))
    return (
        {
            "alpha": float(alpha),
            "bias_proxy": bias,
            "absolute_bias_proxy": abs(bias),
            "influence_proxy_variance": variance,
            "target_risk": float(bias**2 + variance / len(score)),
        },
        correction,
        score,
    )


def _risk_influence(
    correction: np.ndarray, score: np.ndarray, bias: float
) -> np.ndarray:
    centered = score - float(np.mean(score))
    variance = float(np.mean(np.square(centered)))
    return (
        2.0 * float(bias) * (correction - float(bias))
        + (np.square(centered) - variance) / len(score)
    )


def sequential_target_risk_summary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    endpoints: dict[str, Any],
    behavior: np.ndarray,
    policy: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Calculate the analytic source coefficient under the full SDR proxy."""
    target_plugin, target_score, weight_diagnostics = (
        normalized_sequential_sdr_contrast(
            endpoints["target_only"]["components"],
            target,
            behavior,
            policy,
            config["deltas"],
            float(config["score_weight_cap"]),
        )
    )
    pooled_plugin, pooled_score, _ = normalized_sequential_sdr_contrast(
        endpoints["target_plus_source"]["components"],
        target,
        behavior,
        policy,
        config["deltas"],
        float(config["score_weight_cap"]),
    )
    correction0 = target_score - target_plugin
    correction_delta = (
        (pooled_score - pooled_plugin) - correction0
    )
    score_delta = pooled_score - target_score
    b0 = float(np.mean(correction0))
    db = float(np.mean(correction_delta))
    z0 = target_score - float(np.mean(target_score))
    dz = score_delta - float(np.mean(score_delta))
    linear = (
        2.0 * b0 * db
        + 2.0 * float(np.mean(z0 * dz)) / len(target)
    )
    quadratic = (
        db**2 + float(np.mean(np.square(dz))) / len(target)
    )
    candidates = [0.0, 1.0]
    if quadratic > float(config["numeric_tolerance"]):
        candidates.append(
            float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0))
        )
    evaluated = [
        _risk(
            alpha,
            target_plugin,
            pooled_plugin,
            target_score,
            pooled_score,
        )
        for alpha in sorted(set(candidates))
    ]
    best, best_correction, best_score = min(
        evaluated, key=lambda row: (row[0]["target_risk"], -row[0]["alpha"])
    )
    anchor, anchor_correction, anchor_score = next(
        row for row in evaluated if np.isclose(row[0]["alpha"], 1.0)
    )
    improvement = float(anchor["target_risk"] - best["target_risk"])
    influence = _risk_influence(
        anchor_correction, anchor_score, anchor["bias_proxy"]
    ) - _risk_influence(best_correction, best_score, best["bias_proxy"])
    improvement_se = float(np.std(influence, ddof=1) / np.sqrt(len(target)))
    lower = improvement - float(config["one_sided_z"]) * improvement_se
    assignments = np.asarray(assignments, dtype=int)
    improving_folds = 0
    for fold in sorted(np.unique(assignments)):
        mask = assignments == fold
        fold_best = _risk(
            best["alpha"],
            target_plugin[mask],
            pooled_plugin[mask],
            target_score[mask],
            pooled_score[mask],
        )[0]
        fold_anchor = _risk(
            1.0,
            target_plugin[mask],
            pooled_plugin[mask],
            target_score[mask],
            pooled_score[mask],
        )[0]
        improving_folds += int(
            fold_best["target_risk"]
            < fold_anchor["target_risk"]
            - float(config["numeric_tolerance"])
        )

    alpha = float(best["alpha"])
    natural_target = endpoints["target_only"]["natural"]
    natural_pooled = endpoints["target_plus_source"]["natural"]
    natural = natural_target + alpha * (natural_pooled - natural_target)
    y = target["Y"].to_numpy(dtype=float)
    epsilon = 1e-12
    candidate_loss = -(
        y * np.log(np.clip(natural, epsilon, 1.0 - epsilon))
        + (1.0 - y)
        * np.log(np.clip(1.0 - natural, epsilon, 1.0 - epsilon))
    )
    anchor_loss = -(
        y * np.log(np.clip(natural_pooled, epsilon, 1.0 - epsilon))
        + (1.0 - y)
        * np.log(np.clip(1.0 - natural_pooled, epsilon, 1.0 - epsilon))
    )
    loss_difference = candidate_loss - anchor_loss
    candidate_brier = np.square(y - natural)
    anchor_brier = np.square(y - natural_pooled)
    brier_difference = candidate_brier - anchor_brier
    summary = {
        "analytic_alpha": alpha,
        "analytic_target_risk": float(best["target_risk"]),
        "anchor_target_risk": float(anchor["target_risk"]),
        "risk_improvement_vs_anchor": improvement,
        "risk_improvement_standard_error": improvement_se,
        "risk_improvement_one_sided_lower": lower,
        "improving_folds": int(improving_folds),
        "analytic_bias_proxy": float(best["bias_proxy"]),
        "anchor_bias_proxy": float(anchor["bias_proxy"]),
        "natural_log_loss_difference": float(np.mean(loss_difference)),
        "natural_log_loss_difference_se": float(
            np.std(loss_difference, ddof=1) / np.sqrt(len(target))
        ),
        "natural_brier_difference": float(np.mean(brier_difference)),
        "natural_brier_difference_se": float(
            np.std(brier_difference, ddof=1) / np.sqrt(len(target))
        ),
        "plugin_target_estimate": float(np.mean(target_plugin)),
        "plugin_pooled_estimate": float(np.mean(pooled_plugin)),
        "sdr_target_estimate": float(np.mean(target_score)),
        "sdr_pooled_estimate": float(np.mean(pooled_score)),
        **weight_diagnostics,
    }
    return summary

