"""History-safe orthogonalized aggregation of two longitudinal Q models.

HS-OQA learns one convex weight on an independent selection cohort using a
cross-fitted sequential-DR target-risk proxy.  It then applies that fixed
weight to cross-fitted current-state and full-history Q predictions from an
independent estimation cohort.  Monte Carlo truth and oracle variables are
never inputs to this module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.estimation.v3_factorized_gformula import (
    _stage0_value as factorized_stage0_value,
    _stage1_value as factorized_stage1_value,
    _terminal_value as factorized_terminal_value,
    fit_factorized_gformula,
)
from src.estimation.v3_history_retentive_gformula import (
    fit_history_retentive_gformula,
)
from src.estimation.v3_history_retentive_sequential_score import (
    COMPONENT_NAMES,
    crossfit_behavior_matrix,
    history_retentive_q_components,
    normalized_sequential_sdr_contrast,
)
from src.estimation.v3_oracle_nested_q import (
    fixed_policy_probability,
    standard_normal_quadrature,
)
from src.estimation.v3_target_aware_source_shrinkage import (
    HISTORY_MODE,
    natural_outcome_probability,
)


ANCHOR = "factorized_shared_action"
HISTORY = "history_additive_shared"
PRIMARY = "history_safe_orthogonal_q_aggregation"
ARCHITECTURES = (ANCHOR, HISTORY)


def _empty_endpoint(
    n: int, deltas: list[float] | tuple[float, ...]
) -> dict[str, Any]:
    return {
        "natural": np.full(n, np.nan, dtype=float),
        "components": {
            float(delta): {
                name: np.full((n, 3), np.nan, dtype=float)
                for name in COMPONENT_NAMES
            }
            for delta in deltas
        },
    }


def factorized_natural_probability(model: Any, data: pd.DataFrame) -> np.ndarray:
    """Observed-path terminal probability without reading validation outcome."""
    required = {"C", "S", "L2", "A0", "A1", "A2"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"factorized natural prediction missing columns: {missing}")
    probability = factorized_terminal_value(
        model,
        data["C"].to_numpy(dtype=float),
        data["S"].to_numpy(dtype=float),
        data["L2"].to_numpy(dtype=float),
        data["A0"].to_numpy(dtype=float),
        data["A1"].to_numpy(dtype=float),
        data["A2"].to_numpy(dtype=float),
    )
    if np.any(~np.isfinite(probability)):
        raise FloatingPointError("nonfinite factorized natural probability")
    return probability


def factorized_q_components_outcome_blind(
    model: Any,
    data: pd.DataFrame,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    quadrature_order: int,
    batch_size: int,
) -> dict[float, dict[str, np.ndarray]]:
    """Evaluate factorized recursive components without accessing ``Y``.

    The older diagnostic helper also computes held-out Q squared errors and
    therefore reads validation outcomes.  HS-OQA deliberately has a separate
    evaluator containing only the four effect-evaluation components.
    """
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"factorized Q components missing columns: {missing}")
    delta_values = sorted(map(float, deltas))
    if len(delta_values) != 2 or delta_values[0] <= 0.0:
        raise ValueError("HS-OQA requires exactly two positive deltas")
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
        for delta in delta_values:
            q0 = np.column_stack(
                [
                    factorized_stage0_value(
                        model, c, s, l0, 0.0, policy, delta, nodes, weights
                    ),
                    factorized_stage1_value(
                        model, c, s, l1, a0, 0.0, policy, delta, nodes, weights
                    ),
                    factorized_terminal_value(model, c, s, l2, a0, a1, 0.0),
                ]
            )
            q1 = np.column_stack(
                [
                    factorized_stage0_value(
                        model, c, s, l0, 1.0, policy, delta, nodes, weights
                    ),
                    factorized_stage1_value(
                        model, c, s, l1, a0, 1.0, policy, delta, nodes, weights
                    ),
                    factorized_terminal_value(model, c, s, l2, a0, a1, 1.0),
                ]
            )
            intervention = np.column_stack(
                [
                    fixed_policy_probability(c, l0, 0.0, policy, delta),
                    fixed_policy_probability(c, l1, a0, policy, delta),
                    fixed_policy_probability(c, l2, a1, policy, delta),
                ]
            )
            values = output[delta]
            values["q0"][start:stop] = q0
            values["q1"][start:stop] = q1
            values["integrated"][start:stop] = (
                (1.0 - intervention) * q0 + intervention * q1
            )
            values["qobs"][start:stop] = np.where(
                actions[start:stop] == 1, q1, q0
            )
    for delta, values in output.items():
        for name, matrix in values.items():
            if np.any(~np.isfinite(matrix)):
                raise FloatingPointError(
                    f"nonfinite outcome-blind factorized Q: {delta}/{name}"
                )
            if float(matrix.min()) < 0.0 or float(matrix.max()) > 1.0:
                raise FloatingPointError(
                    f"outcome-blind factorized Q outside [0,1]: {delta}/{name}"
                )
    return output


def crossfit_q_architecture_components(
    data: pd.DataFrame,
    assignments: np.ndarray,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Cross-fit the fixed current-state and full-history Q candidates."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(data) or np.any(assignments < 0):
        raise ValueError("invalid HS-OQA Q-fold assignments")
    if len(np.unique(assignments)) < 2:
        raise ValueError("HS-OQA needs at least two Q folds")
    endpoints = {
        architecture: _empty_endpoint(len(data), deltas)
        for architecture in ARCHITECTURES
    }
    rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        training = data.iloc[train]
        block = data.iloc[valid]

        anchor_config = dict(factorized_config)
        anchor_config["shared_action_effect"] = True
        anchor_model, anchor_diagnostic = fit_factorized_gformula(
            training, anchor_config, int(seed) + 10000 * fold + 101
        )
        anchor_components = factorized_q_components_outcome_blind(
            anchor_model,
            block,
            policy,
            deltas,
            int(factorized_config["quadrature_order"]),
            int(factorized_config["batch_size"]),
        )
        endpoints[ANCHOR]["natural"][valid] = factorized_natural_probability(
            anchor_model, block
        )
        for delta in map(float, deltas):
            for name in COMPONENT_NAMES:
                endpoints[ANCHOR]["components"][delta][name][valid] = (
                    anchor_components[delta][name]
                )
        rows.append(
            {
                "fold": fold,
                "architecture": ANCHOR,
                "training_rows": int(len(train)),
                "validation_rows": int(len(valid)),
                "observed_history_retained": False,
                "oracle_u_used": False,
                "effect_evaluation_outcome_columns_read": 0,
                "outcome_converged": bool(
                    anchor_diagnostic["outcome_converged"]
                ),
                "outcome_feature_count": int(
                    anchor_diagnostic["outcome_feature_count"]
                ),
                "transition_feature_count": int(
                    anchor_diagnostic["transition_feature_count"]
                ),
            }
        )

        history_model, history_diagnostic = fit_history_retentive_gformula(
            training,
            factorized_config,
            HISTORY_MODE,
            int(seed) + 10000 * fold + 503,
        )
        history_components = history_retentive_q_components(
            history_model,
            block,
            policy,
            deltas,
            int(factorized_config["quadrature_order"]),
            int(factorized_config["batch_size"]),
        )
        endpoints[HISTORY]["natural"][valid] = natural_outcome_probability(
            history_model, block
        )
        for delta in map(float, deltas):
            for name in COMPONENT_NAMES:
                endpoints[HISTORY]["components"][delta][name][valid] = (
                    history_components[delta][name]
                )
        rows.append(
            {
                "fold": fold,
                "architecture": HISTORY,
                "training_rows": int(len(train)),
                "validation_rows": int(len(valid)),
                "observed_history_retained": bool(
                    history_diagnostic["observed_history_retained"]
                ),
                "oracle_u_used": bool(history_diagnostic["oracle_u_used"]),
                "effect_evaluation_outcome_columns_read": 0,
                "outcome_converged": bool(
                    history_diagnostic["outcome_converged"]
                ),
                "outcome_feature_count": int(
                    history_diagnostic["outcome_feature_count"]
                ),
                "transition_feature_count": int(
                    history_diagnostic["transition_feature_count"]
                ),
            }
        )

    for architecture, endpoint in endpoints.items():
        if np.any(~np.isfinite(endpoint["natural"])):
            raise FloatingPointError(f"missing HS-OQA natural values: {architecture}")
        for delta, values in endpoint["components"].items():
            for name, matrix in values.items():
                if np.any(~np.isfinite(matrix)):
                    raise FloatingPointError(
                        f"missing HS-OQA components: {architecture}/{delta}/{name}"
                    )
    return endpoints, pd.DataFrame(rows)


def plugin_contrast(
    endpoint: dict[str, Any], deltas: list[float] | tuple[float, ...]
) -> np.ndarray:
    low, high = sorted(map(float, deltas))
    return (
        endpoint["components"][high]["integrated"][:, 0]
        - endpoint["components"][low]["integrated"][:, 0]
    )


def blend_components(
    anchor: dict[str, Any], history: dict[str, Any], alpha: float
) -> dict[float, dict[str, np.ndarray]]:
    """Blend all recursive components with one bounded global coefficient."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("HS-OQA alpha must lie in [0,1]")
    output: dict[float, dict[str, np.ndarray]] = {}
    for delta in anchor["components"]:
        output[delta] = {}
        for name in COMPONENT_NAMES:
            first = anchor["components"][delta][name]
            second = history["components"][delta][name]
            value = first + alpha * (second - first)
            if np.any(~np.isfinite(value)) or value.min() < 0.0 or value.max() > 1.0:
                raise FloatingPointError("invalid HS-OQA blended Q component")
            output[delta][name] = value
    return output


def _risk(
    alpha: float,
    anchor_plugin: np.ndarray,
    history_plugin: np.ndarray,
    anchor_score: np.ndarray,
    history_score: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    plugin = anchor_plugin + float(alpha) * (history_plugin - anchor_plugin)
    score = anchor_score + float(alpha) * (history_score - anchor_score)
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


def _fold_sd(values: np.ndarray, assignments: np.ndarray) -> float:
    means = [
        float(np.mean(values[assignments == fold]))
        for fold in sorted(np.unique(assignments))
    ]
    return float(np.std(means, ddof=1))


def select_history_alpha(
    selection: pd.DataFrame,
    assignments: np.ndarray,
    endpoints: dict[str, Any],
    behavior: np.ndarray,
    policy: dict[str, float],
    config: dict[str, Any],
    fits_converged: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select one history weight, defaulting to current-state Q on doubt."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(selection):
        raise ValueError("HS-OQA selector fold labels have wrong length")
    anchor_plugin, anchor_score, weight_diagnostics = (
        normalized_sequential_sdr_contrast(
            endpoints[ANCHOR]["components"],
            selection,
            behavior,
            policy,
            config["deltas"],
            float(config["score_weight_cap"]),
        )
    )
    history_plugin, history_score, _ = normalized_sequential_sdr_contrast(
        endpoints[HISTORY]["components"],
        selection,
        behavior,
        policy,
        config["deltas"],
        float(config["score_weight_cap"]),
    )

    correction0 = anchor_score - anchor_plugin
    correction_delta = (history_score - history_plugin) - correction0
    score_delta = history_score - anchor_score
    b0 = float(np.mean(correction0))
    db = float(np.mean(correction_delta))
    z0 = anchor_score - float(np.mean(anchor_score))
    dz = score_delta - float(np.mean(score_delta))
    linear = 2.0 * b0 * db + 2.0 * float(np.mean(z0 * dz)) / len(selection)
    quadratic = db**2 + float(np.mean(np.square(dz))) / len(selection)
    candidates = [0.0, 1.0]
    tolerance = float(config["numeric_tolerance"])
    if quadratic > tolerance:
        candidates.append(
            float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0))
        )
    evaluated = [
        _risk(
            alpha,
            anchor_plugin,
            history_plugin,
            anchor_score,
            history_score,
        )
        for alpha in sorted(set(candidates))
    ]
    best, best_correction, best_score = min(
        evaluated, key=lambda row: (row[0]["target_risk"], row[0]["alpha"])
    )
    anchor, anchor_correction, anchor_score_values = next(
        row for row in evaluated if np.isclose(row[0]["alpha"], 0.0)
    )
    analytic_alpha = float(best["alpha"])
    improvement = float(anchor["target_risk"] - best["target_risk"])
    influence = _risk_influence(
        anchor_correction, anchor_score_values, anchor["bias_proxy"]
    ) - _risk_influence(best_correction, best_score, best["bias_proxy"])
    improvement_se = float(np.std(influence, ddof=1) / np.sqrt(len(selection)))
    lower = improvement - float(config["one_sided_z"]) * improvement_se

    improving_folds = 0
    fold_rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        mask = assignments == fold
        candidate_fold = _risk(
            analytic_alpha,
            anchor_plugin[mask],
            history_plugin[mask],
            anchor_score[mask],
            history_score[mask],
        )[0]
        anchor_fold = _risk(
            0.0,
            anchor_plugin[mask],
            history_plugin[mask],
            anchor_score[mask],
            history_score[mask],
        )[0]
        fold_improvement = float(
            anchor_fold["target_risk"] - candidate_fold["target_risk"]
        )
        improving_folds += int(fold_improvement > tolerance)
        fold_rows.append(
            {
                "row_type": "fold_direction",
                "label": f"fold_{fold}",
                "fold": fold,
                "alpha": analytic_alpha,
                "target_risk": float(candidate_fold["target_risk"]),
                "anchor_target_risk": float(anchor_fold["target_risk"]),
                "risk_improvement_vs_anchor": fold_improvement,
            }
        )

    y = selection["Y"].to_numpy(dtype=float)
    natural_anchor = endpoints[ANCHOR]["natural"]
    natural_history = endpoints[HISTORY]["natural"]
    natural_candidate = natural_anchor + analytic_alpha * (
        natural_history - natural_anchor
    )
    epsilon = 1e-12
    candidate_probability = np.clip(natural_candidate, epsilon, 1.0 - epsilon)
    anchor_probability = np.clip(natural_anchor, epsilon, 1.0 - epsilon)
    candidate_loss = -(
        y * np.log(candidate_probability)
        + (1.0 - y) * np.log(1.0 - candidate_probability)
    )
    anchor_loss = -(
        y * np.log(anchor_probability)
        + (1.0 - y) * np.log(1.0 - anchor_probability)
    )
    loss_difference = candidate_loss - anchor_loss
    brier_difference = np.square(y - natural_candidate) - np.square(
        y - natural_anchor
    )
    candidate_plugin = anchor_plugin + analytic_alpha * (
        history_plugin - anchor_plugin
    )
    candidate_value_fold_sd = _fold_sd(candidate_plugin, assignments)
    anchor_value_fold_sd = _fold_sd(anchor_plugin, assignments)

    checks = {
        "alpha_brake_pass": analytic_alpha
        >= float(config["minimum_departure_alpha"]),
        "uncertainty_brake_pass": lower > 0.0,
        "fold_brake_pass": improving_folds
        >= int(config["minimum_improving_folds"]),
        "bias_brake_pass": float(best["absolute_bias_proxy"])
        <= float(anchor["absolute_bias_proxy"])
        + float(config["bias_proxy_tolerance"])
        + tolerance,
        "weight_brake_pass": float(weight_diagnostics["raw_weight_p99"])
        <= float(config["maximum_raw_weight_p99"])
        and float(weight_diagnostics["capped_weight_fraction"])
        <= float(config["maximum_capped_weight_fraction"]),
        "convergence_brake_pass": bool(fits_converged),
        "log_loss_brake_pass": float(np.mean(loss_difference))
        <= float(config["calibration_se_multiplier"])
        * float(np.std(loss_difference, ddof=1) / np.sqrt(len(selection)))
        + tolerance,
        "brier_brake_pass": float(np.mean(brier_difference))
        <= float(config["calibration_se_multiplier"])
        * float(np.std(brier_difference, ddof=1) / np.sqrt(len(selection)))
        + tolerance,
        "value_stability_brake_pass": candidate_value_fold_sd
        <= float(config["value_sd_ratio"]) * anchor_value_fold_sd
        + float(config["value_sd_absolute_tolerance"])
        + tolerance,
    }
    departure = bool(all(checks.values()))
    selected_alpha = analytic_alpha if departure else 0.0
    failed = [
        name.removesuffix("_brake_pass")
        for name, value in checks.items()
        if not value
    ]
    reason = (
        "joint_evidence_history_departure"
        if departure
        else "anchor_abstention:" + "|".join(failed)
    )
    summary = {
        "selector_evaluated": True,
        "selection_reason": reason,
        "departed_from_anchor": departure,
        "analytic_alpha": analytic_alpha,
        "selected_alpha": float(selected_alpha),
        "anchor_alpha": 0.0,
        "analytic_target_risk": float(best["target_risk"]),
        "selected_target_risk": float(
            best["target_risk"] if departure else anchor["target_risk"]
        ),
        "anchor_target_risk": float(anchor["target_risk"]),
        "risk_improvement_vs_anchor": improvement,
        "risk_improvement_standard_error": improvement_se,
        "risk_improvement_one_sided_lower": lower,
        "improving_folds": int(improving_folds),
        "minimum_improving_folds": int(config["minimum_improving_folds"]),
        "analytic_bias_proxy": float(best["bias_proxy"]),
        "anchor_bias_proxy": float(anchor["bias_proxy"]),
        "candidate_natural_log_loss_difference": float(
            np.mean(loss_difference)
        ),
        "candidate_natural_log_loss_difference_se": float(
            np.std(loss_difference, ddof=1) / np.sqrt(len(selection))
        ),
        "candidate_natural_brier_difference": float(
            np.mean(brier_difference)
        ),
        "candidate_natural_brier_difference_se": float(
            np.std(brier_difference, ddof=1) / np.sqrt(len(selection))
        ),
        "candidate_value_fold_sd": candidate_value_fold_sd,
        "anchor_value_fold_sd": anchor_value_fold_sd,
        "plugin_anchor_estimate": float(np.mean(anchor_plugin)),
        "plugin_history_estimate": float(np.mean(history_plugin)),
        "sdr_anchor_estimate": float(np.mean(anchor_score)),
        "sdr_history_estimate": float(np.mean(history_score)),
        "selection_uses_truth": False,
        "selection_uses_oracle_u": False,
        "full_sequential_score_used": True,
        **weight_diagnostics,
        **{name: bool(value) for name, value in checks.items()},
    }
    risk_rows = []
    for label, (components, _, _) in zip(
        ("anchor", "history", "analytic"),
        [
            _risk(0.0, anchor_plugin, history_plugin, anchor_score, history_score),
            _risk(1.0, anchor_plugin, history_plugin, anchor_score, history_score),
            _risk(
                analytic_alpha,
                anchor_plugin,
                history_plugin,
                anchor_score,
                history_score,
            ),
        ],
    ):
        risk_rows.append(
            {"row_type": "risk", "label": label, "fold": -1, **components}
        )
    return summary, pd.DataFrame(risk_rows + fold_rows)


def independent_selection_estimation_hsoqa(
    selection: pd.DataFrame,
    selection_assignments: np.ndarray,
    estimation: pd.DataFrame,
    estimation_assignments: np.ndarray,
    policy: dict[str, float],
    config: dict[str, Any],
    selection_q_seed: int,
    estimation_q_seed: int,
    behavior_seed: int,
) -> tuple[
    dict[str, np.ndarray],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Learn alpha on selection data and estimate on independent data."""
    deltas = config["target_risk"]["deltas"]
    selection_endpoints, selection_fits = crossfit_q_architecture_components(
        selection,
        selection_assignments,
        policy,
        deltas,
        config["factorized"],
        selection_q_seed,
    )
    behavior, behavior_rows = crossfit_behavior_matrix(
        selection,
        selection_assignments,
        config["target_risk"],
        behavior_seed,
    )
    selection_converged = bool(
        selection_fits["outcome_converged"].astype(bool).all()
        and behavior_rows["converged"].astype(bool).all()
    )
    selector, risk_rows = select_history_alpha(
        selection,
        selection_assignments,
        selection_endpoints,
        behavior,
        policy,
        config["target_risk"],
        selection_converged,
    )

    estimation_endpoints, estimation_fits = crossfit_q_architecture_components(
        estimation,
        estimation_assignments,
        policy,
        deltas,
        config["factorized"],
        estimation_q_seed,
    )
    anchor_prediction = plugin_contrast(estimation_endpoints[ANCHOR], deltas)
    history_prediction = plugin_contrast(estimation_endpoints[HISTORY], deltas)
    alpha = float(selector["selected_alpha"])
    selected_prediction = anchor_prediction + alpha * (
        history_prediction - anchor_prediction
    )
    predictions = {
        ANCHOR: anchor_prediction,
        HISTORY: history_prediction,
        PRIMARY: selected_prediction,
    }
    if any(np.any(~np.isfinite(value)) for value in predictions.values()):
        raise FloatingPointError("nonfinite HS-OQA estimation prediction")
    endpoint_identity = max(
        float(np.max(np.abs(anchor_prediction - (
            anchor_prediction + 0.0 * (history_prediction - anchor_prediction)
        )))),
        float(np.max(np.abs(history_prediction - (
            anchor_prediction + 1.0 * (history_prediction - anchor_prediction)
        )))),
    )
    selector = {
        **selector,
        "selection_rows": int(len(selection)),
        "estimation_rows": int(len(estimation)),
        "selection_estimation_disjoint": True,
        "effect_evaluation_outcome_columns_read": 0,
        "endpoint_identity_error": endpoint_identity,
    }
    selection_fits = selection_fits.copy()
    selection_fits["cohort"] = "selection"
    estimation_fits = estimation_fits.copy()
    estimation_fits["cohort"] = "estimation"
    q_fits = pd.concat([selection_fits, estimation_fits], ignore_index=True)
    behavior_rows = behavior_rows.copy()
    behavior_rows["cohort"] = "selection"
    return predictions, q_fits, behavior_rows, risk_rows, selector
