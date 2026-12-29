"""Structural nested-Q oracle for the frozen factorial longitudinal DGP.

This module is a simulation-only diagnostic.  It evaluates the known structural
equations by Gaussian quadrature and must never be used on clinical data.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability
from src.simulation.v2_factorial_role_dgp import _confounding_signal


def standard_normal_quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and normalized weights for a standard-normal expectation."""
    if order < 2:
        raise ValueError("quadrature order must be at least two")
    nodes, weights = np.polynomial.hermite.hermgauss(int(order))
    return np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)


def fixed_policy_probability(
    c: np.ndarray,
    current_l: np.ndarray,
    previous_a: np.ndarray | float,
    policy: dict[str, float],
    delta: float,
) -> np.ndarray:
    """Evaluate the frozen fixed stochastic intervention."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    reference = expit(
        float(policy["intercept"])
        + float(policy["c"]) * np.asarray(c, dtype=float)
        + float(policy["current_l"]) * np.asarray(current_l, dtype=float)
        + float(policy["previous_a"]) * np.asarray(previous_a, dtype=float)
    )
    reference = np.clip(
        reference,
        float(policy["lower_bound"]),
        float(policy["upper_bound"]),
    )
    return incremental_probability(reference, float(delta))


@lru_cache(maxsize=None)
def _legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    if order < 2:
        raise ValueError("Legendre order must be at least two")
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return nodes, weights


def _policy_clip_z_scores(
    c: np.ndarray,
    previous_a: np.ndarray | float,
    transition_mean: np.ndarray,
    transition_sd: float,
    policy: dict[str, float],
) -> np.ndarray:
    """Standardized transition locations of the two policy-clipping kinks."""
    if transition_sd <= 0:
        raise ValueError("transition_sd must be positive")
    lower = float(policy["lower_bound"])
    upper = float(policy["upper_bound"])
    coefficient = float(policy["current_l"])
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("refined integration requires interior policy bounds")
    if coefficient == 0.0:
        raise ValueError("refined integration requires nonzero current_l coefficient")
    c, previous_a, transition_mean = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(previous_a, dtype=float),
        np.asarray(transition_mean, dtype=float),
    )
    bounds = np.asarray([lower, upper])
    logits = np.log(bounds / (1.0 - bounds))
    state_thresholds = (
        logits
        - float(policy["intercept"])
        - float(policy["c"]) * c[..., None]
        - float(policy["previous_a"]) * previous_a[..., None]
    ) / coefficient
    z_scores = (state_thresholds - transition_mean[..., None]) / float(
        transition_sd
    )
    return np.sort(z_scores, axis=-1)


def _piecewise_transition_quadrature(
    c: np.ndarray,
    previous_a: np.ndarray | float,
    transition_mean: np.ndarray,
    transition_sd: float,
    policy: dict[str, float],
    order: int,
    fixed_breaks: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Normal-transition nodes split at fixed points and policy kinks."""
    if len(fixed_breaks) < 2 or any(
        right <= left for left, right in zip(fixed_breaks[:-1], fixed_breaks[1:])
    ):
        raise ValueError("fixed_breaks must be strictly increasing")
    if fixed_breaks[0] > -8.0 or fixed_breaks[-1] < 8.0:
        raise ValueError("fixed_breaks must cover at least [-8, 8]")
    mean, c, previous_a = np.broadcast_arrays(
        np.asarray(transition_mean, dtype=float),
        np.asarray(c, dtype=float),
        np.asarray(previous_a, dtype=float),
    )
    clip_scores = _policy_clip_z_scores(
        c, previous_a, mean, transition_sd, policy
    )
    fixed = np.broadcast_to(
        np.asarray(fixed_breaks, dtype=float),
        mean.shape + (len(fixed_breaks),),
    )
    cuts = np.sort(np.concatenate([fixed, clip_scores], axis=-1), axis=-1)
    cuts = np.clip(cuts, float(fixed_breaks[0]), float(fixed_breaks[-1]))
    left = cuts[..., :-1]
    right = cuts[..., 1:]
    midpoint = 0.5 * (left + right)
    half_width = 0.5 * (right - left)
    legendre_nodes, legendre_weights = _legendre_rule(int(order))
    z_nodes = midpoint[..., None] + half_width[..., None] * legendre_nodes
    z_weights = (
        half_width[..., None]
        * legendre_weights
        * np.exp(-0.5 * np.square(z_nodes))
        / np.sqrt(2.0 * np.pi)
    )
    node_count = (len(fixed_breaks) + 1) * int(order)
    state_nodes = mean[..., None, None] + float(transition_sd) * z_nodes
    return (
        state_nodes.reshape(mean.shape + (node_count,)),
        z_weights.reshape(mean.shape + (node_count,)),
    )


def _clip_refinement_mask(
    c: np.ndarray,
    previous_a: np.ndarray | float,
    transition_mean: np.ndarray,
    transition_sd: float,
    policy: dict[str, float],
    trigger: float,
) -> np.ndarray:
    if trigger <= 0:
        raise ValueError("transition refinement trigger must be positive")
    scores = _policy_clip_z_scores(
        c, previous_a, transition_mean, transition_sd, policy
    )
    return np.any(np.abs(scores) <= float(trigger), axis=-1)


def _logistic_normal_mean(
    linear: np.ndarray,
    coefficient: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    batch_elements: int = 200_000,
) -> np.ndarray:
    """Integrate expit(linear + coefficient * U), U standard normal."""
    values = np.asarray(linear, dtype=float)
    flat = values.reshape(-1)
    output = np.empty_like(flat)
    batch_size = max(1, int(batch_elements) // len(nodes))
    for start in range(0, len(flat), batch_size):
        stop = min(start + batch_size, len(flat))
        output[start:stop] = expit(
            flat[start:stop, None] + float(coefficient) * nodes[None, :]
        ) @ weights
    return output.reshape(values.shape)


def _terminal_action_value(
    c: np.ndarray,
    s: np.ndarray,
    l2: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    a2: np.ndarray | float,
    base_config: dict[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    c, s, l2, a0, a1, a2 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l2, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
        np.asarray(a2, dtype=float),
    )
    _, outcome_signal = _confounding_signal(c, l2, a1, nonlinearity)
    outcome = base_config["outcome"]
    linear = (
        float(outcome["intercept"])
        + float(confounding_strength) * outcome_signal
        + float(outcome["prognostic_s"]) * s
        + float(outcome["each_action"]) * (a0 + a1 + a2)
    )
    return _logistic_normal_mean(
        linear,
        float(outcome["hidden_u"]),
        nodes,
        weights,
    )


def _stage1_action_value(
    c: np.ndarray,
    s: np.ndarray,
    l1: np.ndarray,
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    base_config: dict[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    transition_refinement_order: int | None = None,
    transition_refinement_trigger: float = 6.0,
    transition_refinement_breaks: tuple[float, ...] = (
        -10.0,
        -5.0,
        -2.5,
        0.0,
        2.5,
        5.0,
        10.0,
    ),
) -> np.ndarray:
    c, s, l1, a0, a1 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l1, dtype=float),
        np.asarray(a0, dtype=float),
        np.asarray(a1, dtype=float),
    )
    state = base_config["state"]
    mean_l2 = (
        float(state["next_l_previous_l"]) * l1
        + float(state["next_l_previous_a"]) * a1
        + float(state["next_l_c"]) * c
    )
    l2 = mean_l2[..., None] + float(state["next_l_noise_sd"]) * nodes
    c_expanded = c[..., None]
    s_expanded = s[..., None]
    a0_expanded = a0[..., None]
    a1_expanded = a1[..., None]
    future_probability = fixed_policy_probability(
        c_expanded, l2, a1_expanded, policy, delta
    )
    value_zero = _terminal_action_value(
        c_expanded,
        s_expanded,
        l2,
        a0_expanded,
        a1_expanded,
        0.0,
        base_config,
        confounding_strength,
        nonlinearity,
        nodes,
        weights,
    )
    value_one = _terminal_action_value(
        c_expanded,
        s_expanded,
        l2,
        a0_expanded,
        a1_expanded,
        1.0,
        base_config,
        confounding_strength,
        nonlinearity,
        nodes,
        weights,
    )
    integrated = (1.0 - future_probability) * value_zero + future_probability * value_one
    result = np.sum(integrated * weights, axis=-1)

    if transition_refinement_order is not None:
        refine = _clip_refinement_mask(
            c,
            a1,
            mean_l2,
            float(state["next_l_noise_sd"]),
            policy,
            transition_refinement_trigger,
        )
        if np.any(refine):
            flat_refine = np.flatnonzero(refine.reshape(-1))
            flat_c = c.reshape(-1)[flat_refine]
            flat_s = s.reshape(-1)[flat_refine]
            flat_a0 = a0.reshape(-1)[flat_refine]
            flat_a1 = a1.reshape(-1)[flat_refine]
            flat_mean = mean_l2.reshape(-1)[flat_refine]
            refined_l2, refined_weights = _piecewise_transition_quadrature(
                flat_c,
                flat_a1,
                flat_mean,
                float(state["next_l_noise_sd"]),
                policy,
                int(transition_refinement_order),
                transition_refinement_breaks,
            )
            expanded_c = flat_c[..., None]
            expanded_s = flat_s[..., None]
            expanded_a0 = flat_a0[..., None]
            expanded_a1 = flat_a1[..., None]
            refined_probability = fixed_policy_probability(
                expanded_c,
                refined_l2,
                expanded_a1,
                policy,
                delta,
            )
            refined_zero = _terminal_action_value(
                expanded_c,
                expanded_s,
                refined_l2,
                expanded_a0,
                expanded_a1,
                0.0,
                base_config,
                confounding_strength,
                nonlinearity,
                nodes,
                weights,
            )
            refined_one = _terminal_action_value(
                expanded_c,
                expanded_s,
                refined_l2,
                expanded_a0,
                expanded_a1,
                1.0,
                base_config,
                confounding_strength,
                nonlinearity,
                nodes,
                weights,
            )
            refined_result = np.sum(
                refined_weights
                * (
                    (1.0 - refined_probability) * refined_zero
                    + refined_probability * refined_one
                ),
                axis=-1,
            )
            flat_result = np.asarray(result).reshape(-1).copy()
            flat_result[flat_refine] = refined_result
            result = flat_result.reshape(np.asarray(result).shape)
    return result


def _stage0_action_value(
    c: np.ndarray,
    s: np.ndarray,
    l0: np.ndarray,
    a0: np.ndarray | float,
    base_config: dict[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    policy: dict[str, float],
    delta: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    transition_refinement_order: int | None = None,
    transition_refinement_trigger: float = 6.0,
    transition_refinement_breaks: tuple[float, ...] = (
        -10.0,
        -5.0,
        -2.5,
        0.0,
        2.5,
        5.0,
        10.0,
    ),
) -> np.ndarray:
    c, s, l0, a0 = np.broadcast_arrays(
        np.asarray(c, dtype=float),
        np.asarray(s, dtype=float),
        np.asarray(l0, dtype=float),
        np.asarray(a0, dtype=float),
    )
    state = base_config["state"]
    mean_l1 = (
        float(state["next_l_previous_l"]) * l0
        + float(state["next_l_previous_a"]) * a0
        + float(state["next_l_c"]) * c
    )
    l1 = mean_l1[..., None] + float(state["next_l_noise_sd"]) * nodes
    c_expanded = c[..., None]
    s_expanded = s[..., None]
    a0_expanded = a0[..., None]
    future_probability = fixed_policy_probability(
        c_expanded, l1, a0_expanded, policy, delta
    )
    value_zero = _stage1_action_value(
        c_expanded,
        s_expanded,
        l1,
        a0_expanded,
        0.0,
        base_config,
        confounding_strength,
        nonlinearity,
        policy,
        delta,
        nodes,
        weights,
        transition_refinement_order,
        transition_refinement_trigger,
        transition_refinement_breaks,
    )
    value_one = _stage1_action_value(
        c_expanded,
        s_expanded,
        l1,
        a0_expanded,
        1.0,
        base_config,
        confounding_strength,
        nonlinearity,
        policy,
        delta,
        nodes,
        weights,
        transition_refinement_order,
        transition_refinement_trigger,
        transition_refinement_breaks,
    )
    integrated = (1.0 - future_probability) * value_zero + future_probability * value_one
    result = np.sum(integrated * weights, axis=-1)

    if transition_refinement_order is not None:
        refine = _clip_refinement_mask(
            c,
            a0,
            mean_l1,
            float(state["next_l_noise_sd"]),
            policy,
            transition_refinement_trigger,
        )
        if np.any(refine):
            flat_refine = np.flatnonzero(refine.reshape(-1))
            flat_c = c.reshape(-1)[flat_refine]
            flat_s = s.reshape(-1)[flat_refine]
            flat_a0 = a0.reshape(-1)[flat_refine]
            flat_mean = mean_l1.reshape(-1)[flat_refine]
            refined_l1, refined_weights = _piecewise_transition_quadrature(
                flat_c,
                flat_a0,
                flat_mean,
                float(state["next_l_noise_sd"]),
                policy,
                int(transition_refinement_order),
                transition_refinement_breaks,
            )
            expanded_c = flat_c[..., None]
            expanded_s = flat_s[..., None]
            expanded_a0 = flat_a0[..., None]
            refined_probability = fixed_policy_probability(
                expanded_c,
                refined_l1,
                expanded_a0,
                policy,
                delta,
            )
            refined_zero = _stage1_action_value(
                expanded_c,
                expanded_s,
                refined_l1,
                expanded_a0,
                0.0,
                base_config,
                confounding_strength,
                nonlinearity,
                policy,
                delta,
                nodes,
                weights,
                transition_refinement_order,
                transition_refinement_trigger,
                transition_refinement_breaks,
            )
            refined_one = _stage1_action_value(
                expanded_c,
                expanded_s,
                refined_l1,
                expanded_a0,
                1.0,
                base_config,
                confounding_strength,
                nonlinearity,
                policy,
                delta,
                nodes,
                weights,
                transition_refinement_order,
                transition_refinement_trigger,
                transition_refinement_breaks,
            )
            refined_result = np.sum(
                refined_weights
                * (
                    (1.0 - refined_probability) * refined_zero
                    + refined_probability * refined_one
                ),
                axis=-1,
            )
            flat_result = np.asarray(result).reshape(-1).copy()
            flat_result[flat_refine] = refined_result
            result = flat_result.reshape(np.asarray(result).shape)
    return result


def oracle_nested_q_components(
    data: pd.DataFrame,
    base_config: dict[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    policy: dict[str, float],
    deltas: list[float],
    quadrature_order: int,
    batch_size: int = 256,
    transition_refinement_order: int | None = None,
    transition_refinement_trigger: float = 6.0,
    transition_refinement_breaks: tuple[float, ...] = (
        -10.0,
        -5.0,
        -2.5,
        0.0,
        2.5,
        5.0,
        10.0,
    ),
) -> dict[float, dict[str, np.ndarray]]:
    """Evaluate exact-structure nested Q components without reading outcomes."""
    required = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"missing oracle-Q columns: {sorted(missing)}")
    if not deltas or batch_size <= 0:
        raise ValueError("deltas and batch_size must be positive")
    nodes, weights = standard_normal_quadrature(quadrature_order)
    n = len(data)
    output = {
        float(delta): {
            name: np.full((n, 3), np.nan, dtype=float)
            for name in ("integrated", "qobs", "q0", "q1", "q_squared_error")
        }
        for delta in deltas
    }
    actions = data[["A0", "A1", "A2"]].to_numpy(dtype=int)

    for start in range(0, n, int(batch_size)):
        stop = min(start + int(batch_size), n)
        block = data.iloc[start:stop]
        c = block["C"].to_numpy(dtype=float)
        s = block["S"].to_numpy(dtype=float)
        l0 = block["L0"].to_numpy(dtype=float)
        a0 = block["A0"].to_numpy(dtype=float)
        l1 = block["L1"].to_numpy(dtype=float)
        a1 = block["A1"].to_numpy(dtype=float)
        l2 = block["L2"].to_numpy(dtype=float)
        for delta_value in deltas:
            delta = float(delta_value)
            q0 = np.column_stack(
                [
                    _stage0_action_value(
                        c,
                        s,
                        l0,
                        0.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        policy,
                        delta,
                        nodes,
                        weights,
                        transition_refinement_order,
                        transition_refinement_trigger,
                        transition_refinement_breaks,
                    ),
                    _stage1_action_value(
                        c,
                        s,
                        l1,
                        a0,
                        0.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        policy,
                        delta,
                        nodes,
                        weights,
                        transition_refinement_order,
                        transition_refinement_trigger,
                        transition_refinement_breaks,
                    ),
                    _terminal_action_value(
                        c,
                        s,
                        l2,
                        a0,
                        a1,
                        0.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        nodes,
                        weights,
                    ),
                ]
            )
            q1 = np.column_stack(
                [
                    _stage0_action_value(
                        c,
                        s,
                        l0,
                        1.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        policy,
                        delta,
                        nodes,
                        weights,
                        transition_refinement_order,
                        transition_refinement_trigger,
                        transition_refinement_breaks,
                    ),
                    _stage1_action_value(
                        c,
                        s,
                        l1,
                        a0,
                        1.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        policy,
                        delta,
                        nodes,
                        weights,
                        transition_refinement_order,
                        transition_refinement_trigger,
                        transition_refinement_breaks,
                    ),
                    _terminal_action_value(
                        c,
                        s,
                        l2,
                        a0,
                        a1,
                        1.0,
                        base_config,
                        confounding_strength,
                        nonlinearity,
                        nodes,
                        weights,
                    ),
                ]
            )
            policy_matrix = np.column_stack(
                [
                    fixed_policy_probability(c, l0, 0.0, policy, delta),
                    fixed_policy_probability(c, l1, a0, policy, delta),
                    fixed_policy_probability(c, l2, a1, policy, delta),
                ]
            )
            integrated = (1.0 - policy_matrix) * q0 + policy_matrix * q1
            qobs = np.where(actions[start:stop] == 1, q1, q0)
            output[delta]["q0"][start:stop] = q0
            output[delta]["q1"][start:stop] = q1
            output[delta]["integrated"][start:stop] = integrated
            output[delta]["qobs"][start:stop] = qobs
            output[delta]["q_squared_error"][start:stop] = 0.0

    for delta, components in output.items():
        for name, values in components.items():
            if not np.isfinite(values).all():
                raise FloatingPointError(f"nonfinite oracle Q: {delta}/{name}")
            if name != "q_squared_error" and (
                np.min(values) < 0.0 or np.max(values) > 1.0
            ):
                raise FloatingPointError(f"oracle Q outside [0,1]: {delta}/{name}")
    return output


def oracle_component_difference(
    left: dict[float, dict[str, np.ndarray]],
    right: dict[float, dict[str, np.ndarray]],
) -> tuple[float, list[dict[str, Any]]]:
    """Return componentwise quadrature convergence diagnostics."""
    if set(left) != set(right):
        raise ValueError("oracle-Q delta grids differ")
    rows: list[dict[str, Any]] = []
    maximum = 0.0
    for delta in sorted(left):
        if set(left[delta]) != set(right[delta]):
            raise ValueError("oracle-Q component sets differ")
        for name in ("q0", "q1", "qobs", "integrated"):
            difference = float(np.max(np.abs(left[delta][name] - right[delta][name])))
            maximum = max(maximum, difference)
            rows.append(
                {
                    "delta": float(delta),
                    "component": name,
                    "maximum_absolute_difference": difference,
                }
            )
    return maximum, rows
