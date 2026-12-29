"""Prespecified nonlinear Track-O DGPs for V3 dynamic-role Stage 1.

The state, instrument, collider, and outcome-sampling equations are inherited
from the frozen known-graph DGP.  Only the treatment- and outcome-facing
confounding signal changes across cells.  No generated outcome is used to
alter a trajectory or role label after simulation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability


VALID_V3_NONLINEARITY = {
    "v2_strong_nonlinear",
    "threshold",
    "u_shaped",
    "interaction_only",
    "weak_main_strong_interaction",
    "nonlinear_lagged",
    "mild_nonlinear",
}


def _centered_square(value: np.ndarray) -> np.ndarray:
    return np.square(value) - 1.0


def _centered_indicator(value: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """A fixed, population-centered threshold transform for standard normals."""
    if threshold != 0.0:
        # The only non-zero threshold used below is symmetric in a difference,
        # so an exact analytic centering constant is unnecessary there.
        return (value > threshold).astype(float) - 0.5
    return (value > 0.0).astype(float) - 0.5


def confounding_signal(
    c: np.ndarray,
    current_l: np.ndarray,
    previous_a: np.ndarray,
    mode: str,
    stage: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the frozen treatment- and outcome-facing nonlinear signals."""
    if mode == "v2_strong_nonlinear":
        treatment = (
            0.36 * c
            + 0.48 * current_l
            + 0.34 * np.tanh(1.5 * c)
            + 0.26 * _centered_square(current_l)
        )
        outcome = (
            0.22 * c
            + 0.32 * current_l
            + 0.30 * np.tanh(1.5 * c)
            + 0.22 * _centered_square(current_l)
        )
        return treatment, outcome

    if mode == "mild_nonlinear":
        treatment = (
            0.58 * c
            + 0.80 * current_l
            + 0.12 * _centered_square(current_l)
        )
        outcome = (
            0.36 * c
            + 0.54 * current_l
            + 0.10 * _centered_square(current_l)
        )
        return treatment, outcome

    if mode == "threshold":
        c_step = _centered_indicator(c)
        l_step = _centered_indicator(current_l)
        l_hinge = np.maximum(current_l - 0.5, 0.0) - 0.1977965574
        treatment = 0.78 * c_step + 1.05 * l_step + 0.32 * l_hinge
        outcome = 0.58 * c_step + 0.76 * l_step + 0.24 * l_hinge
        return treatment, outcome

    if mode == "u_shaped":
        treatment = 0.52 * _centered_square(c) + 0.68 * _centered_square(current_l)
        outcome = 0.40 * _centered_square(c) + 0.52 * _centered_square(current_l)
        return treatment, outcome

    interaction = np.clip(c * current_l, -4.0, 4.0)
    if mode == "interaction_only":
        # Both nodes remain causal parents even though their marginal linear
        # scores can be nearly zero.
        treatment = 0.88 * interaction
        outcome = 0.68 * interaction
        return treatment, outcome

    if mode == "weak_main_strong_interaction":
        treatment = (
            0.10 * c
            + 0.12 * current_l
            + 0.82 * interaction
            + 0.18 * previous_a * current_l
        )
        outcome = (
            0.08 * c
            + 0.10 * current_l
            + 0.62 * interaction
            + 0.14 * previous_a * current_l
        )
        return treatment, outcome

    if mode == "nonlinear_lagged":
        smooth = 0.44 * np.tanh(1.5 * c) + 0.58 * np.tanh(1.5 * current_l)
        smooth_outcome = 0.34 * np.tanh(1.5 * c) + 0.44 * np.tanh(1.5 * current_l)
        if stage == 0:
            return smooth, smooth_outcome
        signed_previous = 2.0 * previous_a - 1.0
        treatment = (
            smooth
            + 0.30 * _centered_square(current_l)
            + 0.42 * signed_previous * np.tanh(1.5 * current_l)
        )
        outcome = (
            smooth_outcome
            + 0.24 * _centered_square(current_l)
            + 0.32 * signed_previous * np.tanh(1.5 * current_l)
        )
        return treatment, outcome

    raise ValueError(f"unknown V3 nonlinearity mode: {mode}")


def simulate_v3_nonlinear_role_dgp(
    n: int,
    seed: int,
    base_config: dict[str, object],
    confounding_strength: float,
    nonlinearity: str,
    positivity_strength: float,
    intervention: str = "observational",
    delta: float = 1.0,
    fixed_policy: dict[str, float] | None = None,
    sample_outcome: bool = True,
) -> pd.DataFrame:
    """Generate one fully observed three-decision V3 Stage-1 sample."""
    if n <= 0:
        raise ValueError("n must be positive")
    if confounding_strength <= 0:
        raise ValueError("Stage 1 requires nonzero confounding")
    if positivity_strength <= 0:
        raise ValueError("positivity_strength must be positive")
    if nonlinearity not in VALID_V3_NONLINEARITY:
        raise ValueError(
            f"nonlinearity must be one of {sorted(VALID_V3_NONLINEARITY)}"
        )
    if intervention not in {"observational", "fixed_stochastic"}:
        raise ValueError("intervention must be observational or fixed_stochastic")
    if intervention == "fixed_stochastic" and (fixed_policy is None or delta <= 0):
        raise ValueError("fixed_stochastic requires fixed_policy and positive delta")

    rng = np.random.default_rng(seed)
    state = base_config["state"]
    treatment = base_config["treatment"]
    collider = base_config["collider"]
    outcome = base_config["outcome"]
    stages = int(base_config["stages"])
    if stages != 3:
        raise ValueError("V3 Stage 1 requires exactly three decision times")

    c = rng.normal(size=n)
    s = rng.normal(size=n)
    hidden_u = rng.normal(size=n)
    current_l = float(state["l0_c"]) * c + rng.normal(
        scale=float(state["l0_noise_sd"]), size=n
    )
    previous_a = np.zeros(n, dtype=np.int8)
    output: dict[str, np.ndarray] = {
        "id": np.arange(n),
        "C": c,
        "S": s,
        "L0": current_l,
    }
    actions: list[np.ndarray] = []
    final_outcome_confounding = np.zeros(n)

    for stage in range(stages):
        z = rng.normal(size=n)
        output[f"Z{stage}"] = z
        if stage > 0:
            output[f"K{stage}"] = (
                float(collider["previous_a"]) * previous_a
                + float(collider["hidden_u"]) * hidden_u
                + rng.normal(scale=float(collider["noise_sd"]), size=n)
            )

        treatment_conf, outcome_conf = confounding_signal(
            c,
            current_l,
            previous_a.astype(float),
            nonlinearity,
            stage,
        )
        linear = float(treatment["intercept"]) + positivity_strength * (
            confounding_strength * treatment_conf
            + float(treatment["previous_a"]) * previous_a
            + float(treatment["instrument_z"]) * z
        )
        propensity = expit(linear)
        if intervention == "observational":
            action_probability = propensity
        else:
            assert fixed_policy is not None
            reference = np.clip(
                expit(
                    float(fixed_policy["intercept"])
                    + float(fixed_policy["c"]) * c
                    + float(fixed_policy["current_l"]) * current_l
                    + float(fixed_policy["previous_a"]) * previous_a
                ),
                float(fixed_policy["lower_bound"]),
                float(fixed_policy["upper_bound"]),
            )
            action_probability = incremental_probability(reference, delta)
            output[f"q_fixed_{stage}"] = action_probability

        action = rng.binomial(1, action_probability).astype(np.int8)
        output[f"g{stage}"] = propensity
        output[f"A{stage}"] = action
        actions.append(action)
        final_outcome_confounding = outcome_conf

        next_l = (
            float(state["next_l_previous_l"]) * current_l
            + float(state["next_l_previous_a"]) * action
            + float(state["next_l_c"]) * c
            + rng.normal(scale=float(state["next_l_noise_sd"]), size=n)
        )
        output[f"L{stage + 1}"] = next_l
        current_l = next_l
        previous_a = action

    cumulative_action = np.sum(np.column_stack(actions), axis=1)
    outcome_linear = (
        float(outcome["intercept"])
        + confounding_strength * final_outcome_confounding
        + float(outcome["prognostic_s"]) * s
        + float(outcome["hidden_u"]) * hidden_u
        + float(outcome["each_action"]) * cumulative_action
    )
    outcome_probability = expit(outcome_linear)
    output["outcome_probability"] = outcome_probability
    output["Y"] = (
        rng.binomial(1, outcome_probability).astype(np.int8)
        if sample_outcome
        else outcome_probability
    )
    return pd.DataFrame(output)
