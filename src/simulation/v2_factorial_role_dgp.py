"""Track-O factorial DGP for the frozen v2 dynamic-role comparison.

The module changes structural-equation parameters at generation time.  It never
post-processes generated columns based on outcomes.  All role candidates are
fully observed, so role recovery is not conflated with a hidden-state ceiling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability


VALID_NONLINEARITY = {
    "linear",
    "mild_nonlinear",
    "strong_nonlinear",
    "interaction_rich",
}


def _centered_square(value: np.ndarray) -> np.ndarray:
    return np.square(value) - 1.0


def _confounding_signal(
    c: np.ndarray,
    current_l: np.ndarray,
    previous_a: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return treatment- and outcome-facing nonlinear confounding signals."""
    if mode == "linear":
        return 0.65 * c + 0.90 * current_l, 0.40 * c + 0.60 * current_l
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
    if mode == "strong_nonlinear":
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
    if mode == "interaction_rich":
        interaction = np.clip(c * current_l, -4.0, 4.0)
        treatment = (
            0.48 * c
            + 0.62 * current_l
            + 0.24 * interaction
            + 0.14 * previous_a * current_l
        )
        outcome = (
            0.30 * c
            + 0.42 * current_l
            + 0.22 * interaction
            + 0.12 * previous_a * current_l
        )
        return treatment, outcome
    raise ValueError(f"unknown nonlinearity mode: {mode}")


def simulate_v2_factorial_role_dgp(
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
    """Generate one fully observed, three-decision Track-O trajectory sample."""
    if n <= 0:
        raise ValueError("n must be positive")
    if confounding_strength <= 0:
        raise ValueError("role benchmark requires nonzero confounding")
    if positivity_strength <= 0:
        raise ValueError("positivity_strength must be positive")
    if intervention not in {"observational", "fixed_stochastic"}:
        raise ValueError("intervention must be observational or fixed_stochastic")
    if intervention == "fixed_stochastic" and (fixed_policy is None or delta <= 0):
        raise ValueError("fixed_stochastic requires fixed_policy and positive delta")
    if nonlinearity not in VALID_NONLINEARITY:
        raise ValueError(f"nonlinearity must be one of {sorted(VALID_NONLINEARITY)}")

    rng = np.random.default_rng(seed)
    state = base_config["state"]
    treatment = base_config["treatment"]
    collider = base_config["collider"]
    outcome = base_config["outcome"]
    stages = int(base_config["stages"])
    if stages != 3:
        raise ValueError("frozen v2 role benchmark requires exactly three stages")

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

        treatment_conf, outcome_conf = _confounding_signal(
            c, current_l, previous_a.astype(float), nonlinearity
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
