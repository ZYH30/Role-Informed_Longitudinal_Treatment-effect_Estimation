"""Frozen known-graph longitudinal data-generating process."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


Intervention = Literal[
    "observational", "incremental", "fixed_stochastic", "always", "never"
]


def expit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    output = np.empty_like(value)
    positive = value >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    negative_exp = np.exp(value[~positive])
    output[~positive] = negative_exp / (1.0 + negative_exp)
    return output


def incremental_probability(propensity: np.ndarray, delta: float) -> np.ndarray:
    denominator = 1.0 - propensity + delta * propensity
    return delta * propensity / denominator


def simulate_longitudinal_dgp(
    n: int,
    seed: int,
    config: dict[str, object],
    positivity_strength: float,
    intervention: Intervention = "observational",
    delta: float = 1.0,
    sample_outcome: bool = True,
    include_hidden: bool = False,
    fixed_policy: dict[str, float] | None = None,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")
    if intervention in {"incremental", "fixed_stochastic"} and delta <= 0:
        raise ValueError("delta must be positive")
    if intervention == "fixed_stochastic" and fixed_policy is None:
        raise ValueError("fixed_policy is required for fixed_stochastic intervention")
    rng = np.random.default_rng(seed)
    state = config["state"]
    treatment = config["treatment"]
    collider = config["collider"]
    outcome = config["outcome"]
    stages = int(config["stages"])

    c = rng.normal(size=n)
    s = rng.normal(size=n)
    u = rng.normal(size=n)
    current_l = float(state["l0_c"]) * c + rng.normal(
        scale=float(state["l0_noise_sd"]), size=n
    )
    previous_a = np.zeros(n, dtype=np.int8)
    output: dict[str, np.ndarray] = {"id": np.arange(n), "C": c, "S": s, "L0": current_l}
    actions: list[np.ndarray] = []
    for stage in range(stages):
        z = rng.normal(size=n)
        output[f"Z{stage}"] = z
        if stage > 0:
            k = (
                float(collider["previous_a"]) * previous_a
                + float(collider["hidden_u"]) * u
                + rng.normal(scale=float(collider["noise_sd"]), size=n)
            )
            output[f"K{stage}"] = k
        linear = float(treatment["intercept"]) + positivity_strength * (
            float(treatment["c"]) * c
            + float(treatment["current_l"]) * current_l
            + float(treatment["previous_a"]) * previous_a
            + float(treatment["instrument_z"]) * z
        )
        propensity = expit(linear)
        if intervention == "observational":
            action_probability = propensity
        elif intervention == "incremental":
            action_probability = incremental_probability(propensity, delta)
        elif intervention == "fixed_stochastic":
            assert fixed_policy is not None
            reference_probability = expit(
                float(fixed_policy["intercept"])
                + float(fixed_policy["c"]) * c
                + float(fixed_policy["current_l"]) * current_l
                + float(fixed_policy["previous_a"]) * previous_a
            )
            reference_probability = np.clip(
                reference_probability,
                float(fixed_policy["lower_bound"]),
                float(fixed_policy["upper_bound"]),
            )
            action_probability = incremental_probability(reference_probability, delta)
            output[f"q_fixed_{stage}"] = action_probability
        elif intervention == "always":
            action_probability = np.ones(n)
        elif intervention == "never":
            action_probability = np.zeros(n)
        else:
            raise ValueError(f"unknown intervention: {intervention}")
        if intervention == "always":
            action = np.ones(n, dtype=np.int8)
        elif intervention == "never":
            action = np.zeros(n, dtype=np.int8)
        else:
            action = rng.binomial(1, action_probability).astype(np.int8)
        output[f"g{stage}"] = propensity
        output[f"A{stage}"] = action
        actions.append(action)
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
        + float(outcome["c"]) * c
        + float(outcome["final_l"]) * current_l
        + float(outcome["prognostic_s"]) * s
        + float(outcome["hidden_u"]) * u
        + float(outcome["each_action"]) * cumulative_action
    )
    outcome_probability = expit(outcome_linear)
    output["outcome_probability"] = outcome_probability
    output["Y"] = (
        rng.binomial(1, outcome_probability).astype(np.int8)
        if sample_outcome
        else outcome_probability
    )
    if include_hidden:
        output["U_hidden"] = u
    return pd.DataFrame(output)


def ordered_observed_columns(stages: int = 3) -> list[str]:
    if stages != 3:
        raise NotImplementedError("frozen v1 benchmark has three stages")
    return [
        "id",
        "C",
        "S",
        "L0",
        "Z0",
        "A0",
        "L1",
        "Z1",
        "K1",
        "A1",
        "L2",
        "Z2",
        "K2",
        "A2",
        "L3",
        "Y",
    ]


def role_informed_q_features() -> dict[int, list[str]]:
    return {
        0: ["C", "S", "L0"],
        1: ["C", "S", "L0", "A0", "L1"],
        2: ["C", "S", "L0", "A0", "L1", "A1", "L2"],
    }
