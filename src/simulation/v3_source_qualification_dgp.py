"""V3 source-qualification DGP with an optional latent case-mix axis.

With ``latent_state_loading == 0`` this reproduces the frozen V2 source-gate
simulator.  A nonzero loading lets an unobserved baseline severity component
shift the current latent state while leaving the observation protocol itself
unchanged.  That axis is used only for the predeclared identifiability track.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit
from src.simulation.observed_known_graph_dgp import (
    _draw_observation,
    fixed_observed_probability,
)


OperatingIntervention = Literal["observational", "fixed_observed"]


def simulate_v3_source_qualification_dgp(
    n: int,
    seed: int,
    dgp_config: dict[str, object],
    observation_config: dict[str, float],
    policy: dict[str, float],
    positivity_strength: float,
    population_config: dict[str, float] | None = None,
    intervention: OperatingIntervention = "observational",
    delta: float = 1.0,
    sample_outcome: bool = False,
    include_hidden: bool = False,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")
    if intervention == "fixed_observed" and delta <= 0:
        raise ValueError("delta must be positive")
    stages = int(dgp_config["stages"])
    if stages != 3:
        raise NotImplementedError("V3 source benchmark has three stages")
    population = population_config or {}
    c_mean = float(population.get("c_mean", 0.0))
    s_mean = float(population.get("s_mean", 0.0))
    u_mean = float(population.get("u_mean", 0.0))
    latent_state_loading = float(population.get("latent_state_loading", 0.0))

    rng = np.random.default_rng(seed)
    state = dgp_config["state"]
    treatment = dgp_config["treatment"]
    collider = dgp_config["collider"]
    outcome = dgp_config["outcome"]

    c = rng.normal(loc=c_mean, size=n)
    s = rng.normal(loc=s_mean, size=n)
    u = rng.normal(loc=u_mean, size=n)
    current_l = (
        float(state["l0_c"]) * c
        + latent_state_loading * u
        + rng.normal(scale=float(state["l0_noise_sd"]), size=n)
    )
    previous_action = np.zeros(n, dtype=np.int8)
    previous_observed = np.zeros(n, dtype=np.int8)
    previous_proxy = np.zeros(n, dtype=float)
    previous_age = np.zeros(n, dtype=np.int16)
    output: dict[str, np.ndarray] = {
        "id": np.arange(n),
        "C": c,
        "S": s,
        "L0": current_l.copy(),
    }
    actions: list[np.ndarray] = []
    for stage in range(stages):
        z = rng.normal(size=n)
        output[f"Z{stage}"] = z
        if stage > 0:
            output[f"K{stage}"] = (
                float(collider["previous_a"]) * previous_action
                + float(collider["hidden_u"]) * u
                + rng.normal(scale=float(collider["noise_sd"]), size=n)
            )
        observed, measurement, proxy, age, observation_probability = _draw_observation(
            rng,
            current_l,
            previous_action,
            previous_observed,
            previous_proxy,
            previous_age,
            observation_config,
        )
        output[f"R{stage}"] = observed
        output[f"M{stage}"] = measurement
        output[f"Lproxy{stage}"] = proxy
        output[f"Lage{stage}"] = age
        output[f"r_probability{stage}"] = observation_probability

        behavior_linear = float(treatment["intercept"]) + positivity_strength * (
            float(treatment["c"]) * c
            + float(treatment["current_l"]) * current_l
            + float(treatment["previous_a"]) * previous_action
            + float(treatment["instrument_z"]) * z
        )
        behavior_probability = expit(behavior_linear)
        output[f"g{stage}"] = behavior_probability
        if intervention == "observational":
            action_probability = behavior_probability
        elif intervention == "fixed_observed":
            temporary = pd.DataFrame(
                {
                    "C": c,
                    f"Lproxy{stage}": proxy,
                    f"R{stage}": observed,
                    f"Lage{stage}": age,
                    **({f"A{stage - 1}": previous_action} if stage > 0 else {}),
                }
            )
            action_probability = fixed_observed_probability(
                temporary, stage, policy, delta
            )
            output[f"q_observed_{stage}"] = action_probability
        else:
            raise ValueError(f"unknown intervention: {intervention}")
        action = rng.binomial(1, action_probability).astype(np.int8)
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
        previous_action = action
        previous_observed = observed
        previous_proxy = proxy
        previous_age = age

    observed, measurement, proxy, age, observation_probability = _draw_observation(
        rng,
        current_l,
        previous_action,
        previous_observed,
        previous_proxy,
        previous_age,
        observation_config,
    )
    output["R3"] = observed
    output["M3"] = measurement
    output["Lproxy3"] = proxy
    output["Lage3"] = age
    output["r_probability3"] = observation_probability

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
