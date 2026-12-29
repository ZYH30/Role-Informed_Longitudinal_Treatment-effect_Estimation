"""Known-graph longitudinal DGP with treatment-dependent observation channels."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability


ObservedIntervention = Literal["observational", "fixed_observed"]


def carry_forward_proxy(
    observed: np.ndarray,
    measurement: np.ndarray,
    previous_proxy: np.ndarray,
    previous_age: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply history-only carry-forward; never-observed histories start at zero."""
    observed = np.asarray(observed, dtype=bool)
    proxy = np.where(observed, measurement, previous_proxy)
    age = np.where(observed, 0, previous_age + 1).astype(np.int16)
    return proxy.astype(float), age


def fixed_observed_probability(
    data: pd.DataFrame,
    stage: int,
    policy: dict[str, float],
    delta: float,
) -> np.ndarray:
    """Fixed stochastic target using only decision-time observed history."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    previous_action = (
        data[f"A{stage - 1}"].to_numpy(dtype=float)
        if stage > 0
        else np.zeros(len(data))
    )
    linear = (
        float(policy["intercept"])
        + float(policy["c"]) * data["C"].to_numpy(dtype=float)
        + float(policy["current_proxy"])
        * data[f"Lproxy{stage}"].to_numpy(dtype=float)
        + float(policy["current_observed"])
        * data[f"R{stage}"].to_numpy(dtype=float)
        + float(policy["current_age"])
        * data[f"Lage{stage}"].to_numpy(dtype=float)
        + float(policy["previous_action"]) * previous_action
    )
    reference = np.clip(
        expit(linear), float(policy["lower_bound"]), float(policy["upper_bound"])
    )
    return incremental_probability(reference, delta)


def _draw_observation(
    rng: np.random.Generator,
    current_l: np.ndarray,
    previous_action: np.ndarray,
    previous_observed: np.ndarray,
    previous_proxy: np.ndarray,
    previous_age: np.ndarray,
    observation: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    linear = (
        float(observation["observation_intercept"])
        + float(observation["severity_abs"]) * np.abs(current_l)
        + float(observation["previous_action"]) * previous_action
        + float(observation["previous_observed"]) * previous_observed
    )
    probability = expit(linear)
    observed = rng.binomial(1, probability).astype(np.int8)
    latent_measurement = (
        float(observation["measurement_bias"])
        + float(observation["measurement_scale"]) * current_l
        + rng.normal(
            scale=float(observation["measurement_noise_sd"]), size=len(current_l)
        )
    )
    measurement = np.where(observed == 1, latent_measurement, np.nan)
    proxy, age = carry_forward_proxy(
        observed == 1, latent_measurement, previous_proxy, previous_age
    )
    return observed, measurement, proxy, age, probability


def simulate_observed_longitudinal_dgp(
    n: int,
    seed: int,
    dgp_config: dict[str, object],
    observation_config: dict[str, float],
    policy: dict[str, float],
    positivity_strength: float,
    intervention: ObservedIntervention = "observational",
    delta: float = 1.0,
    sample_outcome: bool = True,
    include_hidden: bool = False,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")
    if intervention == "fixed_observed" and delta <= 0:
        raise ValueError("delta must be positive")
    stages = int(dgp_config["stages"])
    if stages != 3:
        raise NotImplementedError("frozen observation benchmark has three stages")
    rng = np.random.default_rng(seed)
    state = dgp_config["state"]
    treatment = dgp_config["treatment"]
    collider = dgp_config["collider"]
    outcome = dgp_config["outcome"]

    c = rng.normal(size=n)
    s = rng.normal(size=n)
    u = rng.normal(size=n)
    current_l = float(state["l0_c"]) * c + rng.normal(
        scale=float(state["l0_noise_sd"]), size=n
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
                    **(
                        {f"A{stage - 1}": previous_action}
                        if stage > 0
                        else {}
                    ),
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

    # L3 is a post-A2 state used by the role learner's next-state channel.  Its
    # observation is generated after A2 and is never exposed at an earlier time.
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


def proxy_role_discovery_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Replace latent L nodes with history-valid proxies for role discovery."""
    output = data.copy()
    for stage in range(4):
        output[f"L{stage}"] = output[f"Lproxy{stage}"]
    return output


def oracle_g_features(stage: int) -> list[str]:
    return ["C"] + [f"L{index}" for index in range(stage + 1)] + [
        f"A{index}" for index in range(stage)
    ]


def observed_g_features(stage: int, include_process: bool = True) -> list[str]:
    features = ["C"] + [f"Lproxy{index}" for index in range(stage + 1)]
    if include_process:
        features += [f"R{index}" for index in range(stage + 1)]
        features += [f"Lage{index}" for index in range(stage + 1)]
    return features + [f"A{index}" for index in range(stage)]


def observed_q_features(stage: int, include_process: bool = True) -> list[str]:
    return ["S"] + observed_g_features(stage, include_process=include_process)
