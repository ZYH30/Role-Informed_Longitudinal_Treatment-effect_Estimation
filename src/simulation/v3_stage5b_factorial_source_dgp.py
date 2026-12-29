"""Environment-aware Track-O DGP for V3 Stage 5B whole-pipeline inference.

The frozen V2 factorial equations remain the scientific base.  This adapter
adds source-versus-target population and observational-treatment-policy axes
used by the already frozen Stage-4 source scenarios.  Measurement-process
changes are attached separately because they do not alter the latent causal
state in fully observed Track O.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability
from src.simulation.v2_factorial_role_dgp import (
    VALID_NONLINEARITY,
    _confounding_signal,
    simulate_v2_factorial_role_dgp,
)


VALID_ENVIRONMENTS = {"discovery", "test"}


def environment_profile(
    scenario: Mapping[str, Any], environment: str
) -> dict[str, float]:
    """Return the pre-outcome population/policy profile for one environment."""
    if environment not in VALID_ENVIRONMENTS:
        raise ValueError(f"environment must be one of {sorted(VALID_ENVIRONMENTS)}")
    target = environment == "test"
    return {
        "c_mean": float(scenario.get("target_c_mean", 0.0)) if target else 0.0,
        "s_mean": 0.0,
        "u_mean": float(scenario.get("target_u_mean", 0.0)) if target else 0.0,
        "latent_state_loading": float(scenario.get("latent_state_loading", 0.0)),
        "treatment_policy_fraction": (
            float(scenario.get("treatment_policy_fraction", 0.0)) if target else 0.0
        ),
    }


def simulate_v3_stage5b_factorial_source_dgp(
    n: int,
    seed: int,
    base_config: Mapping[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    positivity_strength: float,
    scenario: Mapping[str, Any],
    environment: str,
    treatment_policy_shift: Mapping[str, float],
    intervention: str = "observational",
    delta: float = 1.0,
    fixed_policy: Mapping[str, float] | None = None,
    sample_outcome: bool = True,
) -> pd.DataFrame:
    """Generate source/target trajectories under frozen factorial equations."""
    if n <= 0:
        raise ValueError("n must be positive")
    if confounding_strength <= 0 or positivity_strength <= 0:
        raise ValueError("confounding and positivity strengths must be positive")
    if nonlinearity not in VALID_NONLINEARITY:
        raise ValueError(f"nonlinearity must be one of {sorted(VALID_NONLINEARITY)}")
    if intervention not in {"observational", "fixed_stochastic"}:
        raise ValueError("intervention must be observational or fixed_stochastic")
    if intervention == "fixed_stochastic" and (fixed_policy is None or delta <= 0):
        raise ValueError("fixed_stochastic requires fixed_policy and positive delta")

    profile = environment_profile(scenario, environment)
    if all(value == 0.0 for value in profile.values()):
        # This branch is intentionally delegated to the frozen simulator so
        # stable/rate-only latent trajectories remain bitwise reproducible.
        return simulate_v2_factorial_role_dgp(
            n,
            seed,
            dict(base_config),
            confounding_strength,
            nonlinearity,
            positivity_strength,
            intervention=intervention,
            delta=delta,
            fixed_policy=None if fixed_policy is None else dict(fixed_policy),
            sample_outcome=sample_outcome,
        )

    required_shift = {"intercept", "c", "current_l", "previous_a", "instrument_z"}
    missing_shift = sorted(required_shift.difference(treatment_policy_shift))
    if missing_shift:
        raise ValueError(f"treatment policy shift missing keys: {missing_shift}")

    rng = np.random.default_rng(int(seed))
    state = base_config["state"]
    treatment = base_config["treatment"]
    collider = base_config["collider"]
    outcome = base_config["outcome"]
    stages = int(base_config["stages"])
    if stages != 3:
        raise ValueError("Stage-5B factorial source DGP requires three stages")

    c = rng.normal(loc=profile["c_mean"], size=n)
    s = rng.normal(loc=profile["s_mean"], size=n)
    hidden_u = rng.normal(loc=profile["u_mean"], size=n)
    current_l = (
        float(state["l0_c"]) * c
        + profile["latent_state_loading"] * hidden_u
        + rng.normal(scale=float(state["l0_noise_sd"]), size=n)
    )
    previous_a = np.zeros(n, dtype=np.int8)
    output: dict[str, np.ndarray] = {
        "id": np.arange(n),
        "C": c,
        "S": s,
        "L0": current_l.copy(),
    }
    actions: list[np.ndarray] = []
    final_outcome_confounding = np.zeros(n)
    policy_fraction = profile["treatment_policy_fraction"]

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
        environment_shift = policy_fraction * (
            float(treatment_policy_shift["c"]) * c
            + float(treatment_policy_shift["current_l"]) * current_l
            + float(treatment_policy_shift["previous_a"]) * previous_a
            + float(treatment_policy_shift["instrument_z"]) * z
        )
        linear = (
            float(treatment["intercept"])
            + policy_fraction * float(treatment_policy_shift["intercept"])
            + positivity_strength
            * (
                confounding_strength * treatment_conf
                + float(treatment["previous_a"]) * previous_a
                + float(treatment["instrument_z"]) * z
                + environment_shift
            )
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
