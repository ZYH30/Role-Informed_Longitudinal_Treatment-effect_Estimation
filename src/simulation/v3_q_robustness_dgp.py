"""Structural-Q stress DGP for V3 Stage 3.

The treatment, instrument, collider, role, and fixed-policy mechanisms are
inherited from the V2 factorial DGP.  Only prespecified outcome-action or state
transition equations may differ.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.simulation.known_graph_dgp import expit, incremental_probability
from src.simulation.v2_factorial_role_dgp import (
    VALID_NONLINEARITY,
    _confounding_signal,
)


def _validate_structure(structure: dict[str, Any], stages: int) -> None:
    required = {
        "name",
        "action_coefficients",
        "action_modifier_c",
        "action_modifier_l",
        "transition_tanh_l",
        "transition_tanh_scale",
    }
    missing = required.difference(structure)
    if missing:
        raise ValueError(f"missing Q-stress structure fields: {sorted(missing)}")
    coefficients = list(structure["action_coefficients"])
    if len(coefficients) != stages or not np.isfinite(coefficients).all():
        raise ValueError("action_coefficients must be finite and match stages")
    numeric = [
        structure["action_modifier_c"],
        structure["action_modifier_l"],
        structure["transition_tanh_l"],
        structure["transition_tanh_scale"],
    ]
    if not np.isfinite(np.asarray(numeric, dtype=float)).all():
        raise ValueError("Q-stress structure parameters must be finite")
    if float(structure["transition_tanh_scale"]) <= 0.0:
        raise ValueError("transition_tanh_scale must be positive")


def simulate_v3_q_robustness_dgp(
    n: int,
    seed: int,
    base_config: dict[str, Any],
    confounding_strength: float,
    nonlinearity: str,
    positivity_strength: float,
    structure: dict[str, Any],
    intervention: str = "observational",
    delta: float = 1.0,
    fixed_policy: dict[str, float] | None = None,
    sample_outcome: bool = True,
) -> pd.DataFrame:
    """Generate a three-decision trajectory under a frozen Q-stress structure."""
    if n <= 0:
        raise ValueError("n must be positive")
    if confounding_strength <= 0.0 or positivity_strength <= 0.0:
        raise ValueError("confounding and positivity strengths must be positive")
    if nonlinearity not in VALID_NONLINEARITY:
        raise ValueError(f"unknown nonlinearity mode: {nonlinearity}")
    if intervention not in {"observational", "fixed_stochastic"}:
        raise ValueError("intervention must be observational or fixed_stochastic")
    if intervention == "fixed_stochastic" and (fixed_policy is None or delta <= 0.0):
        raise ValueError("fixed_stochastic requires fixed_policy and positive delta")

    stages = int(base_config["stages"])
    if stages != 3:
        raise ValueError("Stage-3 stress benchmark requires exactly three stages")
    _validate_structure(structure, stages)
    state = base_config["state"]
    treatment = base_config["treatment"]
    collider = base_config["collider"]
    outcome = base_config["outcome"]
    coefficients = np.asarray(structure["action_coefficients"], dtype=float)

    rng = np.random.default_rng(seed)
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
    action_histories: list[np.ndarray] = []
    final_outcome_confounding = np.zeros(n)

    for stage in range(stages):
        action_histories.append(current_l.copy())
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

        transition_mean = (
            float(state["next_l_previous_l"]) * current_l
            + float(state["next_l_previous_a"]) * action
            + float(state["next_l_c"]) * c
            + float(structure["transition_tanh_l"])
            * np.tanh(float(structure["transition_tanh_scale"]) * current_l)
        )
        next_l = transition_mean + rng.normal(
            scale=float(state["next_l_noise_sd"]), size=n
        )
        output[f"L{stage + 1}"] = next_l
        current_l = next_l
        previous_a = action

    action_contribution = np.zeros(n)
    modifier_c = float(structure["action_modifier_c"])
    modifier_l = float(structure["action_modifier_l"])
    for stage, (action, history_l) in enumerate(zip(actions, action_histories, strict=True)):
        coefficient = (
            coefficients[stage]
            + modifier_c * np.tanh(c)
            + modifier_l * np.tanh(history_l)
        )
        action_contribution += coefficient * action
    outcome_linear = (
        float(outcome["intercept"])
        + confounding_strength * final_outcome_confounding
        + float(outcome["prognostic_s"]) * s
        + float(outcome["hidden_u"]) * hidden_u
        + action_contribution
    )
    outcome_probability = expit(outcome_linear)
    output["outcome_probability"] = outcome_probability
    output["Y"] = (
        rng.binomial(1, outcome_probability).astype(np.int8)
        if sample_outcome
        else outcome_probability
    )
    return pd.DataFrame(output)
