"""Safety-continuous source-outcome borrowing for V3.1B.

The module maps an already completed longitudinal source qualification and
protected-role selection into a continuous terminal-outcome weight.  It does
not fit a Gate, inspect outcomes, or change target-only transition/basis
semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd


REQUIRED_COMPONENT_COLUMNS = {
    "practical_margin",
    "componentwise_equivalence_lower",
    "componentwise_equivalence_upper",
    "component_equivalent_iut",
    "source_models_converged",
    "response_models_converged",
    "target_history_overlap_fraction",
    "source_weight_ess_fraction",
    "source_probability_clip_fraction",
    "maximum_weighted_absolute_smd",
}


@dataclass(frozen=True)
class SupportThresholds:
    minimum_target_overlap_fraction: float = 0.80
    minimum_source_weight_ess_fraction: float = 0.25
    maximum_source_weight_clip_fraction: float = 0.01
    maximum_weighted_absolute_smd: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_target_overlap_fraction < 1.0:
            raise ValueError("minimum target overlap must be in [0,1)")
        if not 0.0 <= self.minimum_source_weight_ess_fraction < 1.0:
            raise ValueError("minimum source ESS fraction must be in [0,1)")
        if self.maximum_source_weight_clip_fraction <= 0.0:
            raise ValueError("maximum source clipping must be positive")
        if self.maximum_weighted_absolute_smd <= 0.0:
            raise ValueError("maximum weighted SMD must be positive")


@dataclass(frozen=True)
class BorrowingWeight:
    weight: float
    minimum_slack: float
    component_minimum_slack: float
    overlap_slack: float
    ess_slack: float
    clipping_slack: float
    balance_slack: float
    eligible: bool
    zero_reason: str


def smoothstep_weight(slack: float, tau: float) -> float:
    """Return cubic smoothstep(max(slack,0)/tau), clipped to [0,1]."""
    slack = float(slack)
    tau = float(tau)
    if not np.isfinite(slack):
        raise ValueError("slack must be finite")
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be finite and positive")
    u = min(1.0, max(0.0, slack) / tau)
    return float(u * u * (3.0 - 2.0 * u))


def _validate_components(components: pd.DataFrame) -> None:
    if len(components) == 0:
        raise ValueError("source component frame must be nonempty")
    missing = REQUIRED_COMPONENT_COLUMNS.difference(components.columns)
    if missing:
        raise ValueError(f"source component frame missing columns: {sorted(missing)}")
    numeric = components[
        [
            "practical_margin",
            "componentwise_equivalence_lower",
            "componentwise_equivalence_upper",
            "target_history_overlap_fraction",
            "source_weight_ess_fraction",
            "source_probability_clip_fraction",
            "maximum_weighted_absolute_smd",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("source component diagnostics must be finite")
    if (components["practical_margin"].to_numpy(dtype=float) <= 0.0).any():
        raise ValueError("component practical margins must be positive")


def normalized_slacks(
    components: pd.DataFrame,
    thresholds: SupportThresholds,
) -> dict[str, float]:
    """Compute Gate-aligned component and support slacks."""
    _validate_components(components)
    margin = components["practical_margin"].to_numpy(dtype=float)
    lower = components["componentwise_equivalence_lower"].to_numpy(dtype=float)
    upper = components["componentwise_equivalence_upper"].to_numpy(dtype=float)
    component = (margin - np.maximum(np.abs(lower), np.abs(upper))) / margin

    overlap = float(components["target_history_overlap_fraction"].min())
    ess = float(components["source_weight_ess_fraction"].min())
    clipping = float(components["source_probability_clip_fraction"].max())
    balance = float(components["maximum_weighted_absolute_smd"].max())
    overlap_slack = (
        overlap - thresholds.minimum_target_overlap_fraction
    ) / (1.0 - thresholds.minimum_target_overlap_fraction)
    ess_slack = (
        ess - thresholds.minimum_source_weight_ess_fraction
    ) / (1.0 - thresholds.minimum_source_weight_ess_fraction)
    clipping_slack = (
        thresholds.maximum_source_weight_clip_fraction - clipping
    ) / thresholds.maximum_source_weight_clip_fraction
    balance_slack = (
        thresholds.maximum_weighted_absolute_smd - balance
    ) / thresholds.maximum_weighted_absolute_smd
    component_minimum = float(np.min(component))
    minimum = float(
        min(
            component_minimum,
            overlap_slack,
            ess_slack,
            clipping_slack,
            balance_slack,
        )
    )
    return {
        "minimum_slack": minimum,
        "component_minimum_slack": component_minimum,
        "overlap_slack": float(overlap_slack),
        "ess_slack": float(ess_slack),
        "clipping_slack": float(clipping_slack),
        "balance_slack": float(balance_slack),
    }


def safety_continuous_borrowing_weight(
    selection: Mapping[str, Any],
    tau: float,
    thresholds: SupportThresholds | None = None,
) -> BorrowingWeight:
    """Map one full-fit or refit selection result to a safe source weight."""
    thresholds = thresholds or SupportThresholds()
    decision = selection.get("decision")
    components = selection.get("components")
    if not isinstance(decision, Mapping):
        raise ValueError("selection must contain a decision mapping")
    if not isinstance(components, pd.DataFrame):
        raise ValueError("selection must contain a component DataFrame")
    slacks = normalized_slacks(components, thresholds)

    conditions = {
        "gate_not_pass": str(decision.get("gate_state")) != "PASS",
        "history_not_qualified": not bool(
            decision.get("history_sufficiency_qualified", False)
        ),
        "support_not_qualified": not bool(decision.get("support_qualified", False)),
        "component_not_equivalent": not bool(
            components["component_equivalent_iut"].astype(bool).all()
        ),
        "source_model_not_converged": not bool(
            components["source_models_converged"].astype(bool).all()
        ),
        "response_model_not_converged": not bool(
            components["response_models_converged"].astype(bool).all()
        ),
        "role_core_incomplete": not bool(selection.get("role_core_complete", False)),
    }
    failed = [name for name, value in conditions.items() if value]
    eligible = not failed
    weight = smoothstep_weight(slacks["minimum_slack"], tau) if eligible else 0.0
    if not 0.0 <= weight <= 1.0 or not np.isfinite(weight):
        raise AssertionError("SCB weight left [0,1]")
    return BorrowingWeight(
        weight=float(weight),
        eligible=eligible,
        zero_reason="|".join(failed),
        **slacks,
    )

