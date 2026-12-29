"""Intersection-union equivalence layer for the frozen V3 HS-OMT gate.

Only the empirical PASS composition changes here.  Component estimates,
standard errors, practical margins, max-multiplier p-values, FAIL flags,
support diagnostics, and history-sufficiency qualification are inherited from
the parent HS-OMT evaluation and checked for consistency by the runner.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, Mapping

import numpy as np
import pandas as pd


REQUIRED_COMPONENT_COLUMNS = {
    "method",
    "component",
    "channel",
    "estimate",
    "standard_error",
    "max_adjusted_p_value",
    "practical_margin",
    "component_failed",
    "component_equivalent",
}


def normal_equivalence_critical_value(coverage: float) -> float:
    """Return the two-sided normal critical value for a TOST interval."""
    coverage = float(coverage)
    if not 0.0 < coverage < 1.0:
        raise ValueError("component interval coverage must be between zero and one")
    return float(NormalDist().inv_cdf(0.5 + coverage / 2.0))


def build_iut_component_results(
    parent_components: pd.DataFrame,
    *,
    coverage: float,
    parent_method: str = "hs_omt",
    new_method: str = "hs_iut_omt",
    expected_critical_value: float | None = None,
) -> pd.DataFrame:
    """Re-express parent component results under componentwise TOST/IUT."""
    missing = sorted(REQUIRED_COMPONENT_COLUMNS.difference(parent_components.columns))
    if missing:
        raise ValueError(f"IUT component layer missing columns: {missing}")
    if len(parent_components) != 6:
        raise ValueError("IUT layer requires exactly six rate/value-time components")
    if set(parent_components["method"].astype(str)) != {parent_method}:
        raise ValueError("IUT layer received a method other than its frozen parent")
    if parent_components["component"].nunique() != 6:
        raise ValueError("IUT layer requires six unique components")
    if set(parent_components["channel"].astype(str)) != {"rate", "value"}:
        raise ValueError("IUT layer requires rate and value channels")

    numeric_columns = [
        "estimate",
        "standard_error",
        "max_adjusted_p_value",
        "practical_margin",
    ]
    numeric = parent_components[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("IUT layer received nonfinite parent statistics")
    if (parent_components["standard_error"].to_numpy(dtype=float) <= 0).any():
        raise ValueError("IUT layer requires positive standard errors")
    if (parent_components["practical_margin"].to_numpy(dtype=float) <= 0).any():
        raise ValueError("IUT layer requires positive practical margins")

    critical = normal_equivalence_critical_value(coverage)
    if expected_critical_value is not None and not np.isclose(
        critical,
        float(expected_critical_value),
        rtol=0.0,
        atol=1e-14,
    ):
        raise AssertionError("configured IUT critical value differs from normal quantile")

    output = parent_components.copy()
    estimate = output["estimate"].to_numpy(dtype=float)
    standard_error = output["standard_error"].to_numpy(dtype=float)
    margin = output["practical_margin"].to_numpy(dtype=float)
    lower = estimate - critical * standard_error
    upper = estimate + critical * standard_error
    equivalent = (lower >= -margin) & (upper <= margin)

    output["parent_method"] = parent_method
    output["parent_component_equivalent_max"] = output[
        "component_equivalent"
    ].astype(bool)
    output["method"] = new_method
    output["componentwise_equivalence_coverage"] = float(coverage)
    output["componentwise_equivalence_critical_value"] = critical
    output["componentwise_equivalence_lower"] = lower
    output["componentwise_equivalence_upper"] = upper
    output["component_equivalent_iut"] = equivalent
    output["component_equivalent"] = equivalent
    output["equivalence_joint_rule"] = "intersection_union_all_components"
    output["failure_rule_unchanged"] = True
    return output


def _support_reasons(
    parent_decision: Mapping[str, Any],
    qualification: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []
    if float(parent_decision["minimum_target_history_overlap_fraction"]) < float(
        qualification["minimum_target_overlap_fraction"]
    ):
        reasons.append("target_history_overlap_insufficient")
    if float(parent_decision["minimum_source_weight_ess_fraction"]) < float(
        qualification["minimum_source_weight_ess_fraction"]
    ):
        reasons.append("source_weight_ess_insufficient")
    if float(parent_decision["maximum_source_probability_clip_fraction"]) > float(
        qualification["maximum_source_weight_clip_fraction"]
    ):
        reasons.append("source_probability_clipping_excessive")
    if float(parent_decision["maximum_weighted_absolute_smd"]) > float(
        qualification["maximum_weighted_absolute_smd"]
    ):
        reasons.append("history_balance_insufficient")
    return reasons


def classify_iut_gate(
    parent_decision: Mapping[str, Any],
    iut_components: pd.DataFrame,
    *,
    qualification: Mapping[str, Any],
    coverage: float,
    parent_method: str = "hs_omt",
    new_method: str = "hs_iut_omt",
) -> dict[str, Any]:
    """Classify HS-IUT-OMT while preserving parent safety qualifications."""
    if str(parent_decision["method"]) != parent_method:
        raise ValueError("IUT decision layer received a method other than its parent")
    if len(iut_components) != 6 or iut_components["component"].nunique() != 6:
        raise ValueError("IUT decision requires exactly six unique components")
    if set(iut_components["method"].astype(str)) != {new_method}:
        raise ValueError("IUT component method label is inconsistent")

    failed = iut_components["component_failed"].astype(bool)
    equivalent = iut_components["component_equivalent_iut"].astype(bool)
    empirical_fail = bool(failed.any())
    empirical_pass = bool(equivalent.all()) and not empirical_fail
    empirical_state = (
        "FAIL" if empirical_fail else ("PASS" if empirical_pass else "UNCERTAIN")
    )
    rate_failed = bool(
        iut_components.loc[iut_components["channel"].eq("rate"), "component_failed"]
        .astype(bool)
        .any()
    )
    value_failed = bool(
        iut_components.loc[iut_components["channel"].eq("value"), "component_failed"]
        .astype(bool)
        .any()
    )
    if rate_failed != bool(parent_decision["rate_branch_failed"]):
        raise AssertionError("IUT changed the parent rate FAIL branch")
    if value_failed != bool(parent_decision["value_branch_failed"]):
        raise AssertionError("IUT changed the parent value FAIL branch")

    support_reasons = _support_reasons(parent_decision, qualification)
    support_qualified = not support_reasons
    if support_qualified != bool(parent_decision["support_qualified"]):
        raise AssertionError("IUT reconstruction changed parent support qualification")

    reasons: list[str] = []
    if not bool(parent_decision["history_sufficiency_qualified"]):
        state = "UNCERTAIN"
        reasons.append("observed_history_sufficiency_not_identified")
    elif not support_qualified:
        state = "UNCERTAIN"
        reasons.extend(support_reasons)
    else:
        state = empirical_state
        if state == "FAIL":
            failed_channels = sorted(
                iut_components.loc[failed, "channel"].astype(str).unique()
            )
            reasons.extend(
                f"{channel}_conditional_incompatibility"
                for channel in failed_channels
            )
        elif state == "PASS":
            reasons.append("componentwise_tost_intersection_union_equivalence")
        else:
            reasons.append("componentwise_equivalence_interval_crosses_margin")

    output = dict(parent_decision)
    output.update(
        {
            "method": new_method,
            "empirical_compatibility_state": empirical_state,
            "identification_qualified_state": state,
            "gate_state": state,
            "gate_reason": "|".join(reasons),
            "source_action": {
                "PASS": "transport_eligible",
                "UNCERTAIN": "target_local_sensitivity_or_partial_pooling",
                "FAIL": "target_local_refit_or_stop_if_unsupported",
            }[state],
            "rate_branch_failed": rate_failed,
            "value_branch_failed": value_failed,
            "all_components_equivalent": empirical_pass,
            "all_components_equivalent_iut": empirical_pass,
            "parent_all_components_equivalent_max": bool(
                parent_decision["all_components_equivalent"]
            ),
            "support_qualified": support_qualified,
            "equivalence_joint_rule": "intersection_union_all_components",
            "componentwise_equivalence_coverage": float(coverage),
            "componentwise_equivalence_critical_value": normal_equivalence_critical_value(
                coverage
            ),
            "failure_rule_unchanged": True,
            "parent_empirical_compatibility_state": parent_decision[
                "empirical_compatibility_state"
            ],
            "parent_identification_qualified_state": parent_decision[
                "identification_qualified_state"
            ],
        }
    )
    return output

