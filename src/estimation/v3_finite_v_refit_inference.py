"""Finite-V calibration for honest two-sample delete-group refit inference.

This module does not alter a point estimate or a delete-group variance.  It
only supplies the fixed-V Student critical value.  A target-only estimate uses
``t_(G_target-1)``.  When independent target and source variance components
are added, their effective degrees of freedom use the positive-component
Welch--Satterthwaite approximation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy.stats import t


NORMAL_975 = 1.959963984540054


def satterthwaite_degrees_of_freedom(
    target_variance: float,
    source_variance: float,
    target_groups: int,
    source_groups: int,
) -> float:
    """Return effective df for a sum of independent jackknife variances.

    ``source_groups == 0`` denotes a target-only estimator and requires a zero
    source variance.  Positive source variance requires at least two source
    groups.  Zero-valued components are handled by their continuous limit.
    """
    target_variance = float(target_variance)
    source_variance = float(source_variance)
    target_groups = int(target_groups)
    source_groups = int(source_groups)
    if target_groups < 2:
        raise ValueError("target_groups must be at least two")
    if not np.isfinite([target_variance, source_variance]).all():
        raise ValueError("variance components must be finite")
    if target_variance < 0.0 or source_variance < 0.0:
        raise ValueError("variance components must be nonnegative")
    if source_groups == 0:
        if not math.isclose(source_variance, 0.0, rel_tol=0.0, abs_tol=1e-20):
            raise ValueError("positive source variance requires source groups")
        if target_variance <= 0.0:
            raise ValueError("total refit variance must be positive")
        return float(target_groups - 1)
    if source_groups < 2:
        raise ValueError("source_groups must be zero or at least two")

    total = target_variance + source_variance
    if total <= 0.0:
        raise ValueError("total refit variance must be positive")
    denominator = (
        target_variance**2 / float(target_groups - 1)
        + source_variance**2 / float(source_groups - 1)
    )
    if denominator <= 0.0 or not np.isfinite(denominator):
        raise FloatingPointError("invalid Satterthwaite denominator")
    degrees_of_freedom = total**2 / denominator
    if not np.isfinite(degrees_of_freedom) or degrees_of_freedom <= 0.0:
        raise FloatingPointError("invalid Satterthwaite degrees of freedom")
    return float(degrees_of_freedom)


def finite_v_refit_interval(
    inference: Mapping[str, Any],
    alpha: float = 0.05,
) -> dict[str, float | int | bool | str]:
    """Add a finite-V interval to an existing two-sample refit result."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    target_variance = float(inference["target_delete_group_variance"])
    source_variance = float(inference["source_delete_group_variance"])
    refit_variance = float(inference["refit_variance"])
    refit_se = float(inference["refit_se"])
    estimate = float(inference["estimate"])
    target_groups = int(inference["target_delete_groups"])
    source_groups = int(inference["source_delete_groups"])
    if not math.isclose(
        refit_variance,
        target_variance + source_variance,
        rel_tol=1e-10,
        abs_tol=1e-15,
    ):
        raise AssertionError("refit variance is not the component sum")
    if not math.isclose(
        refit_se**2, refit_variance, rel_tol=1e-10, abs_tol=1e-15
    ):
        raise AssertionError("refit SE is not the square root of variance")
    degrees_of_freedom = satterthwaite_degrees_of_freedom(
        target_variance,
        source_variance,
        target_groups,
        source_groups,
    )
    critical_value = float(t.ppf(1.0 - float(alpha) / 2.0, degrees_of_freedom))
    if not np.isfinite(critical_value) or critical_value <= 0.0:
        raise FloatingPointError("invalid finite-V critical value")
    half_width = critical_value * refit_se
    return {
        "finite_v_estimate": estimate,
        "finite_v_refit_se": refit_se,
        "finite_v_method": (
            "target_t" if source_groups == 0 else "two_component_welch_satterthwaite_t"
        ),
        "finite_v_alpha": float(alpha),
        "finite_v_variance_components": 1 if source_groups == 0 else 2,
        "finite_v_estimate": estimate,
        "finite_v_refit_se": refit_se,
        "finite_v_effective_df": degrees_of_freedom,
        "finite_v_critical_value": critical_value,
        "finite_v_ci_lower": estimate - half_width,
        "finite_v_ci_upper": estimate + half_width,
        "finite_v_to_normal_width_ratio": critical_value / NORMAL_975,
        "finite_v_point_estimate_unchanged": True,
        "finite_v_refit_se_unchanged": True,
    }
