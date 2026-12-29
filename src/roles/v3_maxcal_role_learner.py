"""Candidate-level multiplicity calibration for protected nonlinear rescue."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.roles.v3_protected_role_learner import build_protected_role_records


UNCALIBRATED_METHOD = "v3_protected_joint_rescue_uncalibrated"
MAXCAL_METHOD = "v3_protected_maxcal_joint_rescue"


def maxcal_score_status(
    maximum_correlation: float,
    maximum_z: float,
    correlation_margin: float,
    maxcal_z_threshold: float,
) -> str:
    practical = float(maximum_correlation) >= correlation_margin
    statistical = float(maximum_z) >= maxcal_z_threshold
    if practical and statistical:
        return "unsafe"
    if not practical and not statistical:
        return "safe"
    return "uncertain"


def add_maxcal_status(
    evidence: pd.DataFrame,
    correlation_margin: float,
    maxcal_z_threshold: float,
) -> pd.DataFrame:
    output = evidence.copy()
    output["conditional_score_status_uncalibrated"] = output[
        "conditional_score_status"
    ]
    output["conditional_score_status_maxcal"] = [
        maxcal_score_status(correlation, z_value, correlation_margin, maxcal_z_threshold)
        for correlation, z_value in zip(
            output["maximum_conditional_correlation"],
            output["maximum_conditional_z"],
        )
    ]
    return output


def build_calibrated_role_records(
    evidence: pd.DataFrame,
    v2_roles: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    if method not in {UNCALIBRATED_METHOD, MAXCAL_METHOD}:
        raise ValueError(f"unknown max-calibration method: {method}")
    working = evidence.copy()
    if method == MAXCAL_METHOD:
        working["conditional_score_status"] = working[
            "conditional_score_status_maxcal"
        ]
    else:
        working["conditional_score_status"] = working[
            "conditional_score_status_uncalibrated"
        ]
    records = build_protected_role_records(
        working, v2_roles, "v3_protected_joint_rescue"
    )
    records["method"] = method
    records["candidate_level_max_calibrated"] = method == MAXCAL_METHOD
    return records
