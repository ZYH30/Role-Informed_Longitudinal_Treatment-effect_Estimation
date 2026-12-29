"""Auxiliary-source outcome fitting for a frozen HN-TEG architecture.

Architecture selection remains outer-honest and target-only.  This module only
augments the outcome-model training folds with a source cohort after the frozen
source/role interface has declared borrowing admissible.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.estimation.v3_history_retentive_refit_inference import (
    PRIMARY_MODE as HISTORY,
    crossfit_history_retentive_contrast_with_auxiliary,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import ANCHOR
from src.estimation.v3_honest_refit_inference import (
    crossfit_factorized_contrast_with_auxiliary,
)


ARCHITECTURES = (ANCHOR, HISTORY)


def crossfit_selected_q_contrast_with_auxiliary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    selected_architecture: str,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit one independently selected Q architecture with optional source rows."""
    if selected_architecture == ANCHOR:
        values, diagnostics = crossfit_factorized_contrast_with_auxiliary(
            target,
            assignments,
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            True,
            int(seed),
        )
        diagnostics = diagnostics.copy()
        diagnostics["observed_history_retained"] = False
        diagnostics["oracle_u_used"] = False
    elif selected_architecture == HISTORY:
        values, diagnostics = crossfit_history_retentive_contrast_with_auxiliary(
            target,
            assignments,
            auxiliary_source,
            policy,
            deltas,
            factorized_config,
            int(seed),
            HISTORY,
        )
    else:
        raise ValueError(f"unsupported HN-TEG architecture: {selected_architecture}")
    diagnostics = diagnostics.copy()
    diagnostics["selected_architecture"] = selected_architecture
    diagnostics["architecture_fixed_from_independent_selection"] = True
    diagnostics["selection_rerun_on_estimation"] = False
    diagnostics["source_borrowing_used"] = auxiliary_source is not None
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("nonfinite auxiliary HN-TEG contrast")
    return values, diagnostics
