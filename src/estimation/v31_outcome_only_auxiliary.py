"""Target-transition, outcome-only auxiliary fitting for V3.1.

The target population alone determines transition nuisance models and nonlinear
outcome bases.  A source cohort that has already passed the frozen qualification
and role-safety interface may contribute only to the supervised terminal-outcome
coefficient fit.  This separation is exposed in runtime provenance diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.estimation.v3_factorized_gformula import (
    ACTION_FEATURES,
    FactorizedGFormulaModel,
    OUTCOME_FEATURES,
    SHARED_OUTCOME_FEATURES,
    _transition_frame as factorized_transition_frame,
)
from src.estimation.v3_history_retentive_gformula import (
    HistoryRetentiveGFormulaModel,
    _outcome_spec as history_outcome_spec,
    history_retentive_policy_contrast,
)
from src.estimation.v3_history_retentive_refit_inference import (
    PRIMARY_MODE as HISTORY,
)
from src.estimation.v3_history_safe_orthogonal_q_aggregation import ANCHOR
from src.estimation.v3_honest_refit_inference import factorized_policy_contrast
from src.estimation.v3_targeted_nuisance import fit_nonlinear_basis


ARCHITECTURES = (ANCHOR, HISTORY)
REQUIRED = {"C", "S", "L0", "A0", "L1", "A1", "L2", "A2", "Y"}


def _validate_frames(
    target: pd.DataFrame,
    auxiliary_source: pd.DataFrame | None,
    source_outcome_weight: float,
) -> float:
    if missing := REQUIRED.difference(target.columns):
        raise ValueError(f"target missing outcome-only auxiliary columns: {sorted(missing)}")
    weight = float(source_outcome_weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("source outcome weight must be finite and in [0, 1]")
    if auxiliary_source is not None:
        if missing := REQUIRED.difference(auxiliary_source.columns):
            raise ValueError(
                f"source missing outcome-only auxiliary columns: {sorted(missing)}"
            )
        if len(auxiliary_source) == 0:
            raise ValueError("auxiliary source must be nonempty when supplied")
    return weight


def _fit_target_transition(
    target: pd.DataFrame,
) -> tuple[LinearRegression, float, np.ndarray, np.ndarray]:
    transition_x = np.vstack(
        [factorized_transition_frame(target, stage) for stage in (0, 1)]
    )
    transition_y = np.concatenate(
        [target["L1"].to_numpy(dtype=float), target["L2"].to_numpy(dtype=float)]
    )
    transition = LinearRegression()
    transition.fit(transition_x, transition_y)
    residual = transition_y - transition.predict(transition_x)
    transition_sd = float(np.sqrt(np.mean(np.square(residual))))
    if not np.isfinite(transition_sd) or transition_sd <= 0.0:
        raise FloatingPointError("invalid target-only transition residual scale")
    return transition, transition_sd, transition_x, residual


def _factorized_outcome_spec(
    data: pd.DataFrame, shared_action_effect: bool
) -> tuple[np.ndarray, list[str], set[str]]:
    if shared_action_effect:
        names = list(SHARED_OUTCOME_FEATURES)
        raw = np.column_stack(
            [
                data["C"].to_numpy(dtype=float),
                data["S"].to_numpy(dtype=float),
                data["L2"].to_numpy(dtype=float),
                data[["A0", "A1", "A2"]].sum(axis=1).to_numpy(dtype=float),
            ]
        )
        return raw, names, {"A_cumulative"}
    names = list(OUTCOME_FEATURES)
    return data[names].to_numpy(dtype=float), names, set(ACTION_FEATURES)


def _fit_outcome_coefficients(
    target_raw: np.ndarray,
    source_raw: np.ndarray | None,
    target_y: np.ndarray,
    source_y: np.ndarray | None,
    names: list[str],
    passthrough: set[str],
    source_outcome_weight: float,
    config: dict[str, Any],
    seed: int,
) -> tuple[Any, LogisticRegression, dict[str, Any]]:
    # The basis is target-only by design.  Source case mix can affect supervised
    # outcome coefficients, but cannot change feature centering/scaling/knots.
    basis = fit_nonlinear_basis(target_raw, names, passthrough=passthrough)
    target_design = basis.transform(target_raw)
    use_source = source_raw is not None and source_outcome_weight > 0.0
    if use_source:
        assert source_y is not None
        source_design = basis.transform(source_raw)
        design = np.vstack([target_design, source_design])
        response = np.concatenate([target_y, source_y])
        sample_weight = np.concatenate(
            [
                np.ones(len(target_y), dtype=float),
                np.full(len(source_y), source_outcome_weight, dtype=float),
            ]
        )
    else:
        design = target_design
        response = target_y
        sample_weight = np.ones(len(target_y), dtype=float)

    outcome = LogisticRegression(
        penalty="l2",
        C=float(config["outcome_logistic_c"]),
        solver="lbfgs",
        max_iter=int(config["outcome_max_iter"]),
        tol=float(config["outcome_tolerance"]),
        random_state=int(seed) % (2**32),
    )
    outcome.fit(design, response, sample_weight=sample_weight)
    target_probability = outcome.predict_proba(target_design)[:, 1]
    diagnostic = {
        "outcome_feature_count": int(target_design.shape[1]),
        "outcome_brier": float(
            brier_score_loss(target_y, target_probability)
        ),
        "outcome_log_loss": float(
            log_loss(
                target_y,
                np.clip(target_probability, 1e-12, 1.0 - 1e-12),
                labels=[0, 1],
            )
        ),
        "outcome_converged": bool(outcome.n_iter_[0] < outcome.max_iter),
        "outcome_target_rows": int(len(target_y)),
        "outcome_source_rows": int(0 if not use_source else len(source_y)),
        "outcome_effective_source_rows": float(
            0.0 if not use_source else source_outcome_weight * len(source_y)
        ),
        "source_outcome_weight": float(
            source_outcome_weight if use_source else 0.0
        ),
        "outcome_basis_target_rows": int(len(target_y)),
        "source_basis_rows": 0,
    }
    return basis, outcome, diagnostic


def fit_factorized_outcome_only_auxiliary(
    target: pd.DataFrame,
    auxiliary_source: pd.DataFrame | None,
    source_outcome_weight: float,
    config: dict[str, Any],
    seed: int,
) -> tuple[FactorizedGFormulaModel, dict[str, Any]]:
    """Fit target-only transitions and a source-augmented terminal outcome."""
    weight = _validate_frames(target, auxiliary_source, source_outcome_weight)
    transition, transition_sd, transition_x, residual = _fit_target_transition(target)
    shared = bool(config.get("shared_action_effect", False))
    target_raw, names, passthrough = _factorized_outcome_spec(target, shared)
    source_raw = (
        None
        if auxiliary_source is None
        else _factorized_outcome_spec(auxiliary_source, shared)[0]
    )
    basis, outcome, outcome_diagnostic = _fit_outcome_coefficients(
        target_raw,
        source_raw,
        target["Y"].to_numpy(dtype=int),
        None if auxiliary_source is None else auxiliary_source["Y"].to_numpy(dtype=int),
        names,
        passthrough,
        weight,
        config,
        seed,
    )
    diagnostic = {
        "shared_action_effect": shared,
        "transition_rows": int(len(residual)),
        "transition_target_rows": int(len(residual)),
        "source_transition_rows": 0,
        "transition_feature_count": int(transition_x.shape[1]),
        "transition_residual_mean": float(np.mean(residual)),
        "transition_residual_sd": transition_sd,
        "transition_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        **outcome_diagnostic,
        "outcome_only_auxiliary_semantics": True,
    }
    return (
        FactorizedGFormulaModel(
            transition=transition,
            transition_sd=transition_sd,
            outcome_basis=basis,
            outcome=outcome,
            shared_action_effect=shared,
        ),
        diagnostic,
    )


def fit_history_outcome_only_auxiliary(
    target: pd.DataFrame,
    auxiliary_source: pd.DataFrame | None,
    source_outcome_weight: float,
    config: dict[str, Any],
    seed: int,
    mode: str = HISTORY,
) -> tuple[HistoryRetentiveGFormulaModel, dict[str, Any]]:
    """History-retentive analogue with the same provenance separation."""
    if mode != HISTORY:
        raise ValueError("V3.1 outcome-only auxiliary supports the deployable history mode")
    weight = _validate_frames(target, auxiliary_source, source_outcome_weight)
    transition, transition_sd, transition_x, residual = _fit_target_transition(target)
    target_raw, names, passthrough = history_outcome_spec(target, mode)
    source_raw = (
        None
        if auxiliary_source is None
        else history_outcome_spec(auxiliary_source, mode)[0]
    )
    basis, outcome, outcome_diagnostic = _fit_outcome_coefficients(
        target_raw,
        source_raw,
        target["Y"].to_numpy(dtype=int),
        None if auxiliary_source is None else auxiliary_source["Y"].to_numpy(dtype=int),
        names,
        passthrough,
        weight,
        config,
        seed,
    )
    diagnostic = {
        "mode": mode,
        "diagnostic_only": False,
        "observed_history_retained": True,
        "oracle_u_used": False,
        "transition_rows": int(len(residual)),
        "transition_target_rows": int(len(residual)),
        "source_transition_rows": 0,
        "transition_feature_count": int(transition_x.shape[1]),
        "transition_residual_mean": float(np.mean(residual)),
        "transition_residual_sd": transition_sd,
        "transition_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        **outcome_diagnostic,
        "outcome_only_auxiliary_semantics": True,
    }
    return (
        HistoryRetentiveGFormulaModel(
            transition=transition,
            transition_sd=transition_sd,
            outcome_basis=basis,
            outcome=outcome,
            mode=mode,
        ),
        diagnostic,
    )


def crossfit_selected_q_contrast_outcome_only_auxiliary(
    target: pd.DataFrame,
    assignments: np.ndarray,
    auxiliary_source: pd.DataFrame | None,
    source_outcome_weight: float,
    selected_architecture: str,
    policy: dict[str, float],
    deltas: list[float] | tuple[float, ...],
    factorized_config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cross-fit a selected architecture with explicit nuisance provenance."""
    assignments = np.asarray(assignments, dtype=int)
    if len(assignments) != len(target) or np.any(assignments < 0):
        raise ValueError("invalid V3.1 target cross-fit assignments")
    if len(np.unique(assignments)) < 2:
        raise ValueError("V3.1 requires at least two target folds")
    if selected_architecture not in ARCHITECTURES:
        raise ValueError(f"unsupported V3.1 architecture: {selected_architecture}")
    weight = _validate_frames(target, auxiliary_source, source_outcome_weight)

    output = np.full(len(target), np.nan)
    rows: list[dict[str, Any]] = []
    for fold_value in sorted(np.unique(assignments)):
        fold = int(fold_value)
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        config = dict(factorized_config)
        if selected_architecture == ANCHOR:
            config["shared_action_effect"] = True
            model, diagnostic = fit_factorized_outcome_only_auxiliary(
                target.iloc[train], auxiliary_source, weight, config, int(seed) + 1000 * fold
            )
            output[valid] = factorized_policy_contrast(
                model,
                target.iloc[valid][["C", "S", "L0"]],
                policy,
                deltas,
                int(config["quadrature_order"]),
                int(config["batch_size"]),
            )
            observed_history_retained = False
        else:
            model, diagnostic = fit_history_outcome_only_auxiliary(
                target.iloc[train], auxiliary_source, weight, config, int(seed) + 1000 * fold
            )
            output[valid] = history_retentive_policy_contrast(
                model,
                target.iloc[valid][["C", "S", "L0"]],
                policy,
                deltas,
                int(config["quadrature_order"]),
                int(config["batch_size"]),
            )
            observed_history_retained = True
        rows.append(
            {
                "fold": fold,
                "target_training_rows": int(len(train)),
                "source_training_rows": int(
                    0
                    if auxiliary_source is None or weight == 0.0
                    else len(auxiliary_source)
                ),
                "target_validation_rows": int(len(valid)),
                "evaluation_outcome_columns_read": 0,
                "effect_evaluation_source_rows": 0,
                "observed_history_retained": observed_history_retained,
                "oracle_u_used": False,
                "selected_architecture": selected_architecture,
                "architecture_fixed_from_independent_selection": True,
                "selection_rerun_on_estimation": False,
                "source_borrowing_used": bool(
                    auxiliary_source is not None and weight > 0.0
                ),
                **diagnostic,
            }
        )
    if np.any(~np.isfinite(output)):
        raise FloatingPointError("nonfinite V3.1 outcome-only auxiliary contrast")
    diagnostics = pd.DataFrame(rows)
    if not diagnostics["source_transition_rows"].eq(0).all():
        raise AssertionError("V3.1 source rows entered transition training")
    if not diagnostics["source_basis_rows"].eq(0).all():
        raise AssertionError("V3.1 source rows entered outcome basis fitting")
    return output, diagnostics
