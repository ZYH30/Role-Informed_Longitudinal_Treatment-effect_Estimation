"""Frozen competitor selectors for the v2 Track-O role benchmark.

All functions operate only on an independent discovery sample.  The module
returns both derived C/S/E labels and the actual adjustment permission because
variable-selection competitors do not intrinsically estimate causal roles.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold

from src.roles.dynamic_role_learner import stage_candidates, treatment_history


@dataclass(frozen=True)
class SelectorConfig:
    lambda_fractions: tuple[float, ...]
    folds: int = 3
    unpenalized_factor: float = 0.0
    zero_tolerance: float = 1e-8
    adaptive_gamma: float = 2.5
    adaptive_beta_floor: float = 0.025
    adaptive_penalty_cap: float = 1e4
    probability_lower: float = 0.005
    probability_upper: float = 0.995


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    return (values - mean) / scale, mean, scale


def _lambda_max(
    x_scaled: np.ndarray,
    y: np.ndarray,
    penalty_factors: np.ndarray,
) -> float:
    residual = np.asarray(y, dtype=float) - float(np.mean(y))
    penalized = penalty_factors > 0.0
    if not penalized.any():
        return 1e-4
    score = np.abs(x_scaled[:, penalized].T @ residual) / len(y)
    adjusted = score / penalty_factors[penalized]
    maximum = float(np.max(adjusted)) if len(adjusted) else 1e-4
    return max(maximum, 1e-6)


def _soft_threshold(value: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    return np.sign(value) * np.maximum(np.abs(value) - threshold, 0.0)


def _penalized_path(
    x_scaled: np.ndarray,
    y: np.ndarray,
    penalty_factors: np.ndarray,
    fractions: tuple[float, ...],
    family: str,
    max_iter: int = 1500,
    tolerance: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a deterministic weighted-L1 path with exact zero-penalty controls."""
    if family not in {"logistic", "linear"}:
        raise ValueError("family must be logistic or linear")
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(y)), x_scaled])
    full_penalty = np.concatenate([[0.0], np.asarray(penalty_factors, dtype=float)])
    spectral = float(np.linalg.norm(design, ord=2))
    lipschitz = (0.25 if family == "logistic" else 1.0) * spectral**2 / len(y)
    step = 1.0 / max(lipschitz, 1e-8)
    maximum = _lambda_max(x_scaled, y, penalty_factors)
    lambdas = maximum * np.asarray(fractions, dtype=float)
    coefficients = np.zeros((len(fractions), design.shape[1]), dtype=float)
    converged = np.zeros(len(fractions), dtype=bool)
    iterations = np.zeros(len(fractions), dtype=int)
    current = np.zeros(design.shape[1], dtype=float)
    if family == "logistic":
        rate = np.clip(float(y.mean()), 1e-6, 1 - 1e-6)
        current[0] = np.log(rate / (1 - rate))
    else:
        current[0] = float(y.mean())

    for path_index, lam in enumerate(lambdas):
        extrapolated = current.copy()
        momentum = 1.0
        for iteration in range(1, max_iter + 1):
            linear = design @ extrapolated
            if family == "logistic":
                positive = linear >= 0
                probability = np.empty_like(linear)
                probability[positive] = 1.0 / (1.0 + np.exp(-linear[positive]))
                negative_exp = np.exp(linear[~positive])
                probability[~positive] = negative_exp / (1.0 + negative_exp)
                residual = probability - y
            else:
                residual = linear - y
            gradient = design.T @ residual / len(y)
            proposal = extrapolated - step * gradient
            updated = _soft_threshold(proposal, step * lam * full_penalty)
            difference = float(np.max(np.abs(updated - current)))
            scale = 1.0 + float(np.max(np.abs(current)))
            if difference <= tolerance * scale:
                current = updated
                converged[path_index] = True
                iterations[path_index] = iteration
                break
            next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2))
            extrapolated = updated + ((momentum - 1.0) / next_momentum) * (
                updated - current
            )
            current = updated
            momentum = next_momentum
        else:
            iterations[path_index] = max_iter
        coefficients[path_index] = current
    return coefficients, converged, lambdas, iterations


def _logistic_path_cv(
    values: np.ndarray,
    y: np.ndarray,
    penalty_factors: np.ndarray,
    config: SelectorConfig,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    x_scaled, _, _ = _standardize(values)
    y = np.asarray(y, dtype=int)
    splitter = StratifiedKFold(
        n_splits=config.folds, shuffle=True, random_state=seed
    )
    losses = np.zeros(len(config.lambda_fractions), dtype=float)
    convergence_failures = 0
    total_iterations = 0
    for fold, (train, valid) in enumerate(splitter.split(x_scaled, y)):
        coefficients, converged, _, iterations = _penalized_path(
            x_scaled[train], y[train], penalty_factors, config.lambda_fractions,
            family="logistic"
        )
        convergence_failures += int((~converged).sum())
        total_iterations += int(iterations.sum())
        design_valid = np.column_stack([np.ones(len(valid)), x_scaled[valid]])
        for index in range(len(config.lambda_fractions)):
            linear = design_valid @ coefficients[index]
            probability = 1.0 / (1.0 + np.exp(-np.clip(linear, -40, 40)))
            probability = np.clip(
                probability,
                config.probability_lower,
                config.probability_upper,
            )
            losses[index] += log_loss(y[valid], probability, labels=[0, 1])
    losses /= config.folds
    best_index = int(np.argmin(losses))
    best_fraction = float(config.lambda_fractions[best_index])
    coefficients, converged, lambdas, iterations = _penalized_path(
        x_scaled, y, penalty_factors, config.lambda_fractions, family="logistic"
    )
    convergence_failures += int((~converged).sum())
    total_iterations += int(iterations.sum())
    selected = np.abs(coefficients[best_index, 1:]) > config.zero_tolerance
    return selected, {
        "selected_fraction": best_fraction,
        "selected_lambda": float(lambdas[best_index]),
        "validation_loss": float(losses[best_index]),
        "convergence_failures": convergence_failures,
        "path_iterations": total_iterations,
        "empty_model": bool(not selected.any()),
    }


def _linear_path_cv(
    values: np.ndarray,
    y: np.ndarray,
    penalty_factors: np.ndarray,
    config: SelectorConfig,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    x_scaled, _, _ = _standardize(values)
    y = np.asarray(y, dtype=float)
    splitter = KFold(n_splits=config.folds, shuffle=True, random_state=seed)
    losses = np.zeros(len(config.lambda_fractions), dtype=float)
    convergence_failures = 0
    total_iterations = 0
    for train, valid in splitter.split(x_scaled):
        coefficients, converged, _, iterations = _penalized_path(
            x_scaled[train], y[train], penalty_factors, config.lambda_fractions,
            family="linear"
        )
        convergence_failures += int((~converged).sum())
        total_iterations += int(iterations.sum())
        design_valid = np.column_stack([np.ones(len(valid)), x_scaled[valid]])
        predictions = design_valid @ coefficients.T
        losses += np.mean(np.square(y[valid, None] - predictions), axis=0)
    losses /= config.folds
    best_index = int(np.argmin(losses))
    best_fraction = float(config.lambda_fractions[best_index])
    coefficients, converged, lambdas, iterations = _penalized_path(
        x_scaled, y, penalty_factors, config.lambda_fractions, family="linear"
    )
    convergence_failures += int((~converged).sum())
    total_iterations += int(iterations.sum())
    selected = np.abs(coefficients[best_index, 1:]) > config.zero_tolerance
    return selected, {
        "selected_fraction": best_fraction,
        "selected_lambda": float(lambdas[best_index]),
        "validation_loss": float(losses[best_index]),
        "convergence_failures": convergence_failures,
        "path_iterations": total_iterations,
        "empty_model": bool(not selected.any()),
    }


def treatment_lasso_selection(
    data: pd.DataFrame, config: SelectorConfig, seed: int
) -> tuple[dict[int, set[str]], list[dict[str, object]]]:
    selections: dict[int, set[str]] = {}
    diagnostics: list[dict[str, object]] = []
    for stage in range(3):
        candidates = stage_candidates()[stage]
        controls = treatment_history(stage)
        columns = candidates + controls
        factors = np.array(
            [1.0] * len(candidates)
            + [0.0] * len(controls),
            dtype=float,
        )
        selected, diagnostic = _logistic_path_cv(
            data[columns].to_numpy(),
            data[f"A{stage}"].to_numpy(),
            factors,
            config,
            seed + 10000 * stage,
        )
        selections[stage] = {
            name for name, keep in zip(candidates, selected[: len(candidates)]) if keep
        }
        diagnostics.append(
            {
                "channel": "treatment_lasso",
                "decision_time": stage,
                "selected_candidates": len(selections[stage]),
                **diagnostic,
            }
        )
    return selections, diagnostics


def outcome_lasso_selection(
    data: pd.DataFrame, config: SelectorConfig, seed: int
) -> tuple[dict[int, set[str]], list[dict[str, object]]]:
    selections: dict[int, set[str]] = {}
    diagnostics: list[dict[str, object]] = []
    for stage in range(3):
        candidates = stage_candidates()[stage]
        controls = [f"A{index}" for index in range(stage + 1)]
        columns = candidates + controls
        factors = np.array(
            [1.0] * len(candidates)
            + [0.0] * len(controls),
            dtype=float,
        )
        terminal, terminal_diagnostic = _logistic_path_cv(
            data[columns].to_numpy(),
            data["Y"].to_numpy(),
            factors,
            config,
            seed + 20000 * stage,
        )
        next_state, state_diagnostic = _linear_path_cv(
            data[columns].to_numpy(),
            data[f"L{stage + 1}"].to_numpy(),
            factors,
            config,
            seed + 20000 * stage + 1,
        )
        union = terminal[: len(candidates)] | next_state[: len(candidates)]
        selections[stage] = {
            name for name, keep in zip(candidates, union) if keep
        }
        diagnostics.extend(
            [
                {
                    "channel": "terminal_outcome_lasso",
                    "decision_time": stage,
                    "selected_candidates": int(terminal[: len(candidates)].sum()),
                    **terminal_diagnostic,
                },
                {
                    "channel": "next_state_lasso",
                    "decision_time": stage,
                    "selected_candidates": int(next_state[: len(candidates)].sum()),
                    **state_diagnostic,
                },
            ]
        )
    return selections, diagnostics


def _working_pilot(
    data: pd.DataFrame, stage: int
) -> tuple[dict[str, float], dict[str, float]]:
    candidates = stage_candidates()[stage]
    controls = [f"A{index}" for index in range(stage + 1)]
    columns = candidates + controls
    standardized, _, _ = _standardize(data[columns].to_numpy())
    design = np.column_stack([np.ones(len(data)), standardized])
    inverse = np.linalg.pinv(design.T @ design)

    channel_results: list[tuple[np.ndarray, np.ndarray]] = []
    for response in ("Y", f"L{stage + 1}"):
        y = data[response].to_numpy(dtype=float)
        coefficient = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficient
        degrees = max(len(y) - design.shape[1], 1)
        variance = float(residual @ residual / degrees)
        standard_error = np.sqrt(np.maximum(np.diag(variance * inverse), 1e-12))
        channel_results.append((coefficient[1:], standard_error[1:]))

    pilot: dict[str, float] = {}
    pilot_se: dict[str, float] = {}
    terminal, next_state = channel_results
    for index, candidate in enumerate(candidates):
        channel = 0 if abs(terminal[0][index]) >= abs(next_state[0][index]) else 1
        chosen = channel_results[channel]
        pilot[candidate] = float(abs(chosen[0][index]))
        pilot_se[candidate] = float(max(chosen[1][index], 1e-6))
    return pilot, pilot_se


def _refit_propensity(
    data: pd.DataFrame,
    stage: int,
    selected: set[str],
    config: SelectorConfig,
    seed: int,
) -> tuple[np.ndarray, bool]:
    columns = sorted(selected) + treatment_history(stage)
    y = data[f"A{stage}"].to_numpy(dtype=int)
    if not columns:
        probability = np.full(len(data), float(y.mean()))
        return np.clip(
            probability, config.probability_lower, config.probability_upper
        ), True
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-8,
        random_state=seed,
    )
    converged = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(data[columns], y)
        converged = not any(
            issubclass(item.category, ConvergenceWarning) for item in caught
        )
    probability = np.clip(
        model.predict_proba(data[columns])[:, 1],
        config.probability_lower,
        config.probability_upper,
    )
    return probability, converged


def loal_algorithmic_selection(
    data: pd.DataFrame, config: SelectorConfig, seed: int
) -> tuple[dict[int, set[str]], list[dict[str, object]]]:
    """Three-stage LOAL adaptation frozen in V2_LOAL_COMPATIBILITY_AUDIT.md."""
    pilots: dict[int, dict[str, float]] = {}
    pilot_ses: dict[int, dict[str, float]] = {}
    scaled_designs: dict[int, np.ndarray] = {}
    penalties: dict[int, np.ndarray] = {}
    responses: dict[int, np.ndarray] = {}
    for stage in range(3):
        pilot, pilot_se = _working_pilot(data, stage)
        pilots[stage] = pilot
        pilot_ses[stage] = pilot_se
        candidates = stage_candidates()[stage]
        controls = treatment_history(stage)
        values, _, _ = _standardize(data[candidates + controls].to_numpy())
        scaled_designs[stage] = values
        adaptive = [
            min(
                1.0 / max(pilot[name], config.adaptive_beta_floor)
                ** config.adaptive_gamma,
                config.adaptive_penalty_cap,
            )
            for name in candidates
        ]
        penalties[stage] = np.asarray(
            adaptive + [0.0] * len(controls), dtype=float
        )
        responses[stage] = data[f"A{stage}"].to_numpy(dtype=int)

    path_coefficients: dict[int, np.ndarray] = {}
    path_converged: dict[int, np.ndarray] = {}
    path_iterations: dict[int, np.ndarray] = {}
    for stage in range(3):
        coefficients, converged, _, iterations = _penalized_path(
            scaled_designs[stage],
            responses[stage],
            penalties[stage],
            config.lambda_fractions,
            family="logistic",
        )
        path_coefficients[stage] = coefficients
        path_converged[stage] = converged
        path_iterations[stage] = iterations

    candidate_rows: list[dict[str, object]] = []
    for fraction_index, fraction in enumerate(config.lambda_fractions):
        selected_by_stage: dict[int, set[str]] = {}
        path_convergence_failures = 0
        for stage in range(3):
            path_convergence_failures += int(
                not path_converged[stage][fraction_index]
            )
            candidates = stage_candidates()[stage]
            selected_by_stage[stage] = {
                name
                for name, coefficient in zip(
                    candidates,
                    path_coefficients[stage][fraction_index, 1 : len(candidates) + 1],
                )
                if abs(coefficient) > config.zero_tolerance
            }

        cumulative_probability = np.ones(len(data))
        balance = 0.0
        refit_failures = 0
        for stage in range(3):
            probability, converged = _refit_propensity(
                data,
                stage,
                selected_by_stage[stage],
                config,
                seed + 1000000 + 10000 * fraction_index + stage,
            )
            refit_failures += int(not converged)
            action = data[f"A{stage}"].to_numpy(dtype=int)
            observed_probability = np.where(action == 1, probability, 1 - probability)
            cumulative_probability *= observed_probability
            weight = 1.0 / np.clip(cumulative_probability, 1e-8, None)
            for candidate in stage_candidates()[stage]:
                values = data[candidate].to_numpy(dtype=float)
                treated = action == 1
                control = ~treated
                treated_mean = float(np.sum(weight[treated] * values[treated]) / np.sum(weight[treated]))
                control_mean = float(np.sum(weight[control] * values[control]) / np.sum(weight[control]))
                relevance = pilots[stage][candidate] / pilot_ses[stage][candidate]
                balance += relevance * abs(treated_mean - control_mean)
        candidate_rows.append(
            {
                "fraction": float(fraction),
                "balance_criterion": float(balance),
                "selected_total": int(sum(map(len, selected_by_stage.values()))),
                "path_convergence_failures": path_convergence_failures,
                "path_iterations": int(
                    sum(path_iterations[stage][fraction_index] for stage in range(3))
                ),
                "refit_convergence_failures": refit_failures,
                "selections": selected_by_stage,
            }
        )

    best = min(
        candidate_rows,
        key=lambda row: (
            float(row["balance_criterion"]),
            int(row["selected_total"]),
            -float(row["fraction"]),
        ),
    )
    diagnostics = [
        {
            "channel": "loal_balance_path",
            "decision_time": -1,
            "selected_fraction": best["fraction"],
            "selected_lambda": np.nan,
            "validation_loss": best["balance_criterion"],
            "selected_candidates": best["selected_total"],
            "convergence_failures": int(best["path_convergence_failures"])
            + int(best["refit_convergence_failures"]),
            "path_iterations": int(best["path_iterations"]),
            "empty_model": bool(int(best["selected_total"]) == 0),
        }
    ]
    return best["selections"], diagnostics  # type: ignore[return-value]


def derived_role_records(
    method: str,
    treatment_selected: dict[int, set[str]],
    outcome_selected: dict[int, set[str]],
    adjustment_selected: dict[int, set[str]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage in range(3):
        for variable in stage_candidates()[stage]:
            treatment = variable in treatment_selected[stage]
            outcome = variable in outcome_selected[stage]
            if method == "observed_full_history":
                role = "C"
            elif method == "treatment_lasso":
                role = "C" if treatment else "E"
            elif method == "outcome_lasso":
                role = "S" if outcome else "E"
            else:
                if treatment and outcome:
                    role = "C"
                elif outcome:
                    role = "S"
                else:
                    role = "E"
            rows.append(
                {
                    "method": method,
                    "decision_time": stage,
                    "variable": variable,
                    "role": role,
                    "adjustment_selected": variable in adjustment_selected[stage],
                    "abstain": False,
                    "role_is_derived_not_native": True,
                }
            )
    return pd.DataFrame(rows)


def role_and_safety_metrics(
    records: pd.DataFrame, truth: pd.DataFrame
) -> tuple[dict[str, float], pd.DataFrame]:
    truth_roles = truth.loc[truth["role"].isin({"C", "S", "E"})]
    merged = truth_roles.merge(
        records,
        on=["decision_time", "variable"],
        how="left",
        validate="one_to_one",
        suffixes=("_truth", "_predicted"),
    )
    if merged[["role_predicted", "adjustment_selected"]].isna().any().any():
        raise AssertionError("selector did not cover every history-valid truth candidate")
    class_rows: list[dict[str, object]] = []
    for role in ("C", "S", "E"):
        truth_positive = merged["role_truth"].eq(role)
        predicted_positive = merged["role_predicted"].eq(role)
        true_positive = int((truth_positive & predicted_positive).sum())
        precision = true_positive / int(predicted_positive.sum()) if predicted_positive.any() else 0.0
        recall = true_positive / int(truth_positive.sum()) if truth_positive.any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_rows.append(
            {
                "role": role,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(truth_positive.sum()),
                "predicted_n": int(predicted_positive.sum()),
            }
        )
    class_metrics = pd.DataFrame(class_rows)
    confounder = merged["role_truth"].eq("C")
    instrument = merged["variable"].str.startswith("Z")
    collider = merged["variable"].str.startswith("K")
    abstain = merged["role_predicted"].eq("abstain") | merged["abstain"].astype(bool)
    metrics = {
        "macro_f1": float(class_metrics["f1"].mean()),
        "accuracy": float(merged["role_truth"].eq(merged["role_predicted"]).mean()),
        "confounder_recall": float(merged.loc[confounder, "adjustment_selected"].mean()),
        "harmful_exclusion_rate": float((~merged.loc[confounder, "adjustment_selected"].astype(bool)).mean()),
        "instrument_inclusion_rate": float(merged.loc[instrument, "adjustment_selected"].mean()),
        "collider_inclusion_rate": float(merged.loc[collider, "adjustment_selected"].mean()),
        "abstention_rate": float(abstain.mean()),
        "abstain_true_confounder_fraction": float(
            merged.loc[abstain, "role_truth"].eq("C").mean() if abstain.any() else 0.0
        ),
        "mean_adjustment_size": float(merged["adjustment_selected"].sum() / 3.0),
        "history_only_violations": 0.0,
    }
    return metrics, class_metrics
