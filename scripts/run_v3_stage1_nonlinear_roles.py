#!/usr/bin/env python3
"""Run the prespecified V3 Stage-1 nonlinear dynamic-role benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roles.dynamic_role_learner import (  # noqa: E402
    RoleThresholds,
    learn_dynamic_roles,
    stage_candidates,
)
from src.roles.v2_competitor_selectors import (  # noqa: E402
    SelectorConfig,
    derived_role_records,
    loal_algorithmic_selection,
    outcome_lasso_selection,
    role_and_safety_metrics,
    treatment_lasso_selection,
)
from src.roles.v3_nonlinear_role_learner import (  # noqa: E402
    NonlinearEvidenceConfig,
    build_v3_role_records,
    nonlinear_role_evidence,
)
from src.simulation.v3_nonlinear_role_dgp import (  # noqa: E402
    simulate_v3_nonlinear_role_dgp,
)


METRIC_COLUMNS = [
    "macro_f1",
    "accuracy",
    "confounder_recall",
    "harmful_exclusion_rate",
    "instrument_inclusion_rate",
    "collider_inclusion_rate",
    "abstention_rate",
    "abstain_true_confounder_fraction",
    "mean_adjustment_size",
    "history_only_violations",
]


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selector_config(config: dict[str, Any]) -> SelectorConfig:
    specification = config["lambda_fractions"]
    fractions = tuple(
        np.geomspace(
            float(specification["maximum"]),
            float(specification["minimum"]),
            int(specification["count"]),
        ).tolist()
    )
    bounds = config["probability_bounds"]
    return SelectorConfig(
        lambda_fractions=fractions,
        folds=int(config["selection_folds"]),
        unpenalized_factor=float(config["numerical_unpenalized_factor"]),
        zero_tolerance=float(config["coefficient_zero_tolerance"]),
        adaptive_gamma=float(config["adaptive_gamma"]),
        adaptive_beta_floor=float(config["adaptive_beta_floor"]),
        adaptive_penalty_cap=float(config["adaptive_penalty_cap"]),
        probability_lower=float(bounds[0]),
        probability_upper=float(bounds[1]),
    )


def _evidence_config(config: dict[str, Any]) -> NonlinearEvidenceConfig:
    bounds = config["binary_prediction_bounds"]
    return NonlinearEvidenceConfig(
        folds=int(config["evidence_folds"]),
        ridge_alpha=float(config["ridge_alpha"]),
        binary_lower=float(bounds[0]),
        binary_upper=float(bounds[1]),
        present_margin=float(config["present_minimum_risk_increment"]),
        present_z=float(config["present_minimum_z"]),
        equivalence_z=float(config["equivalence_upper_z"]),
        equivalence_margin=float(config["equivalence_risk_margin"]),
        residual_correlation_margin=float(
            config["deletion_residual_correlation_margin"]
        ),
        residual_maximum_z=float(config["deletion_residual_maximum_z"]),
    )


def _full_selection() -> dict[int, set[str]]:
    return {stage: set(stage_candidates()[stage]) for stage in range(3)}


def _empty_selection() -> dict[int, set[str]]:
    return {stage: set() for stage in range(3)}


def _v2_safe_records(roles: pd.DataFrame) -> pd.DataFrame:
    candidates = roles.loc[roles["role"].ne("treatment_history")].copy()
    adjustment = candidates["role"].isin({"C", "abstain"})
    return pd.DataFrame(
        {
            "method": "v2_dynamic_role_safe_abstain",
            "decision_time": candidates["decision_time"].astype(int),
            "variable": candidates["variable"],
            "role": candidates["role"],
            "adjustment_selected": adjustment.astype(bool),
            "abstain": candidates["role"].eq("abstain"),
            "role_is_derived_not_native": False,
            "source": candidates["source"],
            "treatment_signal": candidates["treatment_signal"],
            "future_signal": candidates["outcome_signal"],
            "descendant_signal": candidates["descendant_signal"],
            "deletion_risk_status": "not_applicable_v2",
            "evidence": candidates["evidence"],
        }
    )


def _replication_seed(base_seed: int, cell_index: int, replication: int) -> int:
    return base_seed + 1_000_000 * cell_index + 1000 * replication


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication(payload)


def _run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        base_dgp,
        role_config,
        truth_records,
        cell,
        cell_index,
        replication,
    ) = payload
    seed = _replication_seed(int(config["random_seed"]), cell_index, replication)
    data = simulate_v3_nonlinear_role_dgp(
        n=int(cell["n"]),
        seed=seed,
        base_config=base_dgp,
        confounding_strength=float(cell["confounding_strength"]),
        nonlinearity=str(cell["nonlinearity"]),
        positivity_strength=float(cell["positivity_strength"]),
    )
    truth = pd.DataFrame(truth_records)
    selection_config = _selector_config(config)

    treatment, treatment_diagnostics = treatment_lasso_selection(
        data, selection_config, seed + 101
    )
    outcome, outcome_diagnostics = outcome_lasso_selection(
        data, selection_config, seed + 211
    )
    loal, loal_diagnostics = loal_algorithmic_selection(
        data, selection_config, seed + 307
    )
    full = _full_selection()
    empty = _empty_selection()
    records_by_method: dict[str, pd.DataFrame] = {
        "observed_full_history": derived_role_records(
            "observed_full_history", full, full, full
        ),
        "treatment_lasso": derived_role_records(
            "treatment_lasso", treatment, empty, treatment
        ),
        "outcome_lasso": derived_role_records(
            "outcome_lasso", empty, outcome, outcome
        ),
        "longitudinal_double_selection": derived_role_records(
            "longitudinal_double_selection",
            treatment,
            outcome,
            {stage: treatment[stage] | outcome[stage] for stage in range(3)},
        ),
        "loal_algorithmic_adaptation": derived_role_records(
            "loal_algorithmic_adaptation", loal, outcome, loal
        ),
    }

    thresholds = RoleThresholds(
        t_statistic=float(role_config["role_t_statistic"]),
        present_probability=float(role_config["role_present_probability"]),
        absent_probability=float(role_config["role_absent_probability"]),
        forced_probability=float(role_config["role_forced_probability"]),
    )
    v2_roles = learn_dynamic_roles(
        data,
        bootstraps=int(config["v2_role_bootstraps"]),
        seed=seed + 401,
        forced=False,
        thresholds=thresholds,
    )
    records_by_method["v2_dynamic_role_safe_abstain"] = _v2_safe_records(v2_roles)

    evidence, nonlinear_diagnostics, evidence_integrity = nonlinear_role_evidence(
        data,
        _evidence_config(config),
        seed=seed + 503,
    )
    for method in config["candidate_methods"]:
        records_by_method[method] = build_v3_role_records(
            evidence, v2_roles, method
        )

    expected_methods = list(config["external_methods"]) + list(config["role_methods"])
    if list(records_by_method) != expected_methods:
        raise AssertionError("frozen Stage-1 method order differs from implementation")

    common = {
        "cell_id": cell["cell_id"],
        "family": cell["family"],
        "primary_d1": bool(cell["primary_d1"]),
        "identification_track": config["identification_track"],
        "n": int(cell["n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": cell["nonlinearity"],
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": replication,
        "seed": seed,
    }
    metric_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    for method, records in records_by_method.items():
        metrics, classes = role_and_safety_metrics(records, truth)
        metric_rows.append(
            {
                **common,
                "method": method,
                **metrics,
                "evidence_integrity_pass": bool(
                    evidence_integrity["integrity_pass"]
                ),
            }
        )
        class_rows.extend(
            {**common, "method": method, **row}
            for row in classes.to_dict("records")
        )
        assignment_rows.extend(
            {**common, **row} for row in records.to_dict("records")
        )

    selector_rows: list[dict[str, Any]] = []
    for method, rows in (
        ("treatment_lasso", treatment_diagnostics),
        ("outcome_lasso", outcome_diagnostics),
        ("loal_algorithmic_adaptation", loal_diagnostics),
    ):
        selector_rows.extend({**common, "method": method, **row} for row in rows)
    nonlinear_rows = [
        {**common, **row} for row in nonlinear_diagnostics.to_dict("records")
    ]
    evidence_rows = [{**common, **row} for row in evidence.to_dict("records")]
    integrity_rows = [{**common, **evidence_integrity}]
    return {
        "metrics": metric_rows,
        "classes": class_rows,
        "assignments": assignment_rows,
        "selector_diagnostics": selector_rows,
        "nonlinear_diagnostics": nonlinear_rows,
        "evidence": evidence_rows,
        "integrity": integrity_rows,
    }


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    grouping = [
        "cell_id",
        "family",
        "primary_d1",
        "identification_track",
        "n",
        "confounding_strength",
        "nonlinearity",
        "positivity_strength",
        "method",
    ]
    output = metrics.groupby(grouping, as_index=False)[METRIC_COLUMNS].agg(
        ["mean", "min", "max"]
    )
    output.columns = [
        "_".join(str(part) for part in column if str(part)).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in output.columns
    ]
    return output.reset_index()


def _percentile_interval(
    values: np.ndarray, rng: np.random.Generator, draws: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    bootstrap = values[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return float(lower), float(upper)


def metric_uncertainty(
    metrics: pd.DataFrame, draws: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    names = [
        "macro_f1",
        "confounder_recall",
        "harmful_exclusion_rate",
        "instrument_inclusion_rate",
        "collider_inclusion_rate",
        "abstention_rate",
    ]
    for (cell_id, method), group in metrics.groupby(["cell_id", "method"]):
        for name in names:
            values = group[name].to_numpy(dtype=float)
            lower, upper = _percentile_interval(values, rng, draws)
            rows.append(
                {
                    "cell_id": cell_id,
                    "method": method,
                    "metric": name,
                    "mean": float(values.mean()),
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "replications": len(values),
                }
            )
    return pd.DataFrame(rows)


def _strongest_external_by_cell(
    metrics: pd.DataFrame, external_methods: list[str]
) -> pd.DataFrame:
    aggregate = metrics.groupby(["cell_id", "method"], as_index=False).agg(
        macro_f1=("macro_f1", "mean")
    )
    return (
        aggregate.loc[aggregate["method"].isin(external_methods)]
        .sort_values(
            ["cell_id", "macro_f1", "method"],
            ascending=[True, False, True],
        )
        .drop_duplicates("cell_id")
        .rename(
            columns={
                "method": "strongest_external",
                "macro_f1": "strongest_external_macro_f1",
            }
        )
    )


def d2_comparisons(
    metrics: pd.DataFrame,
    candidates: list[str],
    external_methods: list[str],
    draws: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    strongest = _strongest_external_by_cell(metrics, external_methods)
    rows: list[dict[str, object]] = []
    overall: dict[str, dict[str, float]] = {}
    for method_index, method in enumerate(candidates):
        candidate = metrics.loc[metrics["method"].eq(method)].merge(
            strongest[["cell_id", "strongest_external"]],
            on="cell_id",
            how="left",
            validate="many_to_one",
        )
        baseline = metrics.merge(
            strongest[["cell_id", "strongest_external"]],
            on="cell_id",
            how="left",
            validate="many_to_one",
        )
        baseline = baseline.loc[baseline["method"].eq(baseline["strongest_external"])]
        paired = candidate.merge(
            baseline[
                [
                    "cell_id",
                    "replication",
                    "macro_f1",
                    "confounder_recall",
                    "harmful_exclusion_rate",
                ]
            ],
            on=["cell_id", "replication"],
            validate="one_to_one",
            suffixes=("_candidate", "_external"),
        )
        paired["macro_f1_gain"] = (
            paired["macro_f1_candidate"] - paired["macro_f1_external"]
        )
        paired["confounder_recall_gain"] = (
            paired["confounder_recall_candidate"]
            - paired["confounder_recall_external"]
        )
        paired["her_reduction"] = (
            paired["harmful_exclusion_rate_external"]
            - paired["harmful_exclusion_rate_candidate"]
        )
        rng = np.random.default_rng(seed + 1000 * method_index)
        bootstraps: list[np.ndarray] = []
        cell_means: list[float] = []
        for cell_id, group in paired.groupby("cell_id", sort=True):
            values = group["macro_f1_gain"].to_numpy(dtype=float)
            indices = rng.integers(0, len(values), size=(draws, len(values)))
            bootstrap = values[indices].mean(axis=1)
            bootstraps.append(bootstrap)
            cell_means.append(float(values.mean()))
            external = str(group["strongest_external"].iloc[0])
            rows.append(
                {
                    "candidate": method,
                    "cell_id": cell_id,
                    "strongest_external": external,
                    "mean_macro_f1_gain": float(values.mean()),
                    "bootstrap_ci_lower": float(np.quantile(bootstrap, 0.025)),
                    "bootstrap_ci_upper": float(np.quantile(bootstrap, 0.975)),
                    "mean_confounder_recall_gain": float(
                        group["confounder_recall_gain"].mean()
                    ),
                    "mean_her_reduction": float(group["her_reduction"].mean()),
                    "replications": len(group),
                }
            )
        overall_bootstrap = np.column_stack(bootstraps).mean(axis=1)
        overall[method] = {
            "mean_macro_f1_gain": float(np.mean(cell_means)),
            "bootstrap_ci_lower": float(np.quantile(overall_bootstrap, 0.025)),
            "bootstrap_ci_upper": float(np.quantile(overall_bootstrap, 0.975)),
        }
    return pd.DataFrame(rows), overall


def guardrail_comparisons(
    metrics: pd.DataFrame,
    candidates: list[str],
    draws: int,
    seed: int,
) -> pd.DataFrame:
    baseline_name = "v2_dynamic_role_safe_abstain"
    rows: list[dict[str, object]] = []
    baseline = metrics.loc[metrics["method"].eq(baseline_name)]
    for method_index, method in enumerate(candidates):
        candidate = metrics.loc[metrics["method"].eq(method)]
        paired = candidate.merge(
            baseline[
                [
                    "cell_id",
                    "replication",
                    "instrument_inclusion_rate",
                    "collider_inclusion_rate",
                ]
            ],
            on=["cell_id", "replication"],
            validate="one_to_one",
            suffixes=("_candidate", "_v2"),
        )
        rng = np.random.default_rng(seed + 10000 + method_index * 1000)
        for cell_id, group in paired.groupby("cell_id", sort=True):
            for metric in ("instrument_inclusion_rate", "collider_inclusion_rate"):
                difference = (
                    group[f"{metric}_candidate"] - group[f"{metric}_v2"]
                ).to_numpy(dtype=float)
                lower, upper = _percentile_interval(difference, rng, draws)
                rows.append(
                    {
                        "candidate": method,
                        "cell_id": cell_id,
                        "metric": metric,
                        "mean_difference_vs_v2": float(difference.mean()),
                        "bootstrap_ci_lower": lower,
                        "bootstrap_ci_upper": upper,
                        "replications": len(difference),
                    }
                )
        difference = (
            paired["collider_inclusion_rate_candidate"]
            - paired["collider_inclusion_rate_v2"]
        ).to_numpy(dtype=float)
        lower, upper = _percentile_interval(difference, rng, draws)
        rows.append(
            {
                "candidate": method,
                "cell_id": "ALL_CELLS",
                "metric": "collider_inclusion_rate",
                "mean_difference_vs_v2": float(difference.mean()),
                "bootstrap_ci_lower": lower,
                "bootstrap_ci_upper": upper,
                "replications": len(difference),
            }
        )
    return pd.DataFrame(rows)


def build_gate(
    metrics: pd.DataFrame,
    integrity: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
) -> tuple[
    dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    candidates = list(config["candidate_methods"])
    external = list(config["external_methods"])
    thresholds = config["gates"]
    draws = int(config["bootstrap_draws"])
    seed = int(config["bootstrap_seed"])
    uncertainty = metric_uncertainty(metrics, draws, seed)
    d2, d2_overall = d2_comparisons(
        metrics, candidates, external, draws, seed + 1
    )
    guardrails = guardrail_comparisons(
        metrics, candidates, draws, seed + 2
    )
    means = metrics.groupby(["cell_id", "primary_d1", "method"], as_index=False).agg(
        macro_f1=("macro_f1", "mean"),
        confounder_recall=("confounder_recall", "mean"),
        harmful_exclusion_rate=("harmful_exclusion_rate", "mean"),
        instrument_inclusion_rate=("instrument_inclusion_rate", "mean"),
        collider_inclusion_rate=("collider_inclusion_rate", "mean"),
        abstention_rate=("abstention_rate", "mean"),
        history_only_violations=("history_only_violations", "max"),
    )

    evaluation_rows: list[dict[str, object]] = []
    for method in candidates:
        candidate_means = means.loc[means["method"].eq(method)]
        primary = candidate_means.loc[candidate_means["primary_d1"]]
        minimum_recall = float(primary["confounder_recall"].min())
        maximum_her = float(primary["harmful_exclusion_rate"].max())
        d1_pass = bool(
            minimum_recall
            >= float(thresholds["minimum_confounder_recall_each_primary_cell"])
            and maximum_her
            <= float(thresholds["maximum_harmful_exclusion_each_primary_cell"])
        )
        method_guardrails = guardrails.loc[guardrails["candidate"].eq(method)]
        per_cell = method_guardrails.loc[
            method_guardrails["cell_id"].ne("ALL_CELLS")
        ]
        maximum_instrument_difference = float(
            per_cell.loc[
                per_cell["metric"].eq("instrument_inclusion_rate"),
                "mean_difference_vs_v2",
            ].max()
        )
        maximum_collider_difference = float(
            per_cell.loc[
                per_cell["metric"].eq("collider_inclusion_rate"),
                "mean_difference_vs_v2",
            ].max()
        )
        mean_collider_difference = float(
            method_guardrails.loc[
                method_guardrails["cell_id"].eq("ALL_CELLS"),
                "mean_difference_vs_v2",
            ].iloc[0]
        )
        guardrail_pass = bool(
            maximum_instrument_difference
            <= float(
                thresholds["maximum_instrument_inclusion_increase_vs_v2_each_cell"]
            )
            and maximum_collider_difference
            <= float(
                thresholds["maximum_collider_inclusion_increase_vs_v2_each_cell"]
            )
            and mean_collider_difference
            <= float(thresholds["maximum_mean_collider_inclusion_increase_vs_v2"])
        )
        d2_values = d2_overall[method]
        d2_pass = bool(
            d2_values["mean_macro_f1_gain"]
            >= float(thresholds["minimum_macro_f1_gain_vs_strongest_external"])
            and d2_values["bootstrap_ci_lower"]
            > float(thresholds["minimum_macro_f1_gain_ci_lower"])
        )
        history_max = float(candidate_means["history_only_violations"].max())
        integrity_pass = bool(
            history_max <= float(thresholds["maximum_history_only_violations"])
            and integrity["integrity_pass"].astype(bool).all()
        )
        reasons: list[str] = []
        if not integrity_pass:
            reasons.append("integrity_or_history")
        if not d1_pass:
            reasons.append("D1")
        if not guardrail_pass:
            reasons.append("harmful_variable_guardrail")
        if not d2_pass:
            reasons.append("D2")
        evaluation_rows.append(
            {
                "candidate": method,
                "integrity_pass": integrity_pass,
                "minimum_primary_confounder_recall": minimum_recall,
                "maximum_primary_harmful_exclusion_rate": maximum_her,
                "d1_pass": d1_pass,
                "maximum_cell_instrument_difference_vs_v2": maximum_instrument_difference,
                "maximum_cell_collider_difference_vs_v2": maximum_collider_difference,
                "mean_collider_difference_vs_v2": mean_collider_difference,
                "harmful_variable_guardrail_pass": guardrail_pass,
                "d2_mean_macro_f1_gain": d2_values["mean_macro_f1_gain"],
                "d2_bootstrap_ci_lower": d2_values["bootstrap_ci_lower"],
                "d2_bootstrap_ci_upper": d2_values["bootstrap_ci_upper"],
                "d2_pass": d2_pass,
                "primary_mean_macro_f1": float(primary["macro_f1"].mean()),
                "mean_abstention_rate": float(candidate_means["abstention_rate"].mean()),
                "mean_collider_inclusion_rate": float(
                    candidate_means["collider_inclusion_rate"].mean()
                ),
                "eligible": bool(integrity_pass and d1_pass and guardrail_pass and d2_pass),
                "failure_reasons": ";".join(reasons),
            }
        )
    evaluation = pd.DataFrame(evaluation_rows)
    eligible = evaluation.loc[evaluation["eligible"]].copy()
    provisional: str | None = None
    if not eligible.empty:
        best_macro = float(eligible["primary_mean_macro_f1"].max())
        near_best = eligible.loc[
            best_macro - eligible["primary_mean_macro_f1"] < 1e-6
        ]
        provisional = str(
            near_best.sort_values(
                [
                    "mean_abstention_rate",
                    "mean_collider_inclusion_rate",
                    "candidate",
                ],
                ascending=[True, True, True],
            )["candidate"].iloc[0]
        )
    formal = mode == "development"
    selected = provisional if formal else None
    selected_row = (
        evaluation.loc[evaluation["candidate"].eq(provisional)].iloc[0]
        if provisional is not None
        else None
    )
    gate = {
        "stage": "V3_Stage_1_nonlinear_role_safety",
        "mode": mode,
        "development_only": True,
        "formal_development_complete": formal,
        "candidate_selection_rule_applied": True,
        "provisional_candidate": provisional,
        "selected_candidate": selected,
        "stage1_pass": bool(formal and selected is not None),
        "d1_confounder_safety_pass": bool(
            formal and selected_row is not None and selected_row["d1_pass"]
        ),
        "d2_role_superiority_preserved": bool(
            formal and selected_row is not None and selected_row["d2_pass"]
        ),
        "harmful_variable_guardrails_pass": bool(
            formal
            and selected_row is not None
            and selected_row["harmful_variable_guardrail_pass"]
        ),
        "history_and_model_integrity_pass": bool(
            integrity["integrity_pass"].astype(bool).all()
        ),
        "ideal_primary_family_her_at_most_0_01": bool(
            formal
            and selected_row is not None
            and float(selected_row["maximum_primary_harmful_exclusion_rate"])
            <= float(thresholds["ideal_maximum_harmful_exclusion_primary_family"])
        ),
        "stage2_bias_variance_open": bool(formal and selected is not None),
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "note": (
            "Smoke results are engineering-only and cannot unlock Stage 2."
            if not formal
            else "Development evidence cannot unlock confirmation, clinical effect, or policy."
        ),
    }
    return gate, uncertainty, d2, guardrails, evaluation


def integrity_audit(
    metrics: pd.DataFrame,
    classes: pd.DataFrame,
    assignments: pd.DataFrame,
    evidence: pd.DataFrame,
    nonlinear_diagnostics: pd.DataFrame,
    replication_integrity: pd.DataFrame,
    config: dict[str, Any],
    replications: int,
) -> dict[str, Any]:
    cells = len(config["cells"])
    methods = len(config["external_methods"]) + len(config["role_methods"])
    expected = {
        "metrics": cells * replications * methods,
        "classes": cells * replications * methods * 3,
        "assignments": cells * replications * methods * 21,
        "evidence": cells * replications * 10,
        "nonlinear_diagnostics": cells
        * replications
        * 3
        * int(config["evidence_folds"])
        * 2,
        "replication_integrity": cells * replications,
    }
    observed = {
        "metrics": len(metrics),
        "classes": len(classes),
        "assignments": len(assignments),
        "evidence": len(evidence),
        "nonlinear_diagnostics": len(nonlinear_diagnostics),
        "replication_integrity": len(replication_integrity),
    }
    duplicates = {
        "metrics": int(
            metrics.duplicated(["cell_id", "replication", "method"]).sum()
        ),
        "classes": int(
            classes.duplicated(
                ["cell_id", "replication", "method", "role"]
            ).sum()
        ),
        "assignments": int(
            assignments.duplicated(
                ["cell_id", "replication", "method", "decision_time", "variable"]
            ).sum()
        ),
        "evidence": int(
            evidence.duplicated(
                ["cell_id", "replication", "decision_time", "variable"]
            ).sum()
        ),
    }
    nonfinite_metrics = int(
        (~np.isfinite(metrics[METRIC_COLUMNS].to_numpy(dtype=float))).sum()
    )
    evidence_numeric = [
        column
        for column in evidence.select_dtypes(include=[np.number]).columns
        if column not in {"replication", "seed", "n", "decision_time"}
    ]
    nonfinite_evidence = int(
        (~np.isfinite(evidence[evidence_numeric].to_numpy(dtype=float))).sum()
    )
    pass_flag = bool(
        expected == observed
        and all(value == 0 for value in duplicates.values())
        and nonfinite_metrics == 0
        and nonfinite_evidence == 0
        and replication_integrity["integrity_pass"].astype(bool).all()
        and metrics["history_only_violations"].max() == 0
    )
    return {
        "expected_rows": expected,
        "observed_rows": observed,
        "duplicate_rows": duplicates,
        "nonfinite_metric_values": nonfinite_metrics,
        "nonfinite_evidence_values": nonfinite_evidence,
        "maximum_history_only_violations": float(
            metrics["history_only_violations"].max()
        ),
        "all_replication_evidence_integrity_pass": bool(
            replication_integrity["integrity_pass"].astype(bool).all()
        ),
        "integrity_pass": pass_flag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage1_nonlinear_roles_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "development"], required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    if args.workers <= 0:
        raise SystemExit("workers must be positive")

    started = time.perf_counter()
    config = load_json(args.config)
    base_dgp = load_json(config["base_dgp_config"])
    role_config = load_json("configs/dynamic_role_benchmark.json")
    truth = pd.read_csv(PROJECT_ROOT / config["oracle_roles_path"])
    replications = int(
        config[
            "smoke_replications"
            if args.mode == "smoke"
            else "development_replications"
        ]
    )
    relative_output = args.output_root or (
        f"results/simulation/v3_stage1_nonlinear_roles_v1/{args.mode}"
    )
    output_root = PROJECT_ROOT / relative_output
    output_root.mkdir(parents=True, exist_ok=True)

    payloads = [
        (
            config,
            base_dgp,
            role_config,
            truth.to_dict("records"),
            cell,
            cell_index,
            replication,
        )
        for cell_index, cell in enumerate(config["cells"])
        for replication in range(replications)
    ]
    outputs: list[dict[str, list[dict[str, Any]]]] = []
    if args.workers == 1:
        for index, payload in enumerate(payloads):
            outputs.append(run_replication(payload))
            if index == 0 or (index + 1) % 10 == 0:
                print(f"completed {index + 1}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, output in enumerate(executor.map(run_replication, payloads)):
                outputs.append(output)
                if index == 0 or (index + 1) % 10 == 0:
                    print(f"completed {index + 1}/{len(payloads)}", flush=True)

    def frame(name: str) -> pd.DataFrame:
        return pd.DataFrame([row for output in outputs for row in output[name]])

    metrics = frame("metrics").sort_values(["cell_id", "replication", "method"])
    classes = frame("classes").sort_values(
        ["cell_id", "replication", "method", "role"]
    )
    assignments = frame("assignments").sort_values(
        ["cell_id", "replication", "method", "decision_time", "variable"]
    )
    selector_diagnostics = frame("selector_diagnostics").sort_values(
        ["cell_id", "replication", "method", "channel", "decision_time"]
    )
    nonlinear_diagnostics = frame("nonlinear_diagnostics").sort_values(
        ["cell_id", "replication", "decision_time", "fold", "channel"]
    )
    evidence = frame("evidence").sort_values(
        ["cell_id", "replication", "decision_time", "variable"]
    )
    replication_integrity = frame("integrity").sort_values(
        ["cell_id", "replication"]
    )
    summary = summarize(metrics).sort_values(["cell_id", "method"])
    audit = integrity_audit(
        metrics,
        classes,
        assignments,
        evidence,
        nonlinear_diagnostics,
        replication_integrity,
        config,
        replications,
    )
    gate, uncertainty, d2, guardrails, evaluation = build_gate(
        metrics, replication_integrity, config, args.mode
    )
    gate["full_output_integrity_pass"] = bool(audit["integrity_pass"])
    if not audit["integrity_pass"]:
        gate["stage1_pass"] = False
        gate["stage2_bias_variance_open"] = False

    tables = {
        "v3_stage1_role_metrics_by_replication.csv": metrics,
        "v3_stage1_role_metrics_by_cell.csv": summary,
        "v3_stage1_role_class_metrics.csv": classes,
        "v3_stage1_role_assignments.csv": assignments,
        "v3_stage1_selector_diagnostics.csv": selector_diagnostics,
        "v3_stage1_nonlinear_model_diagnostics.csv": nonlinear_diagnostics,
        "v3_stage1_nonlinear_evidence.csv": evidence,
        "v3_stage1_replication_integrity.csv": replication_integrity,
        "v3_stage1_metric_uncertainty.csv": uncertainty,
        "v3_stage1_d2_comparison.csv": d2,
        "v3_stage1_guardrail_comparison.csv": guardrails,
        "v3_stage1_candidate_evaluation.csv": evaluation,
    }
    for filename, table in tables.items():
        table.to_csv(output_root / filename, index=False)
    pd.DataFrame(config["cells"]).to_csv(
        output_root / "v3_stage1_cell_manifest.csv", index=False
    )
    (output_root / "v3_stage1_integrity.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_root / "v3_stage1_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=False), encoding="utf-8"
    )

    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "mode": args.mode,
        "development_only": True,
        "config_path": args.config,
        "config_sha256": sha256(PROJECT_ROOT / args.config),
        "contract_sha256": sha256(PROJECT_ROOT / config["contract"]),
        "literature_audit_sha256": sha256(
            PROJECT_ROOT / config["literature_audit"]
        ),
        "base_dgp_sha256": sha256(PROJECT_ROOT / config["base_dgp_config"]),
        "oracle_roles_sha256": sha256(PROJECT_ROOT / config["oracle_roles_path"]),
        "v3_dgp_code_sha256": sha256(
            PROJECT_ROOT / "src/simulation/v3_nonlinear_role_dgp.py"
        ),
        "v3_role_code_sha256": sha256(
            PROJECT_ROOT / "src/roles/v3_nonlinear_role_learner.py"
        ),
        "runner_code_sha256": sha256(Path(__file__)),
        "replications_per_cell": replications,
        "cells": len(config["cells"]),
        "workers_execution_only": args.workers,
        "patient_level_trajectories_persisted": False,
        "methods": list(config["external_methods"]) + list(config["role_methods"]),
        "output_sha256": {
            filename: sha256(output_root / filename) for filename in tables
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
