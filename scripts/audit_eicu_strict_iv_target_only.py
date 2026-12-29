#!/usr/bin/env python3
"""Independent formula and integrity audit of the eICU target-only analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NORMAL_975 = 1.959963984540054
ESTIMATORS = ["incremental_ipw_ht", "incremental_ipw_hajek", "gcomp", "sdr"]
RAW_IDENTIFIER_COLUMNS = {
    "patientunitstayid",
    "patienthealthsystemstayid",
    "uniquepid",
    "hospitalid",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def incremental_ratio(action: np.ndarray, propensity: np.ndarray, delta: float) -> np.ndarray:
    denominator = 1.0 - propensity + delta * propensity
    return np.where(action == 1, delta / denominator, 1.0 / denominator)


def cluster_se(influence: np.ndarray, clusters: np.ndarray) -> float:
    influence = np.asarray(influence, dtype=float)
    centered = influence - influence.mean()
    sums = (
        pd.Series(centered)
        .groupby(pd.Series(np.asarray(clusters)), sort=False)
        .sum()
        .to_numpy()
    )
    count = len(sums)
    variance = (count / (count - 1.0)) * np.square(sums).sum() / influence.size**2
    return float(np.sqrt(max(variance, 0.0)))


def summarize_weight(weight: np.ndarray) -> dict[str, float]:
    values = np.asarray(weight, dtype=float)
    order = np.sort(values)[::-1]
    top_n = max(1, int(np.ceil(0.01 * len(order))))
    ess = float(values.sum() ** 2 / np.square(values).sum())
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "minimum": float(values.min()),
        "p01": float(np.quantile(values, 0.01)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(values.max()),
        "ess": ess,
        "ess_fraction": ess / len(values),
        "top_1pct_weight_share": float(order[:top_n].sum() / order.sum()),
    }


def classification_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=float)
    clipped = np.clip(prediction, 1e-8, 1.0 - 1e-8)
    return {
        "auc": float(roc_auc_score(y, prediction)) if len(np.unique(y)) == 2 else np.nan,
        "brier": float(brier_score_loss(y, prediction)),
        "logloss": float(log_loss(y, clipped, labels=[0, 1])),
        "calibration_gap": float(prediction.mean() - y.mean()),
        "observed_rate": float(y.mean()),
        "predicted_rate": float(prediction.mean()),
        "prediction_min": float(prediction.min()),
        "prediction_max": float(prediction.max()),
    }


def numeric_error(left: float, right: float) -> float:
    if pd.isna(left) and pd.isna(right):
        return 0.0
    return abs(float(left) - float(right))


def audit_propensity(
    nuisance: pd.DataFrame, public: pd.DataFrame
) -> tuple[float, int]:
    errors: list[float] = []
    rows_checked = 0
    total_by_stage_state = nuisance.groupby(
        ["decision_index", "prior_positive_state"], observed=True
    ).size()
    total_by_stage = nuisance.groupby("decision_index", observed=True).size()
    for row in public.itertuples(index=False):
        mask = nuisance["fold_id"].eq(int(row.fold)) & nuisance["decision_index"].eq(
            int(row.decision_index)
        )
        stage_valid_n = int(mask.sum())
        state_value = str(row.prior_positive_state).lower()
        if row.model == "pooled":
            prediction_column = "crossfit_pooled_propensity"
            n_train = int(total_by_stage[int(row.decision_index)] - mask.sum())
        else:
            state = state_value == "true"
            mask &= nuisance["prior_positive_state"].eq(state)
            prediction_column = (
                "crossfit_state_propensity"
                if row.model == "state_stratified"
                else "crossfit_pooled_propensity"
            )
            n_train = (
                int(
                    total_by_stage_state[(int(row.decision_index), state)]
                    - mask.sum()
                )
                if row.model == "state_stratified"
                else int(total_by_stage[int(row.decision_index)] - stage_valid_n)
            )
        y = nuisance.loc[mask, "a_iv_event"].to_numpy(dtype=int)
        prediction = nuisance.loc[mask, prediction_column].to_numpy(dtype=float)
        reconstructed = classification_metrics(y, prediction)
        errors.extend(
            numeric_error(reconstructed[column], getattr(row, column))
            for column in reconstructed
        )
        errors.append(abs(n_train - int(row.n_train)))
        errors.append(abs(len(y) - int(row.n_valid)))
        rows_checked += 1
    return max(errors, default=0.0), rows_checked


def run(config_path: Path) -> dict[str, Any]:
    config = load_json(config_path)
    output = PROJECT_ROOT / str(config["output_directory"])
    private = PROJECT_ROOT / str(config["private_directory"])
    manifest = load_json(output / "run_manifest.json")
    estimates = pd.read_csv(output / "estimates.csv")
    contrasts = pd.read_csv(output / "contrasts.csv")
    weights_public = pd.read_csv(output / "incremental_weight_diagnostics.csv")
    propensity_public = pd.read_csv(output / "propensity_diagnostics.csv")
    q_public = pd.read_csv(output / "q_diagnostics.csv")
    folds_public = pd.read_csv(output / "fold_estimates.csv")
    nuisance_path = private / "crossfit_propensity.parquet"
    contribution_path = private / "crossfit_contributions.parquet"
    nuisance = pd.read_parquet(nuisance_path)
    contribution = pd.read_parquet(contribution_path)
    fold_map_path = PROJECT_ROOT / str(config["hospital_fold_map"])

    hash_checks = {
        "config": sha256_file(config_path) == manifest["config_sha256"],
        "panel": sha256_file(PROJECT_ROOT / str(config["panel"]))
        == manifest["panel_sha256"],
        "fold_map": sha256_file(fold_map_path) == manifest["hospital_fold_map_sha256"],
        "propensity": sha256_file(nuisance_path)
        == manifest["crossfit_propensity_sha256"],
        "contributions": sha256_file(contribution_path)
        == manifest["crossfit_contributions_sha256"],
    }

    nuisance_keys = ["stay_key", "decision_index"]
    contribution_indexed = contribution.set_index("stay_key")
    propensity_finite = bool(
        np.isfinite(
            nuisance[["crossfit_state_propensity", "crossfit_pooled_propensity"]]
        ).all().all()
    )
    propensity_in_unit_interval = bool(
        nuisance[["crossfit_state_propensity", "crossfit_pooled_propensity"]]
        .ge(0)
        .all()
        .all()
        and nuisance[["crossfit_state_propensity", "crossfit_pooled_propensity"]]
        .le(1)
        .all()
        .all()
    )
    raw_identifiers = sorted(
        RAW_IDENTIFIER_COLUMNS.intersection(nuisance.columns).union(
            RAW_IDENTIFIER_COLUMNS.intersection(contribution.columns)
        )
    )
    source_columns = sorted(
        column
        for column in set(nuisance.columns).union(contribution.columns)
        if "source" in column.lower() or "mimic" in column.lower()
    )

    reconstructed_weights: dict[float, np.ndarray] = {}
    weight_errors: list[float] = []
    weight_summary_errors: list[float] = []
    for delta in [float(value) for value in config["deltas"]]:
        ratio = incremental_ratio(
            nuisance["a_iv_event"].to_numpy(dtype=int),
            nuisance["crossfit_state_propensity"].to_numpy(dtype=float),
            delta,
        )
        terminal = (
            pd.Series(ratio, index=nuisance.index)
            .groupby(nuisance["stay_key"], sort=False)
            .prod()
            .reindex(contribution_indexed.index)
            .to_numpy()
        )
        reconstructed_weights[delta] = terminal
        stored = contribution_indexed[f"ipw_weight_delta_{delta:g}"].to_numpy(dtype=float)
        weight_errors.append(float(np.max(np.abs(terminal - stored))))
        summary = summarize_weight(terminal)
        public = weights_public.loc[weights_public["delta"].eq(delta)].iloc[0]
        weight_summary_errors.extend(
            numeric_error(value, public[key]) for key, value in summary.items()
        )

    estimate_errors: list[float] = []
    contrast_errors: list[float] = []
    fold_errors: list[float] = []
    delta_one_errors: list[float] = []
    for outcome in config["outcomes"]:
        y = contribution_indexed[str(outcome)].to_numpy(dtype=float)
        clusters = contribution_indexed["hospital_key"].to_numpy()
        values: dict[tuple[str, float], np.ndarray] = {}
        influences: dict[tuple[str, float], np.ndarray] = {}
        observed = float(y.mean())
        observed_se = cluster_se(y - observed, clusters)
        observed_public = estimates.loc[
            estimates["outcome"].eq(outcome)
            & estimates["estimator"].eq("observed_natural_risk")
        ].iloc[0]
        for key, value in {
            "estimate": observed,
            "se": observed_se,
            "ci_lower": observed - NORMAL_975 * observed_se,
            "ci_upper": observed + NORMAL_975 * observed_se,
        }.items():
            estimate_errors.append(numeric_error(value, observed_public[key]))
        for delta in [float(value) for value in config["deltas"]]:
            weight = reconstructed_weights[delta]
            ht = weight * y
            hajek_estimate = float(np.sum(weight * y) / np.sum(weight))
            hajek_influence = weight * (y - hajek_estimate) / weight.mean()
            values[("incremental_ipw_ht", delta)] = ht
            values[("incremental_ipw_hajek", delta)] = np.full(len(y), hajek_estimate)
            influences[("incremental_ipw_ht", delta)] = ht - ht.mean()
            influences[("incremental_ipw_hajek", delta)] = hajek_influence
            for estimator, estimate_value, influence in [
                ("incremental_ipw_ht", float(ht.mean()), ht - ht.mean()),
                ("incremental_ipw_hajek", hajek_estimate, hajek_influence),
            ]:
                se = cluster_se(influence, clusters)
                public = estimates.loc[
                    estimates["outcome"].eq(outcome)
                    & estimates["estimator"].eq(estimator)
                    & estimates["delta"].eq(delta)
                ].iloc[0]
                for key, value in {
                    "estimate": estimate_value,
                    "se": se,
                    "ci_lower": estimate_value - NORMAL_975 * se,
                    "ci_upper": estimate_value + NORMAL_975 * se,
                }.items():
                    estimate_errors.append(numeric_error(value, public[key]))
            for estimator in ("gcomp", "sdr"):
                pseudo = contribution_indexed[
                    f"{outcome}__{estimator}__delta_{delta:g}"
                ].to_numpy(dtype=float)
                estimate_value = float(pseudo.mean())
                influence = pseudo - estimate_value
                values[(estimator, delta)] = pseudo
                influences[(estimator, delta)] = influence
                se = cluster_se(influence, clusters)
                public = estimates.loc[
                    estimates["outcome"].eq(outcome)
                    & estimates["estimator"].eq(estimator)
                    & estimates["delta"].eq(delta)
                ].iloc[0]
                for key, value in {
                    "estimate": estimate_value,
                    "se": se,
                    "ci_lower": estimate_value - NORMAL_975 * se,
                    "ci_upper": estimate_value + NORMAL_975 * se,
                }.items():
                    estimate_errors.append(numeric_error(value, public[key]))
            if delta == 1.0:
                delta_one_errors.append(abs(float(ht.mean()) - observed))

        low = min(float(value) for value in config["deltas"])
        high = max(float(value) for value in config["deltas"])
        for estimator in ESTIMATORS:
            if estimator == "incremental_ipw_hajek":
                low_estimate = float(
                    estimates.loc[
                        estimates["outcome"].eq(outcome)
                        & estimates["estimator"].eq(estimator)
                        & estimates["delta"].eq(low),
                        "estimate",
                    ].iloc[0]
                )
                high_estimate = float(
                    estimates.loc[
                        estimates["outcome"].eq(outcome)
                        & estimates["estimator"].eq(estimator)
                        & estimates["delta"].eq(high),
                        "estimate",
                    ].iloc[0]
                )
            else:
                low_estimate = float(values[(estimator, low)].mean())
                high_estimate = float(values[(estimator, high)].mean())
            difference = high_estimate - low_estimate
            difference_influence = influences[(estimator, high)] - influences[(estimator, low)]
            difference_se = cluster_se(difference_influence, clusters)
            public_difference = contrasts.loc[
                contrasts["outcome"].eq(outcome)
                & contrasts["estimator"].eq(estimator)
                & contrasts["scale"].eq("risk_difference")
            ].iloc[0]
            for key, value in {
                "estimate": difference,
                "se": difference_se,
                "ci_lower": difference - NORMAL_975 * difference_se,
                "ci_upper": difference + NORMAL_975 * difference_se,
            }.items():
                contrast_errors.append(numeric_error(value, public_difference[key]))
            ratio = high_estimate / low_estimate
            log_influence = (
                influences[(estimator, high)] / high_estimate
                - influences[(estimator, low)] / low_estimate
            )
            log_se = cluster_se(log_influence, clusters)
            public_ratio = contrasts.loc[
                contrasts["outcome"].eq(outcome)
                & contrasts["estimator"].eq(estimator)
                & contrasts["scale"].eq("risk_ratio")
            ].iloc[0]
            for key, value in {
                "estimate": ratio,
                "se": log_se,
                "ci_lower": float(np.exp(np.log(ratio) - NORMAL_975 * log_se)),
                "ci_upper": float(np.exp(np.log(ratio) + NORMAL_975 * log_se)),
            }.items():
                contrast_errors.append(numeric_error(value, public_ratio[key]))

        for row in folds_public.loc[folds_public["outcome"].eq(outcome)].itertuples(
            index=False
        ):
            fold_mask = contribution_indexed["fold_id"].eq(int(row.fold)).to_numpy()
            if row.estimator == "observed_natural_risk":
                reconstructed = float(y[fold_mask].mean())
            elif row.estimator == "incremental_ipw_ht":
                reconstructed = float(
                    np.mean(reconstructed_weights[float(row.delta)][fold_mask] * y[fold_mask])
                )
            elif row.estimator == "incremental_ipw_hajek":
                weight = reconstructed_weights[float(row.delta)][fold_mask]
                reconstructed = float(np.sum(weight * y[fold_mask]) / np.sum(weight))
            else:
                reconstructed = float(values[(row.estimator, float(row.delta))][fold_mask].mean())
            fold_errors.append(numeric_error(reconstructed, row.estimate))

    propensity_error, propensity_rows = audit_propensity(nuisance, propensity_public)
    counts = {
        "estimates": int(len(estimates)),
        "contrasts": int(len(contrasts)),
        "fold_estimates": int(len(folds_public)),
        "propensity_diagnostics": int(len(propensity_public)),
        "q_diagnostics": int(len(q_public)),
        "weights": int(len(weights_public)),
    }
    expected_counts = {
        "estimates": 65,
        "contrasts": 40,
        "fold_estimates": 195,
        "propensity_diagnostics": 45,
        "q_diagnostics": 135,
        "weights": 3,
    }
    tolerance = 1e-12
    checks = {
        "all_hashes_match": all(hash_checks.values()),
        "artifact_counts_match": counts == expected_counts,
        "nuisance_rows_complete": len(nuisance) == 128242,
        "contribution_rows_complete": len(contribution) == 45282,
        "no_duplicate_nuisance_keys": not bool(nuisance.duplicated(nuisance_keys).any()),
        "no_duplicate_contribution_stays": not bool(contribution["stay_key"].duplicated().any()),
        "no_raw_identifiers": not raw_identifiers,
        "no_source_or_mimic_columns": not source_columns,
        "propensities_finite": propensity_finite,
        "propensities_in_unit_interval": propensity_in_unit_interval,
        "fold_overlap_absent": all(
            int((contribution.groupby(key)["fold_id"].nunique() > 1).sum()) == 0
            for key in ("hospital_key", "patient_key", "healthsystem_key")
        ),
        "weight_rows_exact": max(weight_errors, default=0.0) <= tolerance,
        "weight_summaries_reproduced": max(weight_summary_errors, default=0.0)
        <= tolerance,
        "estimates_reproduced": max(estimate_errors, default=0.0) <= tolerance,
        "contrasts_reproduced": max(contrast_errors, default=0.0) <= tolerance,
        "fold_estimates_reproduced": max(fold_errors, default=0.0) <= tolerance,
        "propensity_diagnostics_reproduced": propensity_error <= tolerance,
        "delta_one_ipw_exact": max(delta_one_errors, default=0.0) <= tolerance,
        "q_diagnostics_finite_and_complete": len(q_public) == 135
        and bool(
            np.isfinite(
                q_public[["mse", "prediction_min", "prediction_max"]]
            ).all().all()
        ),
    }
    audit = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "auditor_does_not_import_formal_runner": True,
        "hash_checks": hash_checks,
        "artifact_counts": counts,
        "expected_artifact_counts": expected_counts,
        "raw_identifier_columns": raw_identifiers,
        "source_or_mimic_columns": source_columns,
        "propensity_rows_reconstructed": propensity_rows,
        "maximum_weight_row_error": max(weight_errors, default=0.0),
        "maximum_weight_summary_error": max(weight_summary_errors, default=0.0),
        "maximum_estimate_error": max(estimate_errors, default=0.0),
        "maximum_contrast_error": max(contrast_errors, default=0.0),
        "maximum_fold_estimate_error": max(fold_errors, default=0.0),
        "maximum_propensity_diagnostic_error": propensity_error,
        "maximum_delta_one_ipw_error": max(delta_one_errors, default=0.0),
        "checks": checks,
        "independent_audit_pass": all(checks.values()),
        "clinical_effect_interpretation_gate_open": False,
        "policy_gate_open": False,
    }
    audit_output = output / "independent_audit_v1"
    audit_output.mkdir(parents=True, exist_ok=True)
    (audit_output / "audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eicu_strict_iv_target_only_v1.json")
    args = parser.parse_args()
    run(PROJECT_ROOT / args.config)


if __name__ == "__main__":
    main()
