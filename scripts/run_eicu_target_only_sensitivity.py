#!/usr/bin/env python3
"""Bounded pooled-propensity and hospital-influence sensitivity analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NORMAL_975 = 1.959963984540054


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def incremental_ratio(action: np.ndarray, propensity: np.ndarray, delta: float) -> np.ndarray:
    denominator = 1.0 - propensity + delta * propensity
    return np.where(action == 1, delta / denominator, 1.0 / denominator)


def cluster_se(influence: np.ndarray, clusters: np.ndarray) -> float:
    centered = np.asarray(influence, dtype=float) - float(np.mean(influence))
    sums = (
        pd.Series(centered)
        .groupby(pd.Series(np.asarray(clusters)), sort=False)
        .sum()
        .to_numpy()
    )
    count = len(sums)
    variance = (count / (count - 1.0)) * np.square(sums).sum() / len(centered) ** 2
    return float(np.sqrt(max(variance, 0.0)))


def weight_summary(weight: np.ndarray) -> dict[str, float]:
    values = np.asarray(weight, dtype=float)
    ordered = np.sort(values)[::-1]
    top_n = max(1, int(np.ceil(0.01 * len(values))))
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
        "top_1pct_weight_share": float(ordered[:top_n].sum() / ordered.sum()),
    }


def estimate_ipw(
    y: np.ndarray, weight: np.ndarray, clusters: np.ndarray, estimator: str
) -> tuple[float, np.ndarray]:
    if estimator == "incremental_ipw_ht":
        values = weight * y
        estimate = float(values.mean())
        return estimate, values - estimate
    if estimator == "incremental_ipw_hajek":
        estimate = float(np.sum(weight * y) / np.sum(weight))
        influence = weight * (y - estimate) / weight.mean()
        return estimate, influence
    raise ValueError(estimator)


def run(config_path: Path) -> dict[str, Any]:
    config = load_json(config_path)
    nuisance_path = PROJECT_ROOT / str(config["nuisance"])
    contribution_path = PROJECT_ROOT / str(config["contributions"])
    contrast_path = PROJECT_ROOT / str(config["formal_contrasts"])
    fold_path = PROJECT_ROOT / str(config["formal_fold_estimates"])
    hash_checks = {
        "nuisance": sha256_file(nuisance_path) == config["nuisance_sha256"],
        "contributions": sha256_file(contribution_path)
        == config["contributions_sha256"],
        "formal_contrasts": sha256_file(contrast_path)
        == config["formal_contrasts_sha256"],
        "formal_fold_estimates": sha256_file(fold_path)
        == config["formal_fold_estimates_sha256"],
    }
    if not all(hash_checks.values()):
        raise AssertionError(f"input hash mismatch: {hash_checks}")
    nuisance = pd.read_parquet(nuisance_path)
    contribution = pd.read_parquet(contribution_path).set_index("stay_key")
    formal = pd.read_csv(contrast_path)
    fold_estimates = pd.read_csv(fold_path)
    action = nuisance["a_iv_event"].to_numpy(dtype=int)
    propensity = nuisance["crossfit_pooled_propensity"].to_numpy(dtype=float)

    terminal_weights: dict[float, np.ndarray] = {}
    weight_rows: list[dict[str, Any]] = []
    for delta in [float(value) for value in config["deltas"]]:
        ratio = incremental_ratio(action, propensity, delta)
        terminal = (
            pd.Series(ratio, index=nuisance.index)
            .groupby(nuisance["stay_key"], sort=False)
            .prod()
            .reindex(contribution.index)
            .to_numpy()
        )
        terminal_weights[delta] = terminal
        weight_rows.append(
            {"propensity_model": "pooled", "delta": delta, **weight_summary(terminal)}
        )

    estimate_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    low = min(terminal_weights)
    high = max(terminal_weights)
    clusters = contribution["hospital_key"].to_numpy()
    for outcome in config["outcomes"]:
        y = contribution[str(outcome)].to_numpy(dtype=float)
        for estimator in config["pooled_estimators"]:
            estimates: dict[float, float] = {}
            influences: dict[float, np.ndarray] = {}
            for delta in sorted(terminal_weights):
                estimate, influence = estimate_ipw(
                    y, terminal_weights[delta], clusters, str(estimator)
                )
                estimates[delta] = estimate
                influences[delta] = influence
                se = cluster_se(influence, clusters)
                estimate_rows.append(
                    {
                        "propensity_model": "pooled",
                        "outcome": str(outcome),
                        "estimator": str(estimator),
                        "delta": delta,
                        "estimate": estimate,
                        "se": se,
                        "ci_lower": estimate - NORMAL_975 * se,
                        "ci_upper": estimate + NORMAL_975 * se,
                    }
                )
            contrast = estimates[high] - estimates[low]
            contrast_influence = influences[high] - influences[low]
            contrast_se = cluster_se(contrast_influence, clusters)
            contrast_rows.append(
                {
                    "propensity_model": "pooled",
                    "outcome": str(outcome),
                    "estimator": str(estimator),
                    "contrast": f"delta_{high:g}_minus_delta_{low:g}",
                    "estimate": contrast,
                    "se": contrast_se,
                    "ci_lower": contrast - NORMAL_975 * contrast_se,
                    "ci_upper": contrast + NORMAL_975 * contrast_se,
                }
            )

    pooled_contrasts = pd.DataFrame(contrast_rows)
    state_ipw = formal.loc[
        formal["scale"].eq("risk_difference")
        & formal["estimator"].isin(config["pooled_estimators"])
    ][
        ["outcome", "estimator", "contrast", "estimate", "se", "ci_lower", "ci_upper"]
    ].copy()
    state_ipw.insert(0, "propensity_model", "state_stratified")
    paired = pd.concat([state_ipw, pooled_contrasts], ignore_index=True)

    influence_rows: list[dict[str, Any]] = []
    hospital_rows: list[dict[str, Any]] = []
    fold_direction: dict[str, list[float]] = {}
    for outcome in config["outcomes"]:
        contrast_contribution = (
            contribution[f"{outcome}__sdr__delta_{high:g}"].to_numpy(dtype=float)
            - contribution[f"{outcome}__sdr__delta_{low:g}"].to_numpy(dtype=float)
        )
        overall = float(contrast_contribution.mean())
        hospital_frame = pd.DataFrame(
            {
                "hospital_key": contribution["hospital_key"].to_numpy(),
                "contrast_contribution": contrast_contribution,
            }
        )
        hospital_summary = hospital_frame.groupby("hospital_key", observed=True).agg(
            stays=("contrast_contribution", "size"),
            hospital_mean=("contrast_contribution", "mean"),
            hospital_sum=("contrast_contribution", "sum"),
        )
        total_sum = float(contrast_contribution.sum())
        total_n = len(contrast_contribution)
        hospital_summary["leave_one_hospital_out"] = (
            total_sum - hospital_summary["hospital_sum"]
        ) / (total_n - hospital_summary["stays"])
        hospital_summary["loo_change"] = hospital_summary["leave_one_hospital_out"] - overall
        hospital_rows.extend(
            {
                "outcome": str(outcome),
                "hospital_rank": rank + 1,
                "stays": int(row.stays),
                "hospital_mean": float(row.hospital_mean),
                "leave_one_hospital_out": float(row.leave_one_hospital_out),
                "loo_change": float(row.loo_change),
            }
            for rank, row in enumerate(
                hospital_summary.sort_values("loo_change", key=lambda x: x.abs(), ascending=False)
                .itertuples()
            )
        )
        loo = hospital_summary["leave_one_hospital_out"]
        sign = np.sign(overall)
        fold_values = (
            fold_estimates.loc[
                fold_estimates["outcome"].eq(outcome)
                & fold_estimates["estimator"].eq("sdr")
            ]
            .pivot(index="fold", columns="delta", values="estimate")
        )
        fold_contrasts = (fold_values[high] - fold_values[low]).tolist()
        fold_direction[str(outcome)] = [float(value) for value in fold_contrasts]
        influence_rows.append(
            {
                "outcome": str(outcome),
                "overall_sdr_contrast": overall,
                "hospitals": int(len(hospital_summary)),
                "hospital_specific_negative": int((hospital_summary["hospital_mean"] < 0).sum()),
                "hospital_specific_positive": int((hospital_summary["hospital_mean"] > 0).sum()),
                "loo_minimum": float(loo.min()),
                "loo_maximum": float(loo.max()),
                "maximum_absolute_loo_change": float(hospital_summary["loo_change"].abs().max()),
                "loo_direction_retained_fraction": float((np.sign(loo) == sign).mean()),
                "fold_contrast_minimum": float(min(fold_contrasts)),
                "fold_contrast_maximum": float(max(fold_contrasts)),
                "fold_direction_retained_fraction": float(
                    np.mean(np.sign(fold_contrasts) == sign)
                ),
                "inference_scope": "fixed_nuisance_leave_one_hospital_out",
            }
        )

    weights = pd.DataFrame(weight_rows)
    influence = pd.DataFrame(influence_rows)
    hospital_influence = pd.DataFrame(hospital_rows)
    death_pooled = pooled_contrasts.loc[
        pooled_contrasts["outcome"].eq("recorded_death_by_24h")
    ]
    death_state = formal.loc[
        formal["outcome"].eq("recorded_death_by_24h")
        & formal["scale"].eq("risk_difference")
        & formal["estimator"].isin(["incremental_ipw_ht", "incremental_ipw_hajek", "sdr"])
    ]
    death_influence = influence.loc[
        influence["outcome"].eq("recorded_death_by_24h")
    ].iloc[0]
    checks = {
        "all_hashes_match": all(hash_checks.values()),
        "pooled_weights_finite": bool(np.isfinite(weights.select_dtypes("number")).all().all()),
        "pooled_weight_ess": float(weights["ess_fraction"].min())
        >= float(config["minimum_incremental_ess_fraction"]),
        "pooled_weight_concentration": float(weights["top_1pct_weight_share"].max())
        <= float(config["maximum_top_one_percent_weight_share"]),
        "death_negative_all_pooled_ipw": bool((death_pooled["estimate"] < 0).all()),
        "death_negative_state_ipw_and_sdr": bool((death_state["estimate"] < 0).all()),
        "death_negative_all_sdr_folds": bool(
            max(fold_direction["recorded_death_by_24h"]) < 0
        ),
        "death_loo_direction_retained": float(
            death_influence["loo_direction_retained_fraction"]
        )
        == 1.0,
        "no_q_refit": bool(config["no_q_refit"]),
        "source_borrowing_absent": not bool(config["source_borrowing_enabled"]),
    }
    integrity = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "hash_checks": hash_checks,
        "pooled_weight_minimum_ess_fraction": float(weights["ess_fraction"].min()),
        "pooled_weight_maximum_top_one_percent_share": float(
            weights["top_1pct_weight_share"].max()
        ),
        "checks": checks,
        "all_integrity_and_death_robustness_checks_pass": all(checks.values()),
        "no_q_refit": True,
        "source_rows_used": 0,
        "clinical_effect_interpretation_gate_open": False,
        "policy_gate_open": False,
    }
    output = PROJECT_ROOT / str(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(estimate_rows).to_csv(output / "pooled_ipw_estimates.csv", index=False)
    paired.to_csv(output / "paired_propensity_contrasts.csv", index=False)
    weights.to_csv(output / "pooled_weight_diagnostics.csv", index=False)
    influence.to_csv(output / "hospital_influence_summary.csv", index=False)
    hospital_influence.to_csv(output / "hospital_influence_ranked.csv", index=False)
    (output / "integrity_and_robustness.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    manifest = {
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(PROJECT_ROOT / str(config["protocol"])),
        "input_hash_checks": hash_checks,
        "pooled_propensity_was_already_cross_fitted_outcome_free": True,
        "models_refit": 0,
        "q_models_refit": 0,
        "source_rows_used": 0,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = {
        "integrity": integrity,
        "pooled_death_contrasts": death_pooled.to_dict("records"),
        "death_hospital_influence": death_influence.to_dict(),
        "fold_sdr_contrasts": fold_direction,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/eicu_strict_iv_target_only_sensitivity_v1.json"
    )
    args = parser.parse_args()
    run(PROJECT_ROOT / args.config)


if __name__ == "__main__":
    main()
