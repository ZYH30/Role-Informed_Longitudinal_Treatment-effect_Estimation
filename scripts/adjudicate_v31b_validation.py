#!/usr/bin/env python3
"""Frozen scientific adjudication for the V3.1B whole-pipeline validation.

This file is created before formal validation results.  It computes every
scientific Boolean from the frozen contract without tuning or fallback paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v31b_validation_v1.json"
PARENT_CONFIG = ROOT / "configs/v31b_scb_development_v1.json"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _method_metrics(frame: pd.DataFrame) -> dict[str, float]:
    errors = frame["error"].to_numpy(dtype=float)
    mean_se = float(frame["refit_se"].mean())
    error_sd = float(np.std(errors, ddof=1))
    ratio = float(error_sd / mean_se)
    return {
        "tasks": int(len(frame)),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
        "mean_refit_se": mean_se,
        "error_sd": error_sd,
        "sd_to_mean_se": ratio,
        "absolute_bias_to_mean_se": float(abs(np.mean(errors)) / mean_se),
        "calibration_loss": float(abs(np.log(ratio))),
        "mean_refit_to_naive_se_ratio": float(
            mean_se / frame["naive_se"].mean()
        ),
    }


def build_metrics(
    candidate: pd.DataFrame,
    candidate_refits: pd.DataFrame,
    companion: pd.DataFrame,
) -> dict[str, Any]:
    scb_overall = _method_metrics(candidate)
    scb_overall["finite_v_coverage"] = float(
        candidate["finite_v_covered"].astype(bool).mean()
    )
    scb_profiles = {
        str(profile): {
            **_method_metrics(frame),
            "finite_v_coverage": float(
                frame["finite_v_covered"].astype(bool).mean()
            ),
        }
        for profile, frame in candidate.groupby("source_scenario", sort=True)
    }
    methods = {
        str(method): _method_metrics(frame)
        for method, frame in companion.groupby("method", sort=True)
    }
    companion_profiles = {
        str(method): {
            str(profile): _method_metrics(subset)
            for profile, subset in frame.groupby("source_scenario", sort=True)
        }
        for method, frame in companion.groupby("method", sort=True)
    }
    if set(methods) != {"target_only", "v31a_binary"}:
        raise AssertionError("paired companion method set is incomplete")

    task_jumps = []
    for _, row in candidate.iterrows():
        refits = candidate_refits.loc[
            candidate_refits["sentinel_id"].eq(row["sentinel_id"])
            & candidate_refits["replication"].eq(row["replication"])
        ]
        task_jumps.append(
            float(
                np.mean(
                    np.abs(
                        refits["source_outcome_weight"].to_numpy(dtype=float)
                        - float(row["source_outcome_weight"])
                    )
                )
            )
        )
    binary_jump = float(
        companion.loc[
            companion["method"].eq("v31a_binary"),
            "mean_absolute_refit_weight_jump",
        ].mean()
    )
    scb_jump = float(np.mean(task_jumps))
    target_rmse = methods["target_only"]["rmse"]
    binary_rmse = methods["v31a_binary"]["rmse"]
    profile_ratios = {
        profile: float(
            values["rmse"]
            / companion_profiles["target_only"][profile]["rmse"]
        )
        for profile, values in scb_profiles.items()
    }
    return {
        "scb_overall": scb_overall,
        "scb_profiles": scb_profiles,
        "target_only_overall": methods["target_only"],
        "binary_overall": methods["v31a_binary"],
        "overall_rmse_ratio_vs_target_only": float(
            scb_overall["rmse"] / target_rmse
        ),
        "maximum_profile_rmse_ratio_vs_target_only": float(
            max(profile_ratios.values())
        ),
        "profile_rmse_ratios_vs_target_only": profile_ratios,
        "overall_rmse_ratio_vs_binary": float(
            scb_overall["rmse"] / binary_rmse
        ),
        "scb_mean_absolute_refit_weight_jump": scb_jump,
        "binary_mean_absolute_refit_weight_jump": binary_jump,
        "weight_jump_ratio_vs_binary": float(scb_jump / binary_jump)
        if binary_jump > 0.0
        else (0.0 if scb_jump == 0.0 else float("inf")),
        "scb_calibration_loss": scb_overall["calibration_loss"],
        "binary_calibration_loss": methods["v31a_binary"]["calibration_loss"],
        "calibration_loss_ratio_vs_binary": float(
            scb_overall["calibration_loss"]
            / methods["v31a_binary"]["calibration_loss"]
        )
        if methods["v31a_binary"]["calibration_loss"] > 0.0
        else (
            0.0 if scb_overall["calibration_loss"] == 0.0 else float("inf")
        ),
    }


def evaluate_metrics(
    metrics: dict[str, Any], gates: dict[str, Any]
) -> dict[str, bool]:
    overall = metrics["scb_overall"]
    profiles = list(metrics["scb_profiles"].values())
    checks = {
        "overall_coverage": float(gates["overall_coverage_lower"])
        <= overall["finite_v_coverage"]
        <= float(gates["overall_coverage_upper"]),
        "overall_sd_to_se": float(gates["overall_sd_to_se_lower"])
        <= overall["sd_to_mean_se"]
        <= float(gates["overall_sd_to_se_upper"]),
        "profile_sd_to_se": all(
            float(gates["profile_sd_to_se_lower"])
            <= row["sd_to_mean_se"]
            <= float(gates["profile_sd_to_se_upper"])
            for row in profiles
        ),
        "overall_and_profile_bias": overall["absolute_bias_to_mean_se"]
        <= float(gates["maximum_absolute_bias_to_mean_se"])
        and all(
            row["absolute_bias_to_mean_se"]
            <= float(gates["maximum_absolute_bias_to_mean_se"])
            for row in profiles
        ),
        "refit_to_naive_se": overall["mean_refit_to_naive_se_ratio"]
        >= float(gates["minimum_refit_to_naive_se_ratio"]),
        "overall_rmse_vs_target_only": metrics[
            "overall_rmse_ratio_vs_target_only"
        ]
        <= float(gates["maximum_rmse_ratio_vs_target_only"]),
        "profile_rmse_vs_target_only": metrics[
            "maximum_profile_rmse_ratio_vs_target_only"
        ]
        <= float(gates["maximum_profile_rmse_ratio_vs_target_only"]),
        "overall_rmse_vs_binary": metrics["overall_rmse_ratio_vs_binary"]
        <= float(gates["maximum_rmse_ratio_vs_binary"]),
        "weight_jump_vs_binary": metrics["weight_jump_ratio_vs_binary"]
        <= float(gates["maximum_weight_jump_ratio_vs_binary"]),
        "calibration_loss_vs_binary": metrics[
            "calibration_loss_ratio_vs_binary"
        ]
        <= float(gates["maximum_calibration_loss_ratio_vs_binary"]),
    }
    return {name: bool(value) for name, value in checks.items()}


def main() -> None:
    validation = _load(CONFIG)
    parent = _load(PARENT_CONFIG)
    output_root = ROOT / validation["output_directory"]
    candidate_dir = output_root / "validation_candidate"
    companion_dir = output_root / "validation_companion"
    candidate_integrity = _load(candidate_dir / "v31b_validation_integrity.json")
    companion_integrity = _load(companion_dir / "v31b_companion_integrity.json")
    candidate_manifest = _load(candidate_dir / "run_manifest.json")
    companion_manifest = _load(companion_dir / "run_manifest.json")
    candidate_audit = _load(
        output_root
        / "posthoc_audit/validation_candidate_formal_independent_audit.json"
    )
    companion_audit = _load(
        output_root
        / "posthoc_audit/validation_companion_formal_independent_audit.json"
    )
    candidate = pd.read_csv(candidate_dir / "v31b_validation_inference.csv")
    candidate_refits = pd.read_csv(candidate_dir / "v31b_validation_refits.csv")
    companion = pd.read_csv(companion_dir / "v31b_companion_inference.csv")
    metrics = build_metrics(candidate, candidate_refits, companion)
    scientific_checks = evaluate_metrics(metrics, parent["validation_gates"])
    integrity_checks = {
        "candidate_integrity": bool(candidate_integrity["integrity_pass"]),
        "companion_integrity": bool(companion_integrity["integrity_pass"]),
        "candidate_independent_audit": bool(candidate_audit["audit_pass"]),
        "companion_independent_audit": bool(companion_audit["audit_pass"]),
        "candidate_resume_zero_recompute": int(candidate_manifest["resumed_tasks"])
        == 48
        and int(candidate_manifest["new_tasks"]) == 0,
        "companion_resume_zero_recompute": int(companion_manifest["resumed_tasks"])
        == 48
        and int(companion_manifest["new_tasks"]) == 0,
        "candidate_task_and_refit_count": len(candidate) == 48
        and len(candidate_refits) == 1152,
        "companion_task_and_refit_count": len(companion) == 96
        and int(companion_manifest["total_companion_refits"]) == 2304,
    }
    integrity_checks = {name: bool(value) for name, value in integrity_checks.items()}
    development_pass = bool(
        all(integrity_checks.values()) and all(scientific_checks.values())
    )
    report = {
        "stage": "V3.1B_SCB_Whole_Pipeline_Validation_Adjudication",
        "selected_tau": float(validation["selected_tau"]),
        "integrity_checks": integrity_checks,
        "scientific_checks": scientific_checks,
        "metrics": metrics,
        "validation_development_pass": development_pass,
        "independent_confirmation_design_open": development_pass,
        "independent_confirmation_execution_open": False,
        "coverage_success_claim_allowed": development_pass,
        "top_tier_methodological_candidate": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    output = output_root / "validation_adjudication/v31b_validation_adjudication.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
