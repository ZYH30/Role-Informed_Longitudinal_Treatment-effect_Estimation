#!/usr/bin/env python3
"""Run the frozen V3 Stage 4 history-standardized source benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v2_conditional_source_gate import (
    build_environment_dgp,
    build_observation_profile,
)
from src.qualification.conditional_source_gate import (
    IncrementalPredictabilityThresholds,
    OrthogonalMomentThresholds,
    classify_incremental_predictability_gate,
    classify_orthogonal_moment_gate,
    incremental_source_predictability_stage,
    orthogonal_moment_stage,
)
from src.qualification.v3_history_standardized_gate import (
    HSOMTThresholds,
    evaluate_history_standardized_gate,
)
from src.simulation.v3_source_qualification_dgp import (
    simulate_v3_source_qualification_dgp,
)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(project_path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hs_thresholds(config: dict[str, Any]) -> HSOMTThresholds:
    return HSOMTThresholds(**config["qualification"])


def _v2_2_thresholds(config: dict[str, Any]) -> IncrementalPredictabilityThresholds:
    gate = config["conditional_gate"]
    return IncrementalPredictabilityThresholds(
        minimum_log_loss_gain=float(gate["minimum_log_loss_gain"]),
        failure_z=float(gate["failure_z"]),
        uncertain_z=float(gate["uncertain_z"]),
        minimum_overlap_fraction=float(
            config["conditional_model"]["minimum_overlap_fraction"]
        ),
    )


def _v2_3_thresholds(config: dict[str, Any]) -> OrthogonalMomentThresholds:
    gate = config["conditional_gate"]
    return OrthogonalMomentThresholds(
        minimum_rate_effect=float(gate["minimum_rate_effect"]),
        minimum_value_standardized_effect=float(
            gate["minimum_value_standardized_effect"]
        ),
        failure_z=float(gate["failure_z"]),
        uncertain_z=float(gate["uncertain_z"]),
        uncertain_minimum_effect_fraction=float(
            gate["uncertain_minimum_effect_fraction"]
        ),
        minimum_overlap_fraction=float(
            config["conditional_model"]["minimum_overlap_fraction"]
        ),
    )


def _population_profile(
    scenario: dict[str, Any], environment: str
) -> dict[str, float]:
    target = environment == "test"
    return {
        "c_mean": float(scenario["target_c_mean"]) if target else 0.0,
        "s_mean": 0.0,
        "u_mean": float(scenario["target_u_mean"]) if target else 0.0,
        "latent_state_loading": float(scenario["latent_state_loading"]),
    }


def _simulate_pair(
    scenario: dict[str, Any],
    scenario_index: int,
    replication: int,
    n: int,
    base_seed: int,
    config: dict[str, Any],
    parent_v2_1: dict[str, Any],
    observation_parent: dict[str, Any],
    dgp: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    positivity = float(dgp["positivity_strengths"]["standard"])
    for environment_index, environment in enumerate(parent_v2_1["environments"]):
        seed = (
            base_seed
            + scenario_index * 10_000_000
            + replication * 10_000
            + environment_index * 100
        )
        frames[environment] = simulate_v3_source_qualification_dgp(
            n=n,
            seed=seed,
            dgp_config=build_environment_dgp(
                dgp, parent_v2_1, scenario, environment
            ),
            observation_config=build_observation_profile(
                observation_parent, parent_v2_1, scenario, environment
            ),
            policy=observation_parent["fixed_observed_policy"],
            positivity_strength=positivity,
            population_config=_population_profile(scenario, environment),
            intervention="observational",
            sample_outcome=False,
            include_hidden=True,
        )
    return frames


def _annotate(
    frame: pd.DataFrame,
    scenario: dict[str, Any],
    replication: int,
) -> pd.DataFrame:
    output = frame.copy()
    output.insert(0, "replication", replication)
    output.insert(0, "scenario_class", scenario["scenario_class"])
    output.insert(0, "scenario", scenario["name"])
    return output


def _baseline_decision_row(
    method: str,
    decision: dict[str, Any],
    scenario: dict[str, Any],
    replication: int,
) -> dict[str, Any]:
    return {
        "scenario": scenario["name"],
        "scenario_class": scenario["scenario_class"],
        "expected_measurement_shift": bool(scenario["expected_measurement_shift"]),
        "expected_branch": scenario["expected_branch"],
        "expected_state": scenario["expected_state"],
        "history_sufficiency_design_qualified": bool(
            scenario["history_sufficiency_qualified"]
        ),
        "replication": replication,
        "method": method,
        "empirical_compatibility_state": decision["gate_state"],
        "identification_qualified_state": decision["gate_state"],
        **decision,
    }


def run_replication_task(
    task: tuple[
        int,
        dict[str, Any],
        int,
        int,
        int,
        int,
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
    ]
) -> dict[str, list[dict[str, Any]]]:
    (
        scenario_index,
        scenario,
        replication,
        n,
        base_seed,
        multiplier_draws,
        config,
        parent_v2_1,
        v2_2_config,
        v2_3_config,
        observation_parent,
        dgp,
    ) = task
    frames = _simulate_pair(
        scenario,
        scenario_index,
        replication,
        n,
        base_seed,
        config,
        parent_v2_1,
        observation_parent,
        dgp,
    )
    discovery = frames["discovery"]
    target = frames["test"]
    model = {
        **config["model"],
        "crossfit_folds": int(config["operating"]["crossfit_folds"]),
    }
    multiplier_seed = (
        base_seed
        + int(config["seeds"]["multiplier_offset"])
        + scenario_index * 1_000_003
        + replication * 101
    )
    hs = evaluate_history_standardized_gate(
        discovery,
        target,
        model,
        _hs_thresholds(config),
        multiplier_draws,
        multiplier_seed,
        bool(scenario["history_sufficiency_qualified"]),
    )

    stage_scores = _annotate(
        hs["component_results"].merge(hs["diagnostics"], on=["component", "channel"]),
        scenario,
        replication,
    ).to_dict("records")
    bootstrap = _annotate(
        hs["bootstrap"], scenario, replication
    ).to_dict("records")
    decisions: list[dict[str, Any]] = []
    for row in hs["decisions"].to_dict("records"):
        decisions.append(
            {
                "scenario": scenario["name"],
                "scenario_class": scenario["scenario_class"],
                "expected_measurement_shift": bool(
                    scenario["expected_measurement_shift"]
                ),
                "expected_branch": scenario["expected_branch"],
                "expected_state": scenario["expected_state"],
                "history_sufficiency_design_qualified": bool(
                    scenario["history_sufficiency_qualified"]
                ),
                "replication": replication,
                **row,
            }
        )

    v2_2_stage: list[dict[str, Any]] = []
    for stage in range(3):
        row = incremental_source_predictability_stage(
            discovery,
            target,
            stage,
            v2_2_config["conditional_model"],
        )
        v2_2_stage.append(row)
    v2_2_decision = classify_incremental_predictability_gate(
        pd.DataFrame(v2_2_stage), _v2_2_thresholds(v2_2_config)
    )
    decisions.append(
        _baseline_decision_row(
            "v2_2_incremental", v2_2_decision, scenario, replication
        )
    )

    v2_3_stage: list[dict[str, Any]] = []
    for stage in range(3):
        row = orthogonal_moment_stage(
            discovery,
            target,
            stage,
            v2_3_config["conditional_model"],
        )
        v2_3_stage.append(row)
    v2_3_decision = classify_orthogonal_moment_gate(
        pd.DataFrame(v2_3_stage), _v2_3_thresholds(v2_3_config)
    )
    decisions.append(
        _baseline_decision_row(
            "v2_3_orthogonal", v2_3_decision, scenario, replication
        )
    )

    baseline_scores = []
    for method, rows in (
        ("v2_2_incremental", v2_2_stage),
        ("v2_3_orthogonal", v2_3_stage),
    ):
        for row in rows:
            baseline_scores.append(
                {
                    "scenario": scenario["name"],
                    "scenario_class": scenario["scenario_class"],
                    "replication": replication,
                    "method": method,
                    **row,
                }
            )

    decisions.append(
        {
            "scenario": scenario["name"],
            "scenario_class": scenario["scenario_class"],
            "expected_measurement_shift": bool(scenario["expected_measurement_shift"]),
            "expected_branch": scenario["expected_branch"],
            "expected_state": scenario["expected_state"],
            "history_sufficiency_design_qualified": bool(
                scenario["history_sufficiency_qualified"]
            ),
            "replication": replication,
            "method": "oracle_structural_label",
            "empirical_compatibility_state": scenario["expected_state"],
            "identification_qualified_state": scenario["expected_state"],
            "gate_state": scenario["expected_state"],
            "gate_reason": "known_dgp_structural_label",
            "source_action": "oracle_only",
        }
    )

    oracle_scores: list[dict[str, Any]] = []
    if scenario["scenario_class"] == "latent_sensitivity":
        oracle = evaluate_history_standardized_gate(
            discovery,
            target,
            model,
            _hs_thresholds(config),
            multiplier_draws,
            multiplier_seed + 700_001,
            True,
            extra_history_features=["U_hidden"],
        )
        oracle_decision = oracle["decisions"].set_index("method").loc["hs_omt"].to_dict()
        oracle_decision["method"] = "oracle_full_history_hs_omt"
        decisions.append(
            {
                "scenario": scenario["name"],
                "scenario_class": scenario["scenario_class"],
                "expected_measurement_shift": False,
                "expected_branch": "none_given_full_history",
                "expected_state": "PASS",
                "history_sufficiency_design_qualified": True,
                "replication": replication,
                **oracle_decision,
            }
        )
        oracle_frame = oracle["component_results"].merge(
            oracle["diagnostics"], on=["component", "channel"]
        )
        oracle_frame["method"] = oracle_frame["method"].replace(
            {"hs_omt": "oracle_full_history_hs_omt"}
        )
        oracle_scores = _annotate(
            oracle_frame.loc[oracle_frame["method"].eq("oracle_full_history_hs_omt")],
            scenario,
            replication,
        ).to_dict("records")

    return {
        "stage_scores": stage_scores + oracle_scores,
        "baseline_scores": baseline_scores,
        "decisions": decisions,
        "bootstrap": bootstrap,
    }


def summarize_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    return (
        decisions.groupby(
            [
                "method",
                "scenario",
                "scenario_class",
                "expected_measurement_shift",
                "expected_branch",
                "expected_state",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            pass_rate=("gate_state", lambda x: float(x.eq("PASS").mean())),
            uncertain_rate=("gate_state", lambda x: float(x.eq("UNCERTAIN").mean())),
            fail_rate=("gate_state", lambda x: float(x.eq("FAIL").mean())),
            empirical_pass_rate=(
                "empirical_compatibility_state",
                lambda x: float(x.eq("PASS").mean()),
            ),
            empirical_uncertain_rate=(
                "empirical_compatibility_state",
                lambda x: float(x.eq("UNCERTAIN").mean()),
            ),
            empirical_fail_rate=(
                "empirical_compatibility_state",
                lambda x: float(x.eq("FAIL").mean()),
            ),
            rate_branch_failure_rate=("rate_branch_failed", "mean"),
            value_branch_failure_rate=("value_branch_failed", "mean"),
            support_qualification_rate=("support_qualified", "mean"),
            mean_minimum_overlap=("minimum_target_history_overlap_fraction", "mean"),
            mean_minimum_weight_ess_fraction=(
                "minimum_source_weight_ess_fraction",
                "mean",
            ),
            mean_maximum_weighted_smd=("maximum_weighted_absolute_smd", "mean"),
            replications=("replication", "size"),
        )
    )


def build_integrity(
    stage_scores: pd.DataFrame,
    decisions: pd.DataFrame,
    bootstrap: pd.DataFrame,
    scenarios: list[dict[str, Any]],
    replications: int,
    design_matches_contract: bool,
) -> dict[str, Any]:
    primary_components = stage_scores[stage_scores["method"].eq("hs_omt")]
    primary_decisions = decisions[decisions["method"].eq("hs_omt")]
    expected_primary_decisions = len(scenarios) * replications
    expected_primary_components = expected_primary_decisions * 6
    numeric_columns = [
        "estimate",
        "standard_error",
        "max_adjusted_p_value",
        "target_history_overlap_fraction",
        "source_weight_ess_fraction",
        "source_probability_clip_fraction",
        "maximum_weighted_absolute_smd",
    ]
    numeric = primary_components[numeric_columns].to_numpy(dtype=float)
    temporal_violations = 0
    for row in primary_components.itertuples(index=False):
        features = set(str(row.history_features).split("|"))
        stage = int(row.state_time)
        forbidden = {"Y", "outcome_probability", f"A{stage}", f"R{stage}", f"M{stage}"}
        for future in range(stage + 1, 4):
            forbidden.update({f"A{future}", f"R{future}", f"M{future}", f"Lproxy{future}", f"Lage{future}"})
        temporal_violations += int(bool(features.intersection(forbidden)))
    integrity = {
        "design_matches_contract": design_matches_contract,
        "expected_primary_decision_rows": expected_primary_decisions,
        "observed_primary_decision_rows": len(primary_decisions),
        "expected_primary_component_rows": expected_primary_components,
        "observed_primary_component_rows": len(primary_components),
        "duplicate_primary_decision_keys": int(
            primary_decisions.duplicated(["scenario", "replication", "method"]).sum()
        ),
        "duplicate_primary_component_keys": int(
            primary_components.duplicated(
                ["scenario", "replication", "method", "component"]
            ).sum()
        ),
        "nonfinite_primary_outputs": int((~np.isfinite(numeric)).sum()),
        "source_model_nonconvergence": int(
            (~primary_components["source_models_converged"].astype(bool)).sum()
        ),
        "response_model_nonconvergence": int(
            (~primary_components["response_models_converged"].astype(bool)).sum()
        ),
        "history_only_violations": temporal_violations,
        "outcome_access_violations": int(
            primary_components["history_features"].fillna("").str.contains(
                r"(?:^|\|)(?:Y|outcome_probability)(?:$|\|)", regex=True
            ).sum()
        ),
        "bootstrap_rows": len(bootstrap),
        "patient_level_trajectories_persisted": False,
    }
    integrity["integrity_pass"] = bool(
        design_matches_contract
        and integrity["observed_primary_decision_rows"] == expected_primary_decisions
        and integrity["observed_primary_component_rows"] == expected_primary_components
        and integrity["duplicate_primary_decision_keys"] == 0
        and integrity["duplicate_primary_component_keys"] == 0
        and integrity["nonfinite_primary_outputs"] == 0
        and integrity["source_model_nonconvergence"] == 0
        and integrity["response_model_nonconvergence"] == 0
        and integrity["history_only_violations"] == 0
        and integrity["outcome_access_violations"] == 0
        and not integrity["patient_level_trajectories_persisted"]
    )
    return integrity


def build_gate(
    summary: pd.DataFrame,
    decisions: pd.DataFrame,
    integrity: dict[str, Any],
    config: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    primary_summary = summary[summary["method"].eq("hs_omt")].set_index("scenario")
    primary = decisions[decisions["method"].eq("hs_omt")]
    if mode == "smoke":
        return {
            "stage": "V3_Stage_4_source_qualification",
            "mode": mode,
            "scientific_interpretation_allowed": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "stage4_pilot_open": bool(integrity["integrity_pass"]),
            "stage4_formal_development_open": False,
            "whole_pipeline_inference_open": False,
            "clinical_effect_open": False,
            "external_validation_open": False,
            "policy_open": False,
        }

    gates = config["development_gates"]
    fail_rate = primary_summary["fail_rate"].to_dict()
    uncertain_rate = primary_summary["uncertain_rate"].to_dict()
    d3_checks = {
        "stable_specificity": fail_rate["s0_stable"]
        <= float(gates["maximum_stable_fail_rate"]),
        "case_mix_specificity": fail_rate["s1_pure_case_mix"]
        <= float(gates["maximum_case_mix_fail_rate"]),
        "treatment_policy_specificity": fail_rate["s2_treatment_policy"]
        <= float(gates["maximum_treatment_policy_fail_rate"]),
    }
    d4_checks = {
        "rate_moderate_power": fail_rate["s3_rate_moderate"]
        >= float(gates["minimum_moderate_shift_sensitivity"]),
        "rate_strong_power": fail_rate["s4_rate_strong"]
        >= float(gates["minimum_strong_shift_sensitivity"]),
        "value_moderate_power": fail_rate["s5_value_moderate"]
        >= float(gates["minimum_moderate_shift_sensitivity"]),
        "value_strong_power": fail_rate["s6_value_strong"]
        >= float(gates["minimum_strong_shift_sensitivity"]),
    }
    identifiable_shift = primary[
        primary["expected_measurement_shift"].astype(bool)
        & primary["history_sufficiency_design_qualified"].astype(bool)
    ]
    identifiable_null = primary[
        primary["scenario"].isin(
            ["s0_stable", "s1_pure_case_mix", "s2_treatment_policy"]
        )
    ]
    unsafe_continuation = float(identifiable_shift["gate_state"].eq("PASS").mean())
    false_stop = float(identifiable_null["gate_state"].eq("FAIL").mean())
    null_pass = float(identifiable_null["gate_state"].eq("PASS").mean())
    d8_checks = {
        "unsafe_continuation": unsafe_continuation
        <= float(gates["maximum_unsafe_continuation_rate"]),
        "false_stop": false_stop <= float(gates["maximum_false_stop_rate"]),
        "nontrivial_null_pass_rate": null_pass
        >= float(gates["minimum_identifiable_null_pass_rate"]),
        "partial_overlap_abstention": uncertain_rate["s9_partial_history_overlap"]
        >= float(gates["minimum_partial_overlap_uncertain_rate"]),
        "latent_identifiability_abstention": uncertain_rate[
            "s10_latent_residual_case_mix"
        ]
        >= float(gates["minimum_latent_sensitivity_uncertain_rate"]),
    }
    checks = {
        "integrity": bool(integrity["integrity_pass"]),
        **d3_checks,
        **d4_checks,
        **d8_checks,
    }
    stage_pass = all(checks.values())
    return {
        "stage": "V3_Stage_4_source_qualification",
        "mode": mode,
        "scientific_interpretation_allowed": True,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "d3_pass": all(d3_checks.values()),
        "d4_pass": all(d4_checks.values()),
        "d8_source_component_pass": all(d8_checks.values()),
        "stage4_pilot_pass": bool(stage_pass) if mode == "pilot" else False,
        "stage4_development_pass": bool(stage_pass) if mode == "formal" else False,
        "stage4_formal_development_open": bool(stage_pass) if mode == "pilot" else False,
        "whole_pipeline_inference_open": bool(stage_pass) if mode == "formal" else False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "checks": checks,
        "metrics": {
            "unsafe_continuation_rate": unsafe_continuation,
            "false_stop_rate": false_stop,
            "identifiable_null_pass_rate": null_pass,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage4_source_qualification_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "pilot", "formal"], default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    config_path = project_path(args.config)
    config = load_json(config_path)
    parent_v2_1 = load_json(config["parent_v2_1_config"])
    v2_2_config = load_json(config["parent_v2_2_config"])
    v2_3_config = load_json(config["parent_v2_3_config"])
    observation_parent = load_json(parent_v2_1["parent_observation_config"])
    dgp = load_json(parent_v2_1["known_graph_config"])
    operating = config["operating"]
    mode_fields = {
        "smoke": ("smoke_n_per_source", "smoke_replications", "smoke_multiplier_draws"),
        "pilot": ("pilot_n_per_source", "pilot_replications", "pilot_multiplier_draws"),
        "formal": ("formal_n_per_source", "formal_replications", "formal_multiplier_draws"),
    }
    n_field, replication_field, draw_field = mode_fields[args.mode]
    n = int(operating[n_field])
    replications = int(operating[replication_field])
    multiplier_draws = int(operating[draw_field])
    base_seed = int(config["seeds"][
        {"smoke": "smoke", "pilot": "pilot", "formal": "formal_development"}[args.mode]
    ])
    output_root = project_path(f"{config['output_directory']}/{args.mode}")
    output_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            scenario_index,
            scenario,
            replication,
            n,
            base_seed,
            multiplier_draws,
            config,
            parent_v2_1,
            v2_2_config,
            v2_3_config,
            observation_parent,
            dgp,
        )
        for scenario_index, scenario in enumerate(config["scenarios"])
        for replication in range(replications)
    ]
    if args.workers == 1:
        result_iterator = map(run_replication_task, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        result_iterator = executor.map(run_replication_task, tasks, chunksize=1)

    stage_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    completed = {scenario["name"]: 0 for scenario in config["scenarios"]}
    try:
        for result in result_iterator:
            stage_rows.extend(result["stage_scores"])
            baseline_rows.extend(result["baseline_scores"])
            decision_rows.extend(result["decisions"])
            bootstrap_rows.extend(result["bootstrap"])
            scenario_name = result["decisions"][0]["scenario"]
            completed[scenario_name] += 1
            if completed[scenario_name] == replications:
                print(
                    f"scenario={scenario_name} completed {replications}/{replications}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    stage_scores = pd.DataFrame(stage_rows).sort_values(
        ["scenario", "replication", "method", "state_time", "channel"]
    )
    baseline_scores = pd.DataFrame(baseline_rows).sort_values(
        ["scenario", "replication", "method", "state_time"]
    )
    decisions = pd.DataFrame(decision_rows).sort_values(
        ["scenario", "replication", "method"]
    )
    bootstrap = pd.DataFrame(bootstrap_rows).sort_values(
        ["scenario", "replication", "method"]
    )
    summary = summarize_decisions(decisions)
    integrity = build_integrity(
        stage_scores,
        decisions,
        bootstrap,
        config["scenarios"],
        replications,
        True,
    )
    gate = build_gate(summary, decisions, integrity, config, args.mode)

    outputs = {
        "v3_stage4_component_scores.csv": stage_scores,
        "v3_stage4_baseline_stage_scores.csv": baseline_scores,
        "v3_stage4_method_decisions.csv": decisions,
        "v3_stage4_decision_summary.csv": summary,
        "v3_stage4_multiplier_calibration.csv": bootstrap,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_root / filename, index=False)
    (output_root / "v3_stage4_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_root / "v3_stage4_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8"
    )

    source_paths = [
        config_path,
        project_path(config["contract"]),
        project_path(config["literature_addendum"]),
        project_path("scripts/run_v3_stage4_source_qualification.py"),
        project_path("src/qualification/v3_history_standardized_gate.py"),
        project_path("src/simulation/v3_source_qualification_dgp.py"),
        project_path("src/qualification/conditional_source_gate.py"),
        project_path("src/simulation/source_gate_operating_dgp.py"),
        project_path(config["parent_v2_1_config"]),
        project_path(config["parent_v2_2_config"]),
        project_path(config["parent_v2_3_config"]),
        project_path(parent_v2_1["parent_observation_config"]),
        project_path(parent_v2_1["known_graph_config"]),
    ]
    output_paths = [
        *(output_root / filename for filename in outputs),
        output_root / "v3_stage4_integrity.json",
        output_root / "v3_stage4_gate.json",
    ]
    completed_at = datetime.now(timezone.utc)
    manifest = {
        "stage": "V3_Stage_4_source_qualification",
        "mode": args.mode,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "workers": args.workers,
        "n_per_source": n,
        "replications_per_scenario": replications,
        "scenarios": len(config["scenarios"]),
        "multiplier_draws": multiplier_draws,
        "base_seed": base_seed,
        "python": sys.version.split()[0],
        "packages": {
            package: importlib.metadata.version(package)
            for package in ["numpy", "pandas", "scipy", "scikit-learn"]
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in source_paths
        },
        "output_sha256": {
            path.name: sha256_file(path) for path in output_paths
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
