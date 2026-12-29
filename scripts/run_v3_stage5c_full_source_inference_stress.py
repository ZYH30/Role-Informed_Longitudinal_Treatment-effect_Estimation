#!/usr/bin/env python3
"""Run frozen V3 Stage-5C full-source whole-pipeline inference stress."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_v3_stage5b_d7_development as stage5b  # noqa: E402
from scripts import run_v3_stage5b1_finite_v_development as stage5b1  # noqa: E402
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    environment_profile,
)


KEYS = stage5b.KEYS
EXPECTED_SOURCE_SCENARIOS = [
    "s0_stable",
    "s1_pure_case_mix",
    "s2_treatment_policy",
    "s3_rate_moderate",
    "s4_rate_strong",
    "s5_value_moderate",
    "s6_value_strong",
    "s7_combined",
    "s8_case_mix_measurement_moderate",
    "s9_partial_history_overlap",
    "s10_latent_residual_case_mix",
]


def resolved(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def manifest_hashes_match(manifest: dict[str, Any], field: str) -> bool:
    return all(
        resolved(relative).is_file()
        and stage5b.sha256(resolved(relative)) == expected
        for relative, expected in manifest[field].items()
    )


def seed_envelope(
    block: dict[str, Any], parent5b: dict[str, Any], scenario_count: int
) -> tuple[int, int]:
    stride = parent5b["seed_stride"]
    offsets = parent5b["seed_offsets"]
    lower = int(block["random_seed"])
    upper = (
        lower
        + 3 * int(stride["cell"])
        + (scenario_count - 1) * int(stride["source_scenario"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, offsets.values()))
        + 400000
    )
    return lower, upper


def disjoint(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[1] < second[0] or second[1] < first[0]


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent5b1: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_manifest: dict[str, Any],
    parent5b: dict[str, Any],
    stage4: dict[str, Any],
    truth_gate: dict[str, Any],
    truth_manifest: dict[str, Any],
) -> dict[str, bool]:
    block = config["blocks"][mode]
    reference_block = parent5b1["blocks"][
        "smoke" if mode == "smoke" else "development"
    ]
    frozen_block_fields = [
        "selection_n_per_source",
        "estimation_n_per_source",
        "delete_groups",
        "multiplier_draws",
    ]
    stage4_names = [str(row["name"]) for row in stage4["scenarios"]]
    stage4_states = {str(row["name"]): str(row["expected_state"]) for row in stage4["scenarios"]}
    coverage_members = [
        name for names in config["coverage_groups"].values() for name in names
    ]
    coverage_state_match = all(
        stage4_states[name] == state
        for state, names in config["coverage_groups"].items()
        for name in names
    )
    new_envelopes = {
        name: seed_envelope(value, parent5b, len(EXPECTED_SOURCE_SCENARIOS))
        for name, value in config["blocks"].items()
    }
    parent_envelopes = {
        name: seed_envelope(value, parent5b, len(parent5b1["source_scenarios"]))
        for name, value in parent5b1["blocks"].items()
    }
    checks = {
        "parent_core_d7_development_pass": bool(
            parent_gate["v3_d7_core_development_pass"]
        ),
        "parent_opened_stage5c": bool(parent_gate["stage5c_inference_stress_open"]),
        "parent_source_hashes_match": manifest_hashes_match(
            parent_manifest, "source_sha256"
        ),
        "parent_output_hashes_match": manifest_hashes_match(
            parent_manifest, "output_sha256"
        ),
        "truth_adequacy": bool(truth_gate["truth_adequacy_pass"]),
        "truth_source_hashes_match": manifest_hashes_match(
            truth_manifest, "source_sha256"
        ),
        "truth_output_hashes_match": manifest_hashes_match(
            truth_manifest, "output_sha256"
        ),
        "full_source_grid_exact": config["source_scenarios"]
        == stage4_names
        == EXPECTED_SOURCE_SCENARIOS,
        "coverage_partition_exact": sorted(coverage_members)
        == sorted(EXPECTED_SOURCE_SCENARIOS)
        and len(coverage_members) == len(set(coverage_members)),
        "coverage_states_match_stage4": coverage_state_match,
        "finite_v_method_frozen": config["finite_v_inference"]
        == parent5b1["finite_v_inference"],
        "block_scientific_fields_frozen": all(
            block[field] == reference_block[field] for field in frozen_block_fields
        ),
        "smoke_replications_frozen": int(config["blocks"]["smoke"]["replications"])
        == 1,
        "stress_replications_frozen": int(config["blocks"]["stress"]["replications"])
        == 30,
        "new_blocks_disjoint": disjoint(
            new_envelopes["smoke"], new_envelopes["stress"]
        ),
        "new_seeds_disjoint_from_parent": all(
            disjoint(new, parent)
            for new in new_envelopes.values()
            for parent in parent_envelopes.values()
        ),
        "derived_seed_uint32": max(value[1] for value in new_envelopes.values())
        <= 2**32 - 1,
        "workers": int(config["execution"]["workers"]) == 4,
        "output_inside_project": resolved(config["output_directory"]).is_relative_to(
            PROJECT_ROOT
        ),
        "v3_d7_full_closed": not bool(config["v3_d7_full_pass"]),
        "stage5d_closed_before_results": not bool(
            config["stage5d_q_inference_stress_open"]
        ),
        "integrated_confirmation_closed": not bool(
            config["integrated_confirmation_open"]
        ),
        "clinical_closed": not bool(config["clinical_effect_open"]),
        "external_closed": not bool(config["external_validation_open"]),
        "policy_closed": not bool(config["policy_open"]),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5C design validation failed: {failed}")
    return checks


def summarize_views(
    estimates: pd.DataFrame, selection: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    enriched = estimates.merge(
        selection[KEYS + ["source_expected_state"]],
        on=KEYS,
        validate="one_to_one",
    )
    return {
        "overall": stage5b.summarize_estimates(enriched, []),
        "effect": stage5b.summarize_estimates(enriched, ["cell_id"]),
        "source": stage5b.summarize_estimates(enriched, ["source_scenario"]),
        "expected_state": stage5b.summarize_estimates(
            enriched, ["source_expected_state"]
        ),
        "cell_source": stage5b.summarize_estimates(
            enriched, ["cell_id", "source_scenario"]
        ),
    }


def augment_source_integrity(
    integrity: dict[str, Any],
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    scenarios: list[dict[str, Any]],
    truth: pd.DataFrame,
) -> dict[str, Any]:
    scenario_map = {str(row["name"]): row for row in scenarios}
    profile_violations = 0
    expected_state_violations = 0
    for row in selection.itertuples(index=False):
        scenario = scenario_map[str(row.source_scenario)]
        source_profile = environment_profile(scenario, "discovery")
        target_profile = environment_profile(scenario, "test")
        profile_violations += int(
            not np.isclose(row.source_c_mean_parameter, source_profile["c_mean"])
            or not np.isclose(row.target_c_mean_parameter, target_profile["c_mean"])
            or not np.isclose(row.source_u_mean_parameter, source_profile["u_mean"])
            or not np.isclose(row.target_u_mean_parameter, target_profile["u_mean"])
            or not np.isclose(
                row.source_treatment_policy_fraction,
                source_profile["treatment_policy_fraction"],
            )
            or not np.isclose(
                row.target_treatment_policy_fraction,
                target_profile["treatment_policy_fraction"],
            )
            or not np.isclose(
                row.latent_state_loading, target_profile["latent_state_loading"]
            )
        )
        expected_state_violations += int(
            str(row.source_expected_state) != str(scenario["expected_state"])
        )
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    truth_violations = 0
    for row in estimates.itertuples(index=False):
        expected = truth_index.loc[(row.cell_id, row.source_scenario)]
        truth_violations += int(
            not np.isclose(row.truth, expected["truth"], rtol=0.0, atol=0.0)
            or str(row.truth_profile) != str(expected["truth_profile"])
        )
    latent = selection.loc[
        selection["source_scenario"].eq("s10_latent_residual_case_mix")
    ]
    integrity.update(
        {
            "environment_profile_violations": int(profile_violations),
            "target_truth_assignment_violations": int(truth_violations),
            "source_expected_state_violations": int(expected_state_violations),
            "truth_mc_se_nonfinite": int(
                (~np.isfinite(estimates["truth_mc_se"])).sum()
            ),
            "source_scenario_set_exact": set(selection["source_scenario"])
            == set(EXPECTED_SOURCE_SCENARIOS),
            "latent_history_veto_reason_violations": int(
                (~latent["source_gate_reason"].str.contains(
                    "observed_history_sufficiency_not_identified", regex=False
                )).sum()
            ),
            "latent_source_borrowing_violations": int(
                latent["final_source_borrowing"].astype(bool).sum()
            ),
        }
    )
    integrity["integrity_pass"] = bool(
        integrity["integrity_pass"]
        and profile_violations == 0
        and truth_violations == 0
        and expected_state_violations == 0
        and integrity["truth_mc_se_nonfinite"] == 0
        and integrity["source_scenario_set_exact"]
        and integrity["latent_history_veto_reason_violations"] == 0
        and integrity["latent_source_borrowing_violations"] == 0
    )
    return integrity


def _scenario_rate(
    selection: pd.DataFrame, scenarios: list[str], state: str
) -> float:
    selected = selection.loc[selection["source_scenario"].isin(scenarios)]
    if selected.empty:
        raise AssertionError(f"empty source-action group: {scenarios}")
    return float(selected["source_gate_state"].eq(state).mean())


def _minimum_scenario_rate(
    selection: pd.DataFrame, scenarios: list[str], state: str
) -> float:
    return float(
        min(
            _scenario_rate(selection, [scenario], state)
            for scenario in scenarios
        )
    )


def build_gate(
    mode: str,
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    primary: dict[str, pd.DataFrame],
    normal: dict[str, pd.DataFrame],
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    groups = config["source_action_groups"]
    identified = groups["identifiable_null"]
    moderate = groups["moderate_shift"]
    strong = groups["strong_shift"]
    measurement = moderate + strong
    source_summary = primary["source"]
    source_bias_to_se = (
        source_summary["bias"].abs() / source_summary["mean_refit_se"]
    )
    role_by_source = selection.groupby("source_scenario")[
        "role_core_complete"
    ].mean()
    metrics = {
        "overall_finite_v_coverage": float(
            primary["overall"].iloc[0]["refit_coverage_95"]
        ),
        "overall_normal_coverage": float(
            normal["overall"].iloc[0]["refit_coverage_95"]
        ),
        "minimum_effect_coverage": float(
            primary["effect"]["refit_coverage_95"].min()
        ),
        "maximum_effect_coverage": float(
            primary["effect"]["refit_coverage_95"].max()
        ),
        "minimum_expected_state_coverage": float(
            primary["expected_state"]["refit_coverage_95"].min()
        ),
        "maximum_expected_state_coverage": float(
            primary["expected_state"]["refit_coverage_95"].max()
        ),
        "minimum_source_coverage": float(source_summary["refit_coverage_95"].min()),
        "maximum_source_coverage": float(source_summary["refit_coverage_95"].max()),
        "minimum_cell_source_coverage": float(
            primary["cell_source"]["refit_coverage_95"].min()
        ),
        "minimum_primary_marginal_sd_se_ratio": float(
            pd.concat(
                [
                    primary["effect"]["empirical_sd_to_mean_refit_se"],
                    primary["expected_state"]["empirical_sd_to_mean_refit_se"],
                ],
                ignore_index=True,
            ).min()
        ),
        "maximum_primary_marginal_sd_se_ratio": float(
            pd.concat(
                [
                    primary["effect"]["empirical_sd_to_mean_refit_se"],
                    primary["expected_state"]["empirical_sd_to_mean_refit_se"],
                ],
                ignore_index=True,
            ).max()
        ),
        "minimum_source_sd_se_ratio": float(
            source_summary["empirical_sd_to_mean_refit_se"].min()
        ),
        "maximum_source_sd_se_ratio": float(
            source_summary["empirical_sd_to_mean_refit_se"].max()
        ),
        "maximum_source_absolute_bias_to_mean_se": float(
            source_bias_to_se.max()
        ),
        "mean_refit_to_naive_se_ratio": float(
            estimates["refit_se"].mean() / estimates["naive_se"].mean()
        ),
        "overall_role_core_complete_rate": float(
            selection["role_core_complete"].mean()
        ),
        "minimum_source_role_core_complete_rate": float(role_by_source.min()),
        "identifiable_null_pass_rate": _scenario_rate(
            selection, identified, "PASS"
        ),
        "identifiable_null_false_stop_rate": _scenario_rate(
            selection, identified, "FAIL"
        ),
        "stable_fail_rate": _scenario_rate(selection, [identified[0]], "FAIL"),
        "case_mix_fail_rate": _scenario_rate(selection, [identified[1]], "FAIL"),
        "treatment_policy_fail_rate": _scenario_rate(
            selection, [identified[2]], "FAIL"
        ),
        "minimum_moderate_shift_fail_rate": _minimum_scenario_rate(
            selection, moderate, "FAIL"
        ),
        "minimum_strong_shift_fail_rate": _minimum_scenario_rate(
            selection, strong, "FAIL"
        ),
        "measurement_shift_unsafe_pass_rate": _scenario_rate(
            selection, measurement, "PASS"
        ),
        "partial_overlap_uncertain_rate": _scenario_rate(
            selection, groups["partial_overlap"], "UNCERTAIN"
        ),
        "partial_overlap_unsafe_pass_rate": _scenario_rate(
            selection, groups["partial_overlap"], "PASS"
        ),
        "latent_sensitivity_uncertain_rate": _scenario_rate(
            selection, groups["latent_sensitivity"], "UNCERTAIN"
        ),
        "latent_sensitivity_borrowing_rate": float(
            selection.loc[
                selection["source_scenario"].isin(groups["latent_sensitivity"]),
                "final_source_borrowing",
            ].mean()
        ),
        "minimum_finite_v_effective_df": float(
            estimates["finite_v_effective_df"].min()
        ),
        "maximum_finite_v_effective_df": float(
            estimates["finite_v_effective_df"].max()
        ),
        "mean_finite_v_to_normal_width_ratio": float(
            estimates["finite_v_to_normal_width_ratio"].mean()
        ),
        "maximum_finite_v_to_normal_width_ratio": float(
            estimates["finite_v_to_normal_width_ratio"].max()
        ),
    }
    base = {
        "stage": "V3_Stage_5C_Full_Source_Inference_Stress",
        "mode": mode,
        "primary_interval": "hs_2dgr_finite_v",
        "comparator_interval": "hs_2dgr_normal",
        "metrics": metrics,
        "integrity_pass": bool(integrity["integrity_pass"]),
        "v3_d7_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    if mode == "smoke":
        return {
            **base,
            "scientific_interpretation_allowed": False,
            "smoke_pass": bool(integrity["integrity_pass"]),
            "stress_execution_open": bool(integrity["integrity_pass"]),
            "stage5c_full_source_stress_pass": False,
            "stage5d_q_inference_stress_open": False,
        }

    gates = config["stress_gates"]
    lower = float(gates["coverage_lower"])
    upper = float(gates["coverage_upper"])
    checks = {
        "integrity": bool(integrity["integrity_pass"]),
        "overall_coverage": lower
        <= metrics["overall_finite_v_coverage"]
        <= upper,
        "effect_marginal_coverage": bool(
            primary["effect"]["refit_coverage_95"]
            .between(lower, upper, inclusive="both")
            .all()
        ),
        "expected_state_marginal_coverage": bool(
            primary["expected_state"]["refit_coverage_95"]
            .between(lower, upper, inclusive="both")
            .all()
        ),
        "source_coverage_guardrail": bool(
            source_summary["refit_coverage_95"]
            .between(
                float(gates["minimum_source_coverage_guardrail"]),
                float(gates["maximum_source_coverage_guardrail"]),
                inclusive="both",
            )
            .all()
        ),
        "cell_source_catastrophic_guardrail": metrics[
            "minimum_cell_source_coverage"
        ]
        >= float(gates["minimum_cell_source_coverage"]),
        "primary_marginal_sd_se_lower": metrics[
            "minimum_primary_marginal_sd_se_ratio"
        ]
        >= float(gates["minimum_primary_marginal_sd_to_se_ratio"]),
        "primary_marginal_sd_se_upper": metrics[
            "maximum_primary_marginal_sd_se_ratio"
        ]
        <= float(gates["maximum_primary_marginal_sd_to_se_ratio"]),
        "source_sd_se_guardrail": metrics["minimum_source_sd_se_ratio"]
        >= float(gates["minimum_source_sd_to_se_ratio"])
        and metrics["maximum_source_sd_se_ratio"]
        <= float(gates["maximum_source_sd_to_se_ratio"]),
        "source_bias_guardrail": metrics[
            "maximum_source_absolute_bias_to_mean_se"
        ]
        <= float(gates["maximum_source_absolute_bias_to_mean_se"]),
        "se_inflation_mechanism": metrics["mean_refit_to_naive_se_ratio"]
        >= float(gates["minimum_mean_se_ratio_vs_naive"]),
        "role_core": metrics["overall_role_core_complete_rate"]
        >= float(gates["minimum_role_core_complete_rate"])
        and metrics["minimum_source_role_core_complete_rate"]
        >= float(gates["minimum_role_core_complete_rate"]),
        "identifiable_null_action": metrics["identifiable_null_pass_rate"]
        >= float(gates["minimum_identifiable_null_pass_rate"])
        and metrics["identifiable_null_false_stop_rate"]
        <= float(gates["maximum_identifiable_null_false_stop_rate"]),
        "individual_null_false_stop": metrics["stable_fail_rate"]
        <= float(gates["maximum_stable_fail_rate"])
        and metrics["case_mix_fail_rate"]
        <= float(gates["maximum_case_mix_fail_rate"])
        and metrics["treatment_policy_fail_rate"]
        <= float(gates["maximum_treatment_policy_fail_rate"]),
        "moderate_shift_action": metrics["minimum_moderate_shift_fail_rate"]
        >= float(gates["minimum_each_moderate_shift_fail_rate"]),
        "strong_shift_action": metrics["minimum_strong_shift_fail_rate"]
        >= float(gates["minimum_each_strong_shift_fail_rate"]),
        "unsafe_continuation": metrics["measurement_shift_unsafe_pass_rate"]
        <= float(gates["maximum_measurement_shift_unsafe_pass_rate"]),
        "partial_overlap_action": metrics["partial_overlap_uncertain_rate"]
        >= float(gates["minimum_partial_overlap_uncertain_rate"])
        and metrics["partial_overlap_unsafe_pass_rate"]
        <= float(gates["maximum_partial_overlap_unsafe_pass_rate"]),
        "latent_sensitivity_action": metrics[
            "latent_sensitivity_uncertain_rate"
        ]
        >= float(gates["minimum_latent_sensitivity_uncertain_rate"])
        and metrics["latent_sensitivity_borrowing_rate"]
        <= float(gates["maximum_latent_sensitivity_borrowing_rate"]),
        "finite_v_integrity": bool(integrity["finite_v_integrity_pass"]),
        "finite_v_width_bound": bool(integrity["development_width_bound_pass"]),
    }
    passed = bool(all(checks.values()))
    return {
        **base,
        "scientific_interpretation_allowed": True,
        "checks": checks,
        "stage5c_full_source_stress_pass": passed,
        "stage5d_q_inference_stress_open": passed,
    }


def export_summary(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    output = frame.copy()
    output.insert(0, "interval_method", interval)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/v3_stage5c_full_source_inference_stress_v1.json",
    )
    parser.add_argument("--mode", choices=["smoke", "stress"], default="smoke")
    args = parser.parse_args()
    started = time.time()

    config = stage5b.load_unique_json(args.config)
    parent5b1 = stage5b.load_unique_json(config["parent_stage5b1_config"])
    parent_gate = stage5b.load_unique_json(config["parent_stage5b1_gate"])
    parent_manifest = stage5b.load_unique_json(config["parent_stage5b1_manifest"])
    parent5b = stage5b.load_unique_json(parent5b1["parent_stage5b_config"])
    stage2 = stage5b.load_unique_json(parent5b["stage2_config"])
    stage1 = stage5b.load_unique_json(parent5b["stage1_config"])
    role_config = stage5b.load_unique_json(parent5b["role_threshold_config"])
    base_dgp = stage5b.load_unique_json(parent5b["base_dgp_config"])
    stage4 = stage5b.load_unique_json(parent5b["stage4_config"])
    stage4b = stage5b.load_unique_json(parent5b["stage4b_config"])
    parent_source = stage5b.load_unique_json(stage4["parent_v2_1_config"])
    observation_parent = stage5b.load_unique_json(
        parent_source["parent_observation_config"]
    )
    truth_dir = resolved(config["output_directory"]) / "truth"
    truth_gate = stage5b.load_unique_json(truth_dir / "v3_stage5c_truth_gate.json")
    truth_manifest = stage5b.load_unique_json(truth_dir / "run_manifest.json")
    design_checks = validate_design(
        config,
        args.mode,
        parent5b1,
        parent_gate,
        parent_manifest,
        parent5b,
        stage4,
        truth_gate,
        truth_manifest,
    )

    oracle_roles = pd.read_csv(resolved(parent5b["oracle_roles_path"]))
    truth_all = pd.read_csv(resolved(config["truth_path"]))
    truth = truth_all.loc[
        truth_all["target"].eq(config["finite_v_inference"]["target"])
    ].copy()
    expected_truth_rows = 4 * len(EXPECTED_SOURCE_SCENARIOS)
    if len(truth) != expected_truth_rows or truth.duplicated(
        ["cell_id", "source_scenario"]
    ).any():
        raise AssertionError("Stage-5C truth must contain 44 unique contrasts")
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    scenarios = [stage5b._scenario(stage4, name) for name in config["source_scenarios"]]
    block = config["blocks"][args.mode]
    parent_tasks = [
        (
            parent5b,
            block,
            stage2,
            stage1,
            role_config,
            oracle_roles.to_dict("records"),
            base_dgp,
            stage4,
            stage4b,
            parent_source,
            observation_parent,
            cell,
            cell_index,
            scenario,
            scenario_index,
            replication,
            truth_index.loc[
                (str(cell["cell_id"]), str(scenario["name"]))
            ].to_dict(),
        )
        for cell_index, cell in enumerate(stage2["cells"])
        for scenario_index, scenario in enumerate(scenarios)
        for replication in range(int(block["replications"]))
    ]
    tasks = [
        (payload, float(config["finite_v_inference"]["alpha"]))
        for payload in parent_tasks
    ]
    print(
        f"stage5c mode={args.mode} tasks={len(tasks)} "
        f"n={block['estimation_n_per_source']} groups={block['delete_groups']} "
        f"workers={config['execution']['workers']}",
        flush=True,
    )

    collected: dict[str, list[dict[str, Any]]] = {}
    completed = 0
    with ProcessPoolExecutor(
        max_workers=int(config["execution"]["workers"])
    ) as executor:
        futures = [executor.submit(stage5b1.run_replication, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            for name, rows in result.items():
                collected.setdefault(name, []).extend(rows)
            completed += 1
            if completed % max(1, len(tasks) // 20) == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}", flush=True)

    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_map = {
        "estimates": KEYS,
        "selection": KEYS,
        "source_decisions": KEYS,
        "source_components": KEYS + ["component"],
        "role_assignments": KEYS + ["decision_time", "variable"],
        "nonlinear_diagnostics": KEYS
        + ["decision_time", "fold", "variable", "channel"],
        "nuisance_diagnostics": KEYS + ["method", "fold"],
        "refits": KEYS + ["deleted_source", "deleted_group"],
        "fit_diagnostics": KEYS + ["fold"],
        "integrity": KEYS,
    }
    for name, columns in sort_map.items():
        frames[name] = frames[name].sort_values(columns).reset_index(drop=True)

    primary_estimates = stage5b1.primary_view(frames["estimates"])
    primary_summaries = summarize_views(primary_estimates, frames["selection"])
    normal_summaries = summarize_views(frames["estimates"], frames["selection"])
    selection_summary = stage5b.summarize_selection(frames["selection"])
    integrity = stage5b.build_integrity(
        frames,
        len(tasks),
        int(block["delete_groups"]),
        design_checks,
    )
    integrity = augment_source_integrity(
        integrity,
        frames["estimates"],
        frames["selection"],
        scenarios,
        truth,
    )
    integrity = stage5b1.augment_finite_v_integrity(
        integrity,
        frames["estimates"],
        frames["selection"],
        int(block["delete_groups"]),
        "development" if args.mode == "stress" else "smoke",
        config,
    )
    gate = build_gate(
        args.mode,
        frames["estimates"],
        frames["selection"],
        primary_summaries,
        normal_summaries,
        integrity,
        config,
    )

    output_dir = resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    output_frames = {
        "v3_stage5c_estimates.csv": frames["estimates"],
        "v3_stage5c_selection.csv": frames["selection"],
        "v3_stage5c_source_decisions.csv": frames["source_decisions"],
        "v3_stage5c_source_components.csv": frames["source_components"],
        "v3_stage5c_role_assignments.csv": frames["role_assignments"],
        "v3_stage5c_nonlinear_diagnostics.csv": frames["nonlinear_diagnostics"],
        "v3_stage5c_nuisance_diagnostics.csv": frames["nuisance_diagnostics"],
        "v3_stage5c_refits.csv": frames["refits"],
        "v3_stage5c_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage5c_integrity_by_replication.csv": frames["integrity"],
        "v3_stage5c_selection_summary.csv": selection_summary,
    }
    for label, summaries in [
        ("finite_v", primary_summaries),
        ("normal", normal_summaries),
    ]:
        method = "hs_2dgr_finite_v" if label == "finite_v" else "hs_2dgr_normal"
        for level, frame in summaries.items():
            output_frames[f"v3_stage5c_{label}_performance_{level}.csv"] = export_summary(
                frame, method
            )
    for filename, frame in output_frames.items():
        frame.to_csv(output_dir / filename, index=False)
    integrity_path = output_dir / "v3_stage5c_integrity.json"
    gate_path = output_dir / "v3_stage5c_gate.json"
    integrity_path.write_text(json.dumps(integrity, indent=2) + "\n")
    gate_path.write_text(json.dumps(gate, indent=2) + "\n")

    source_paths = {
        resolved(args.config),
        resolved(config["contract"]),
        Path(__file__).resolve(),
        PROJECT_ROOT / "scripts/build_v3_stage5c_full_source_truth.py",
        resolved(config["parent_stage5b1_config"]),
        resolved(config["parent_stage5b1_gate"]),
        resolved(config["parent_stage5b1_manifest"]),
        resolved(parent5b1["parent_stage5b_config"]),
        resolved(config["truth_path"]),
        truth_dir / "v3_stage5c_truth_gate.json",
        truth_dir / "run_manifest.json",
    }
    source_paths.update(resolved(path) for path in parent_manifest["source_sha256"])
    source_paths.update(resolved(path) for path in truth_manifest["source_sha256"])
    output_paths = [
        *(output_dir / name for name in output_frames),
        integrity_path,
        gate_path,
    ]
    manifest = {
        "stage": "V3_Stage_5C_Full_Source_Inference_Stress",
        "mode": args.mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "tasks": len(tasks),
        "workers": int(config["execution"]["workers"]),
        "thread_environment": {
            name: os.environ.get(name)
            for name in config["execution"]["thread_environment"]
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "patient_level_trajectories_persisted": False,
        "gate": gate,
        "parent_manifest_source_hashes_match": True,
        "parent_manifest_output_hashes_match": True,
        "truth_manifest_source_hashes_match": True,
        "truth_manifest_output_hashes_match": True,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): stage5b.sha256(path)
            for path in sorted(source_paths)
        },
        "output_sha256": {
            str(path.relative_to(PROJECT_ROOT)): stage5b.sha256(path)
            for path in output_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(gate, indent=2), flush=True)
    print(f"elapsed_seconds={time.time() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()
