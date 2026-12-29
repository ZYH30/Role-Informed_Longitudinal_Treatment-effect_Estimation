#!/usr/bin/env python3
"""Run frozen Stage-5B.1 finite-V whole-pipeline D7 development."""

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
from scipy.stats import t
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_v3_stage5b_d7_development as stage5b  # noqa: E402
from src.estimation.v3_finite_v_refit_inference import (  # noqa: E402
    NORMAL_975,
    finite_v_refit_interval,
    satterthwaite_degrees_of_freedom,
)


KEYS = stage5b.KEYS
EXPECTED_SOURCE_SCENARIOS = stage5b.EXPECTED_SOURCE_SCENARIOS
UINT32_MAX = 2**32 - 1


def _resolved(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def _manifest_hashes_match(manifest: dict[str, Any], field: str) -> bool:
    return all(
        _resolved(relative).is_file()
        and stage5b.sha256(_resolved(relative)) == expected
        for relative, expected in manifest[field].items()
    )


def _seed_envelope(
    block: dict[str, Any], parent_config: dict[str, Any]
) -> tuple[int, int]:
    stride = parent_config["seed_stride"]
    offsets = parent_config["seed_offsets"]
    lower = int(block["random_seed"])
    upper = (
        lower
        + 3 * int(stride["cell"])
        + 3 * int(stride["source_scenario"])
        + (int(block["replications"]) - 1) * int(stride["replication"])
        + max(map(int, offsets.values()))
        + 400000
    )
    return lower, upper


def _disjoint(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[1] < second[0] or second[1] < first[0]


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_config: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_manifest: dict[str, Any],
    truth_gate: dict[str, Any],
) -> dict[str, bool]:
    """Verify the one-change contract before any new trajectory is generated."""
    block = config["blocks"][mode]
    parent_block = parent_config["blocks"][mode]
    frozen_block_fields = [
        "selection_n_per_source",
        "estimation_n_per_source",
        "replications",
        "delete_groups",
        "multiplier_draws",
    ]
    failed_parent_checks = sorted(
        name for name, passed in parent_gate["checks"].items() if not bool(passed)
    )
    finite = config["finite_v_inference"]
    new_envelopes = {
        name: _seed_envelope(value, parent_config)
        for name, value in config["blocks"].items()
    }
    parent_envelopes = {
        name: _seed_envelope(value, parent_config)
        for name, value in parent_config["blocks"].items()
    }
    maximum_development_ratio = (
        float(t.ppf(0.975, config["blocks"]["development"]["delete_groups"] - 1))
        / NORMAL_975
    )
    checks = {
        "parent_stage5b_failed": not bool(parent_gate["v3_d7_core_development_pass"]),
        "parent_failure_isolated_to_source_marginal": failed_parent_checks
        == ["source_marginal_coverage"],
        "parent_source_hashes_match": _manifest_hashes_match(
            parent_manifest, "source_sha256"
        ),
        "parent_output_hashes_match": _manifest_hashes_match(
            parent_manifest, "output_sha256"
        ),
        "truth_adequacy": bool(truth_gate["truth_adequacy_pass"]),
        "truth_reused_exactly": config["truth_path"] == parent_config["truth_path"],
        "source_scenarios_frozen": config["source_scenarios"]
        == parent_config["source_scenarios"]
        == EXPECTED_SOURCE_SCENARIOS,
        "block_nonseed_fields_frozen": all(
            block[name] == parent_block[name] for name in frozen_block_fields
        ),
        "target_frozen": finite["target"] == parent_config["inference"]["target"],
        "normal_comparator_frozen": np.isclose(
            float(finite["normal_critical_value"]),
            float(parent_config["inference"]["normal_critical_value"]),
            rtol=0.0,
            atol=0.0,
        ),
        "point_center_unchanged": finite["center"]
        == "unchanged_full_sample_estimate",
        "variance_unchanged": finite["variance"]
        == "unchanged_target_plus_source_delete_group_variance",
        "target_rule_frozen": finite["target_only_rule"]
        == "student_t_target_groups_minus_one",
        "borrowed_rule_frozen": finite["borrowed_rule"]
        == "student_t_welch_satterthwaite_two_positive_variance_components",
        "alpha_frozen": np.isclose(float(finite["alpha"]), 0.05),
        "development_width_bound_valid": maximum_development_ratio
        <= float(finite["maximum_width_ratio_vs_normal"]),
        "new_smoke_development_seeds_disjoint": _disjoint(
            new_envelopes["smoke"], new_envelopes["development"]
        ),
        "new_seeds_disjoint_from_parent": all(
            _disjoint(new_envelope, parent_envelope)
            for new_envelope in new_envelopes.values()
            for parent_envelope in parent_envelopes.values()
        ),
        "derived_seed_uint32": max(new_envelopes.values(), key=lambda x: x[1])[1]
        <= UINT32_MAX,
        "workers": int(config["execution"]["workers"]) == 4,
        "clinical_closed": not bool(config["clinical_effect_open"]),
        "external_closed": not bool(config["external_validation_open"]),
        "policy_closed": not bool(config["policy_open"]),
        "integrated_confirmation_closed": not bool(
            config["integrated_confirmation_open"]
        ),
        "stage5c_closed_before_result": not bool(
            config["stage5c_inference_stress_open"]
        ),
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(passed) for name, passed in checks.items()}
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Stage-5B.1 design validation failed: {failed}")
    return checks


def _augment_replication(
    payload: tuple[tuple[Any, ...], float]
) -> dict[str, list[dict[str, Any]]]:
    parent_payload, alpha = payload
    result = stage5b._run_replication_inner(parent_payload)
    estimate = result["estimates"][0]
    finite = finite_v_refit_interval(estimate, alpha)
    truth = float(estimate["truth"])
    finite["finite_v_coverage_95"] = bool(
        float(finite["finite_v_ci_lower"])
        <= truth
        <= float(finite["finite_v_ci_upper"])
    )
    estimate.update(finite)
    integrity = result["integrity"][0]
    integrity.update(
        {
            "finite_v_effective_df": float(finite["finite_v_effective_df"]),
            "finite_v_critical_value": float(finite["finite_v_critical_value"]),
            "finite_v_interval_finite": bool(
                np.isfinite(
                    [
                        finite["finite_v_effective_df"],
                        finite["finite_v_critical_value"],
                        finite["finite_v_ci_lower"],
                        finite["finite_v_ci_upper"],
                    ]
                ).all()
            ),
        }
    )
    return result


def run_replication(
    payload: tuple[tuple[Any, ...], float]
) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _augment_replication(payload)


def primary_view(estimates: pd.DataFrame) -> pd.DataFrame:
    """Expose finite-V fields through the frozen Stage-5B summary interface."""
    output = estimates.copy()
    output["refit_ci_lower"] = output["finite_v_ci_lower"]
    output["refit_ci_upper"] = output["finite_v_ci_upper"]
    output["refit_coverage_95"] = output["finite_v_coverage_95"]
    return output


def augment_finite_v_integrity(
    integrity: dict[str, Any],
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    groups: int,
    mode: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    aligned = estimates.merge(
        selection[KEYS + ["final_source_borrowing"]],
        on=KEYS,
        validate="one_to_one",
    )
    borrowed = aligned["final_source_borrowing"].astype(bool).to_numpy()
    expected_df = np.asarray(
        [
            satterthwaite_degrees_of_freedom(
                row.target_delete_group_variance,
                row.source_delete_group_variance,
                row.target_delete_groups,
                row.source_delete_groups,
            )
            for row in aligned.itertuples(index=False)
        ],
        dtype=float,
    )
    variance_identity = np.abs(
        aligned["refit_variance"]
        - aligned["target_delete_group_variance"]
        - aligned["source_delete_group_variance"]
    )
    se_identity = np.abs(
        np.square(aligned["refit_se"]) - aligned["refit_variance"]
    )
    width_ratio = (
        (aligned["finite_v_ci_upper"] - aligned["finite_v_ci_lower"])
        / (aligned["refit_ci_upper"] - aligned["refit_ci_lower"])
    )
    finite_columns = [
        "finite_v_estimate",
        "finite_v_refit_se",
        "finite_v_effective_df",
        "finite_v_critical_value",
        "finite_v_ci_lower",
        "finite_v_ci_upper",
        "finite_v_to_normal_width_ratio",
    ]
    integrity.update(
        {
            "finite_v_nonfinite_values": int(
                (~np.isfinite(aligned[finite_columns].to_numpy(dtype=float))).sum()
            ),
            "finite_v_point_identity_violations": int(
                (~np.isclose(aligned["finite_v_estimate"], aligned["estimate"])).sum()
            ),
            "finite_v_se_identity_violations": int(
                (~np.isclose(aligned["finite_v_refit_se"], aligned["refit_se"])).sum()
            ),
            "maximum_variance_component_identity_error": float(
                variance_identity.max()
            ),
            "maximum_se_variance_identity_error": float(se_identity.max()),
            "maximum_effective_df_formula_error": float(
                np.max(np.abs(aligned["finite_v_effective_df"] - expected_df))
            ),
            "target_group_count_violations": int(
                (aligned["target_delete_groups"] != int(groups)).sum()
            ),
            "source_group_count_violations": int(
                (
                    aligned["source_delete_groups"].to_numpy(dtype=int)
                    != np.where(borrowed, int(groups), 0)
                ).sum()
            ),
            "target_only_df_violations": int(
                (
                    ~np.isclose(
                        aligned.loc[~borrowed, "finite_v_effective_df"],
                        float(groups - 1),
                    )
                ).sum()
            ),
            "borrowed_df_bound_violations": int(
                (
                    (
                        aligned.loc[borrowed, "finite_v_effective_df"]
                        < float(groups - 1) - 1e-10
                    )
                    | (
                        aligned.loc[borrowed, "finite_v_effective_df"]
                        > float(2 * (groups - 1)) + 1e-10
                    )
                ).sum()
            ),
            "finite_v_critical_below_normal_violations": int(
                (aligned["finite_v_critical_value"] < NORMAL_975).sum()
            ),
            "maximum_finite_v_to_normal_width_ratio": float(width_ratio.max()),
            "maximum_recorded_width_ratio_error": float(
                np.max(
                    np.abs(
                        width_ratio
                        - aligned["finite_v_to_normal_width_ratio"].to_numpy(
                            dtype=float
                        )
                    )
                )
            ),
            "finite_v_coverage_reconstruction_violations": int(
                (
                    aligned["finite_v_coverage_95"].astype(bool)
                    != (
                        (aligned["finite_v_ci_lower"] <= aligned["truth"])
                        & (aligned["truth"] <= aligned["finite_v_ci_upper"])
                    )
                ).sum()
            ),
        }
    )
    development_width_ok = (
        mode != "development"
        or integrity["maximum_finite_v_to_normal_width_ratio"]
        <= float(
            config["finite_v_inference"]["maximum_width_ratio_vs_normal"]
        )
        + 1e-12
    )
    integrity["development_width_bound_pass"] = bool(development_width_ok)
    finite_pass = bool(
        integrity["finite_v_nonfinite_values"] == 0
        and integrity["finite_v_point_identity_violations"] == 0
        and integrity["finite_v_se_identity_violations"] == 0
        and integrity["maximum_variance_component_identity_error"] <= 1e-12
        and integrity["maximum_se_variance_identity_error"] <= 1e-12
        and integrity["maximum_effective_df_formula_error"] <= 1e-10
        and integrity["target_group_count_violations"] == 0
        and integrity["source_group_count_violations"] == 0
        and integrity["target_only_df_violations"] == 0
        and integrity["borrowed_df_bound_violations"] == 0
        and integrity["finite_v_critical_below_normal_violations"] == 0
        and integrity["maximum_recorded_width_ratio_error"] <= 1e-10
        and integrity["finite_v_coverage_reconstruction_violations"] == 0
        and integrity["development_width_bound_pass"]
    )
    integrity["finite_v_integrity_pass"] = finite_pass
    integrity["integrity_pass"] = bool(integrity["integrity_pass"] and finite_pass)
    return integrity


def build_gate(
    mode: str,
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    primary_summaries: dict[str, pd.DataFrame],
    normal_summaries: dict[str, pd.DataFrame],
    integrity: dict[str, Any],
    config: dict[str, Any],
    parent_config: dict[str, Any],
) -> dict[str, Any]:
    base = stage5b.build_gate(
        mode,
        primary_view(estimates),
        selection,
        primary_summaries["overall"],
        primary_summaries["effect"],
        primary_summaries["source"],
        primary_summaries["cell_source"],
        integrity,
        parent_config,
    )
    metrics = dict(base["metrics"])
    metrics.update(
        {
            "overall_finite_v_coverage": float(
                primary_summaries["overall"].iloc[0]["refit_coverage_95"]
            ),
            "overall_normal_refit_coverage": float(
                normal_summaries["overall"].iloc[0]["refit_coverage_95"]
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
    )
    common = {
        **base,
        "stage": "V3_Stage_5B1_Finite_V_Two_Sample_Refit_Development",
        "primary_interval": "hs_2dgr_finite_v",
        "comparator_interval": "hs_2dgr_normal",
        "metrics": metrics,
        "v3_d7_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    if mode == "smoke":
        return {
            **common,
            "scientific_interpretation_allowed": False,
            "smoke_pass": bool(integrity["integrity_pass"]),
            "development_execution_open": bool(integrity["integrity_pass"]),
            "v3_d7_core_development_pass": False,
            "stage5c_inference_stress_open": False,
        }
    checks = dict(base["checks"])
    checks.update(
        {
            "finite_v_integrity": bool(integrity["finite_v_integrity_pass"]),
            "finite_v_width_bound": bool(
                integrity["development_width_bound_pass"]
            ),
        }
    )
    passed = bool(all(checks.values()))
    return {
        **common,
        "scientific_interpretation_allowed": True,
        "checks": checks,
        "v3_d7_core_development_pass": passed,
        "stage5c_inference_stress_open": passed,
    }


def _export_summary(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    output = frame.copy()
    output.insert(0, "interval_method", interval)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/v3_stage5b1_finite_v_development_v1.json",
    )
    parser.add_argument("--mode", choices=["smoke", "development"], default="smoke")
    args = parser.parse_args()
    started = time.time()

    config = stage5b.load_unique_json(args.config)
    parent_config = stage5b.load_unique_json(config["parent_stage5b_config"])
    parent_gate = stage5b.load_unique_json(config["parent_stage5b_gate"])
    parent_manifest = stage5b.load_unique_json(config["parent_stage5b_manifest"])
    truth_gate_path = (
        _resolved(parent_config["output_directory"])
        / "truth/v3_stage5b_truth_gate.json"
    )
    truth_gate = stage5b.load_unique_json(truth_gate_path)
    design_checks = validate_design(
        config,
        args.mode,
        parent_config,
        parent_gate,
        parent_manifest,
        truth_gate,
    )

    stage5a = stage5b.load_unique_json(parent_config["stage5a_config"])
    stage2 = stage5b.load_unique_json(parent_config["stage2_config"])
    stage1 = stage5b.load_unique_json(parent_config["stage1_config"])
    role_config = stage5b.load_unique_json(parent_config["role_threshold_config"])
    base_dgp = stage5b.load_unique_json(parent_config["base_dgp_config"])
    stage4 = stage5b.load_unique_json(parent_config["stage4_config"])
    stage4b = stage5b.load_unique_json(parent_config["stage4b_config"])
    parent_source = stage5b.load_unique_json(stage4["parent_v2_1_config"])
    observation_parent = stage5b.load_unique_json(
        parent_source["parent_observation_config"]
    )
    oracle_roles = pd.read_csv(_resolved(parent_config["oracle_roles_path"]))
    truth_all = pd.read_csv(_resolved(config["truth_path"]))
    truth = truth_all.loc[
        truth_all["target"].eq(config["finite_v_inference"]["target"])
    ].copy()
    if len(truth) != 16 or truth.duplicated(["cell_id", "source_scenario"]).any():
        raise AssertionError("Stage-5B.1 truth must contain 16 unique contrasts")
    truth_index = truth.set_index(["cell_id", "source_scenario"])
    scenarios = [
        stage5b._scenario(stage4, name) for name in config["source_scenarios"]
    ]
    block = config["blocks"][args.mode]
    parent_tasks = [
        (
            parent_config,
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
        f"stage5b1 mode={args.mode} tasks={len(tasks)} "
        f"n={block['estimation_n_per_source']} groups={block['delete_groups']} "
        f"workers={config['execution']['workers']}",
        flush=True,
    )
    collected: dict[str, list[dict[str, Any]]] = {}
    completed = 0
    with ProcessPoolExecutor(
        max_workers=int(config["execution"]["workers"])
    ) as executor:
        futures = [executor.submit(run_replication, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            for name, rows in result.items():
                collected.setdefault(name, []).extend(rows)
            completed += 1
            if completed % max(1, len(tasks) // 16) == 0 or completed == len(tasks):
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

    primary = primary_view(frames["estimates"])
    primary_summaries = {
        "overall": stage5b.summarize_estimates(primary, []),
        "effect": stage5b.summarize_estimates(primary, ["cell_id"]),
        "source": stage5b.summarize_estimates(primary, ["source_scenario"]),
        "cell_source": stage5b.summarize_estimates(
            primary, ["cell_id", "source_scenario"]
        ),
    }
    normal_summaries = {
        "overall": stage5b.summarize_estimates(frames["estimates"], []),
        "effect": stage5b.summarize_estimates(
            frames["estimates"], ["cell_id"]
        ),
        "source": stage5b.summarize_estimates(
            frames["estimates"], ["source_scenario"]
        ),
        "cell_source": stage5b.summarize_estimates(
            frames["estimates"], ["cell_id", "source_scenario"]
        ),
    }
    selection_summary = stage5b.summarize_selection(frames["selection"])
    integrity = stage5b.build_integrity(
        frames,
        len(tasks),
        int(block["delete_groups"]),
        design_checks,
    )
    integrity = stage5b.augment_integrity(
        integrity,
        frames["estimates"],
        frames["selection"],
        scenarios,
        truth,
    )
    integrity = augment_finite_v_integrity(
        integrity,
        frames["estimates"],
        frames["selection"],
        int(block["delete_groups"]),
        args.mode,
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
        parent_config,
    )

    output_dir = _resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    output_frames = {
        "v3_stage5b1_estimates.csv": frames["estimates"],
        "v3_stage5b1_selection.csv": frames["selection"],
        "v3_stage5b1_source_decisions.csv": frames["source_decisions"],
        "v3_stage5b1_source_components.csv": frames["source_components"],
        "v3_stage5b1_role_assignments.csv": frames["role_assignments"],
        "v3_stage5b1_nonlinear_diagnostics.csv": frames[
            "nonlinear_diagnostics"
        ],
        "v3_stage5b1_nuisance_diagnostics.csv": frames[
            "nuisance_diagnostics"
        ],
        "v3_stage5b1_refits.csv": frames["refits"],
        "v3_stage5b1_fit_diagnostics.csv": frames["fit_diagnostics"],
        "v3_stage5b1_integrity_by_replication.csv": frames["integrity"],
        "v3_stage5b1_selection_summary.csv": selection_summary,
        "v3_stage5b1_finite_v_performance_overall.csv": _export_summary(
            primary_summaries["overall"], "hs_2dgr_finite_v"
        ),
        "v3_stage5b1_finite_v_performance_by_effect.csv": _export_summary(
            primary_summaries["effect"], "hs_2dgr_finite_v"
        ),
        "v3_stage5b1_finite_v_performance_by_source.csv": _export_summary(
            primary_summaries["source"], "hs_2dgr_finite_v"
        ),
        "v3_stage5b1_finite_v_performance_by_cell_source.csv": _export_summary(
            primary_summaries["cell_source"], "hs_2dgr_finite_v"
        ),
        "v3_stage5b1_normal_performance_overall.csv": _export_summary(
            normal_summaries["overall"], "hs_2dgr_normal"
        ),
        "v3_stage5b1_normal_performance_by_effect.csv": _export_summary(
            normal_summaries["effect"], "hs_2dgr_normal"
        ),
        "v3_stage5b1_normal_performance_by_source.csv": _export_summary(
            normal_summaries["source"], "hs_2dgr_normal"
        ),
        "v3_stage5b1_normal_performance_by_cell_source.csv": _export_summary(
            normal_summaries["cell_source"], "hs_2dgr_normal"
        ),
    }
    for filename, frame in output_frames.items():
        frame.to_csv(output_dir / filename, index=False)
    integrity_path = output_dir / "v3_stage5b1_integrity.json"
    gate_path = output_dir / "v3_stage5b1_gate.json"
    integrity_path.write_text(json.dumps(integrity, indent=2) + "\n")
    gate_path.write_text(json.dumps(gate, indent=2) + "\n")

    source_paths = {
        _resolved(args.config),
        PROJECT_ROOT / config["contract"],
        PROJECT_ROOT / config["literature_addendum"],
        PROJECT_ROOT / config["root_cause_analysis"],
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        _resolved(config["parent_stage5b_gate"]),
        _resolved(config["parent_stage5b_manifest"]),
        _resolved(config["truth_path"]),
        truth_gate_path,
    }
    source_paths.update(
        _resolved(relative) for relative in parent_manifest["source_sha256"]
    )
    output_paths = [
        *(output_dir / name for name in output_frames),
        integrity_path,
        gate_path,
    ]
    manifest = {
        "stage": "V3_Stage_5B1_Finite_V_Two_Sample_Refit_Development",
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
            for name in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "lightgbm",
            ]
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "patient_level_trajectories_persisted": False,
        "gate": gate,
        "parent_manifest_source_hashes_match": True,
        "parent_manifest_output_hashes_match": True,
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
