#!/usr/bin/env python3
"""Run frozen Stage-5D.6 formal HN-TEG sentinel coverage with checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, t
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from scripts import run_v3_stage5d4_hnteg_dual_sentinel as stage5d4  # noqa: E402
from scripts import run_v3_stage5d5_hnteg_inference_reachability as stage5d5  # noqa: E402


ENDPOINTS = stage5d5.ENDPOINTS
SHARED_ENDPOINT = stage5d5.SHARED_ENDPOINT
LATENT_ENDPOINT = stage5d5.LATENT_ENDPOINT
ANCHOR = stage5d5.ANCHOR
HISTORY = stage5d5.HISTORY
TARGET = stage5d5.TARGET
RESULT_NAMES = (
    "inference",
    "selectors",
    "selection_q_diagnostics",
    "behavior_diagnostics",
    "shift_diagnostics",
    "selection_stability",
    "full_q_diagnostics",
    "estimation_refits",
    "task_integrity",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_hashes_match(manifest: dict[str, Any], field: str) -> bool:
    return all(
        util.resolved(relative).is_file()
        and sha256(util.resolved(relative)) == expected
        for relative, expected in manifest[field].items()
    )


def seed_envelope(config: dict[str, Any], block: dict[str, Any]) -> tuple[int, int]:
    return stage5d5.seed_envelope(config, block)


def validate_design(
    config: dict[str, Any],
    mode: str,
    parent_config: dict[str, Any],
    parent_gate: dict[str, Any],
    parent_audit: dict[str, Any],
    parent_manifest: dict[str, Any],
    stage2: dict[str, Any],
    stage3: dict[str, Any],
    truth_shared: pd.DataFrame,
    truth_latent: pd.DataFrame,
) -> dict[str, bool]:
    blocks = config["blocks"]
    envelopes = {name: seed_envelope(config, block) for name, block in blocks.items()}
    parent_envelopes = {
        name: seed_envelope(parent_config, block)
        for name, block in parent_config["blocks"].items()
    }
    shared_truth = truth_shared.loc[
        truth_shared["structure"].eq(SHARED_ENDPOINT)
        & truth_shared["target"].eq(TARGET)
    ]
    latent_truth = truth_latent.loc[
        truth_latent["source_scenario"].eq(LATENT_ENDPOINT)
        & truth_latent["target"].eq(TARGET)
    ]
    false_gates = (
        "stage5d_structure_coverage_open",
        "stage5d_inference_open",
        "v3_d10_full_pass",
        "integrated_confirmation_open",
        "clinical_effect_open",
        "external_validation_open",
        "policy_open",
    )
    finite_ratio = float(t.ppf(0.975, int(blocks["formal"]["delete_groups"]) - 1)) / float(
        config["inference"]["normal_critical_value"]
    )
    checks = {
        "parent_reachability_pass": bool(parent_gate["reachability_pass"]),
        "parent_integrity_pass": bool(parent_gate["integrity_pass"]),
        "parent_audit_pass": bool(parent_audit["audit_pass"]),
        "parent_gate_agreement": bool(parent_audit["gate_agreement"]),
        "parent_source_hashes": _manifest_hashes_match(parent_manifest, "source_sha256"),
        "parent_output_hashes": _manifest_hashes_match(parent_manifest, "output_sha256"),
        "endpoints_frozen": config["endpoints"] == parent_config["endpoints"] == ENDPOINTS,
        "architectures_frozen": config["architectures"] == parent_config["architectures"] == [ANCHOR, HISTORY],
        "target_frozen": config["target"] == parent_config["target"] == TARGET,
        "factorized_frozen": config["factorized"] == parent_config["factorized"],
        "target_shift_frozen": config["target_shift"] == parent_config["target_shift"],
        "inference_core_frozen": all(
            config["inference"][name] == parent_config["inference"][name]
            for name in (
                "alpha",
                "normal_critical_value",
                "primary_method",
                "variance",
                "finite_v_rule",
                "center",
                "selection_conditioning",
            )
        ),
        "three_fold_crossfit": int(config["crossfit_folds"]) == 3,
        "four_cells": len(stage2["cells"]) == 4,
        "shared_structure_exists": sum(row["name"] == SHARED_ENDPOINT for row in stage3["structures"]) == 1,
        "truth_complete": len(shared_truth) == 4
        and len(latent_truth) == 4
        and not shared_truth.duplicated("base_cell_id").any()
        and not latent_truth.duplicated("cell_id").any(),
        "smoke_budget": int(blocks["smoke"]["selection_n"]) == 600
        and int(blocks["smoke"]["estimation_n"]) == 600
        and int(blocks["smoke"]["replications"]) == 1
        and int(blocks["smoke"]["delete_groups"]) == 4
        and bool(blocks["smoke"]["anchor_cell_only"]),
        "formal_budget": int(blocks["formal"]["selection_n"]) == 2000
        and int(blocks["formal"]["estimation_n"]) == 2000
        and int(blocks["formal"]["replications"]) == 30
        and int(blocks["formal"]["delete_groups"]) == 12
        and not bool(blocks["formal"]["anchor_cell_only"]),
        "task_budget": len(ENDPOINTS) * 4 * int(blocks["formal"]["replications"]) == 240,
        "new_blocks_disjoint": util.disjoint(envelopes["smoke"], envelopes["formal"]),
        "new_seeds_after_parent": all(
            util.disjoint(new, old) and new[0] > old[1]
            for new in envelopes.values()
            for old in parent_envelopes.values()
        ),
        "seeds_uint32": max(value[1] for value in envelopes.values()) <= 2**32 - 1,
        "finite_width_bound_reachable": finite_ratio
        <= float(config["inference"]["maximum_finite_v_to_normal_width_ratio"]),
        "checkpoint_enabled": bool(config["checkpointing"]["enabled"])
        and bool(config["checkpointing"]["atomic_per_task"])
        and bool(config["checkpointing"]["resume_requires_config_and_runner_hash_match"]),
        "checkpoint_inside_project": util.resolved(config["checkpointing"]["directory"]).is_relative_to(ROOT),
        "runtime_authorization_required": bool(config["formal_launch_requires_runtime_authorization"]),
        "long_run_threshold": int(config["execution"]["long_run_visible_5h_limit_threshold_percent"]) == 10,
        "wall_limit": int(config["execution"]["maximum_formal_wall_minutes"]) == 240,
        "workers": int(config["execution"]["workers"]) == 4,
        "downstream_closed": not any(bool(config[name]) for name in false_gates),
        "output_inside_project": util.resolved(config["output_directory"]).is_relative_to(ROOT),
        "mode_known": mode in blocks,
    }
    for variable, expected in config["execution"]["thread_environment"].items():
        checks[f"thread_{variable}"] = os.environ.get(variable) == str(expected)
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"Stage-5D.6 design validation failed: {failed}")
    return checks


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def task_identifier(endpoint_index: int, cell_index: int, replication: int) -> str:
    return f"e{endpoint_index:02d}_c{cell_index:02d}_r{replication:03d}"


def validate_checkpoint_result(result: dict[str, Any], groups: int) -> None:
    if set(result) != set(RESULT_NAMES):
        raise AssertionError("checkpoint result schema mismatch")
    expected = {
        "inference": 1,
        "selectors": 1,
        "selection_q_diagnostics": 6,
        "behavior_diagnostics": 9,
        "shift_diagnostics": 4,
        "selection_stability": int(groups),
        "full_q_diagnostics": 3,
        "estimation_refits": int(groups),
        "task_integrity": 1,
    }
    if any(len(result[name]) != count for name, count in expected.items()):
        raise AssertionError("checkpoint aggregate row counts mismatch")
    integrity = result["task_integrity"][0]
    if bool(integrity["patient_trajectory_written"]) or bool(integrity["hidden_u_written"]):
        raise AssertionError("checkpoint contains forbidden patient/oracle output")


def write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    task_elapsed_seconds: float,
    config_sha256: str,
    runner_sha256: str,
    groups: int,
) -> None:
    validate_checkpoint_result(result, groups)
    envelope = {
        "task_id": task_id,
        "config_sha256": config_sha256,
        "runner_sha256": runner_sha256,
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "task_elapsed_seconds": float(task_elapsed_seconds),
        "result": result,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(envelope, handle, sort_keys=True, default=_json_default)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    task_id: str,
    config_sha256: str,
    runner_sha256: str,
    groups: int,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "task_id": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_sha256,
        "runner": envelope.get("runner_sha256") == runner_sha256,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_u": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"checkpoint fingerprint/integrity mismatch {path}: {failed}")
    result = envelope["result"]
    validate_checkpoint_result(result, groups)
    return result, float(envelope["task_elapsed_seconds"])


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = stage5d5._run_replication_inner(payload)
    return task_id, result, float(time.time() - started)


def _clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return lower, upper


def _performance_row(group_type: str, group: str, frame: pd.DataFrame) -> dict[str, Any]:
    errors = frame["error"].to_numpy(dtype=float)
    successes = int(frame["finite_v_covered"].astype(bool).sum())
    lower, upper = _clopper_pearson(successes, len(frame))
    mean_se = float(frame["refit_se"].mean())
    error_sd = float(np.std(errors, ddof=1))
    return {
        "group_type": group_type,
        "group": group,
        "tasks": int(len(frame)),
        "finite_v_covered": successes,
        "finite_v_coverage": float(successes / len(frame)),
        "coverage_exact_lower": lower,
        "coverage_exact_upper": upper,
        "bias": float(np.mean(errors)),
        "absolute_bias": float(abs(np.mean(errors))),
        "error_sd": error_sd,
        "mean_refit_se": mean_se,
        "sd_to_se_ratio": float(error_sd / mean_se),
        "absolute_bias_to_mean_se": float(abs(np.mean(errors)) / mean_se),
        "mean_naive_se": float(frame["naive_se"].mean()),
        "mean_se_ratio_vs_naive": float(mean_se / frame["naive_se"].mean()),
        "normal_coverage": float(frame["refit_normal_covered"].astype(bool).mean()),
        "naive_coverage": float(frame["naive_covered"].astype(bool).mean()),
        "mean_finite_v_width": float(frame["finite_v_width"].mean()),
        "mean_normal_width": float(frame["refit_normal_width"].mean()),
        "history_selection_rate": float(frame["selected_architecture"].eq(HISTORY).mean()),
    }


def build_performance_margins(inference: pd.DataFrame) -> pd.DataFrame:
    rows = [_performance_row("overall", "overall", inference)]
    rows.extend(
        _performance_row("endpoint", str(endpoint), frame)
        for endpoint, frame in inference.groupby("endpoint", sort=True)
    )
    rows.extend(
        _performance_row("selected_architecture", str(architecture), frame)
        for architecture, frame in inference.groupby("selected_architecture", sort=True)
    )
    return pd.DataFrame(rows)


def build_cell_performance(inference: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                **_performance_row("endpoint_cell", f"{endpoint}__{cell_id}", frame),
                "endpoint": endpoint,
                "cell_id": cell_id,
                "truth": float(frame["truth"].iloc[0]),
                "mean_estimate": float(frame["estimate"].mean()),
            }
            for (endpoint, cell_id), frame in inference.groupby(["endpoint", "cell_id"], sort=True)
        ]
    )


def build_selector_summary(selectors: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "endpoint": endpoint,
                "tasks": int(len(frame)),
                "departure_rate": float(frame["departed_from_anchor"].astype(bool).mean()),
                "mean_selected_alpha": float(frame["selected_alpha"].mean()),
                "non_equivalence_pass_rate": float(frame["history_non_equivalence_pass"].astype(bool).mean()),
                "support_pass_rate": float(frame["weight_brake_pass"].astype(bool).mean()),
                "convergence_pass_rate": float(frame["convergence_brake_pass"].astype(bool).mean()),
                "mean_absolute_target_shift": float(frame["absolute_mean_target_shift"].mean()),
                "minimum_target_shift_lower_bound": float(frame["target_shift_lower_bound"].min()),
                "maximum_target_shift_lower_bound": float(frame["target_shift_lower_bound"].max()),
            }
            for endpoint, frame in selectors.groupby("endpoint", sort=True)
        ]
    )


def build_gate(
    config: dict[str, Any],
    mode: str,
    inference: pd.DataFrame,
    margins: pd.DataFrame,
    cells: pd.DataFrame,
    selector_summary: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    integrity_pass = bool(integrity["integrity_pass"])
    scientific: dict[str, bool] = {}
    if mode == "formal":
        gates = config["formal_gates"]
        overall = margins.loc[margins["group_type"].eq("overall")].iloc[0]
        endpoints = margins.loc[margins["group_type"].eq("endpoint")]
        architectures = margins.loc[margins["group_type"].eq("selected_architecture")]
        shared = selector_summary.loc[selector_summary["endpoint"].eq(SHARED_ENDPOINT)].iloc[0]
        latent = selector_summary.loc[selector_summary["endpoint"].eq(LATENT_ENDPOINT)].iloc[0]
        eligible_architectures = architectures.loc[
            architectures["tasks"] >= int(gates["minimum_architecture_stratum_for_gate"])
        ]
        scientific = {
            "overall_coverage": float(gates["coverage_lower"])
            <= float(overall["finite_v_coverage"])
            <= float(gates["coverage_upper"]),
            "endpoint_coverage": bool(
                endpoints["finite_v_coverage"].between(
                    float(gates["endpoint_coverage_lower"]),
                    float(gates["endpoint_coverage_upper"]),
                    inclusive="both",
                ).all()
            ),
            "cell_coverage_guardrail": float(cells["finite_v_coverage"].min())
            >= float(gates["minimum_cell_coverage"]),
            "endpoint_sd_to_se": bool(
                endpoints["sd_to_se_ratio"].between(
                    float(gates["minimum_endpoint_sd_to_se_ratio"]),
                    float(gates["maximum_endpoint_sd_to_se_ratio"]),
                    inclusive="both",
                ).all()
            ),
            "endpoint_bias_to_se": float(endpoints["absolute_bias_to_mean_se"].max())
            <= float(gates["maximum_endpoint_absolute_bias_to_mean_se"]),
            "se_inflation_vs_naive": float(overall["mean_se_ratio_vs_naive"])
            >= float(gates["minimum_mean_se_ratio_vs_naive"]),
            "finite_width": float(inference["finite_v_to_normal_width_ratio"].max())
            <= float(config["inference"]["maximum_finite_v_to_normal_width_ratio"]),
            "shared_selector": float(shared["departure_rate"])
            <= float(gates["maximum_shared_departure_rate"])
            and float(shared["mean_selected_alpha"])
            <= float(gates["maximum_shared_mean_selected_alpha"]),
            "latent_selector": float(latent["departure_rate"])
            >= float(gates["minimum_latent_departure_rate"])
            and float(latent["mean_selected_alpha"])
            >= float(gates["minimum_latent_mean_selected_alpha"]),
            "architecture_stratum_coverage": bool(
                len(eligible_architectures) >= 1
                and eligible_architectures["finite_v_coverage"].between(
                    float(gates["architecture_coverage_lower"]),
                    float(gates["architecture_coverage_upper"]),
                    inclusive="both",
                ).all()
            ),
        }
    scientific = {name: bool(value) for name, value in scientific.items()}
    formal_pass = bool(mode == "formal" and integrity_pass and all(scientific.values()))
    smoke_pass = bool(mode == "smoke" and integrity_pass)
    return {
        "stage": "V3_Stage_5D6_HNTEG_Sentinel_Coverage",
        "mode": mode,
        "smoke_pass": smoke_pass,
        "formal_sentinel_coverage_pass": formal_pass,
        "stage5d_structure_coverage_open": formal_pass,
        "stage5d_inference_open": False,
        "v3_d10_full_pass": False,
        "integrated_confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "integrity_pass": integrity_pass,
        "scientific_checks": scientific,
        "integrity_checks": integrity["checks"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage5d6_hnteg_sentinel_coverage_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument(
        "--authorize-long-run",
        action="store_true",
        help="Required for formal after confirming the user-specified usage-limit condition.",
    )
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_long_run:
        raise SystemExit(
            "formal launch refused: confirm the visible 5-hour-limit rule, then pass --authorize-long-run"
        )

    config_path = util.resolved(args.config)
    config = util.load_json(config_path)
    parent_config = util.load_json(config["parent_stage5d5_config"])
    parent_gate = util.load_json(config["parent_stage5d5_gate"])
    parent_audit = util.load_json(config["parent_stage5d5_audit"])
    parent_manifest = util.load_json(config["parent_stage5d5_manifest"])
    stage2 = util.load_json(config["stage2_config"])
    stage3 = util.load_json(config["stage3_config"])
    stage4 = util.load_json(config["stage4_config"])
    base_dgp = util.load_json(config["base_dgp_config"])
    source_parent = util.load_json(stage4["parent_v2_1_config"])
    truth_shared = pd.read_csv(util.resolved(config["stage3_truth"]))
    truth_latent = pd.read_csv(util.resolved(config["stage5c_truth"]))
    design_checks = validate_design(
        config,
        args.mode,
        parent_config,
        parent_gate,
        parent_audit,
        parent_manifest,
        stage2,
        stage3,
        truth_shared,
        truth_latent,
    )
    block = config["blocks"][args.mode]
    shared_structure = next(row for row in stage3["structures"] if row["name"] == SHARED_ENDPOINT)
    latent_scenario = next(row for row in stage4["scenarios"] if row["name"] == LATENT_ENDPOINT)
    shared_truth = truth_shared.loc[
        truth_shared["structure"].eq(SHARED_ENDPOINT)
        & truth_shared["target"].eq(TARGET)
    ].set_index("base_cell_id")["truth"]
    latent_truth = truth_latent.loc[
        truth_latent["source_scenario"].eq(LATENT_ENDPOINT)
        & truth_latent["target"].eq(TARGET)
    ].set_index("cell_id")["truth"]
    cells = stage2["cells"][:1] if bool(block["anchor_cell_only"]) else stage2["cells"]
    records: list[tuple[str, tuple[Any, ...]]] = []
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        truth_index = shared_truth if endpoint == SHARED_ENDPOINT else latent_truth
        for cell_index, cell in enumerate(cells):
            for replication in range(int(block["replications"])):
                task_id = task_identifier(endpoint_index, cell_index, replication)
                records.append(
                    (
                        task_id,
                        (
                            config,
                            block,
                            stage2,
                            base_dgp,
                            shared_structure,
                            latent_scenario,
                            source_parent["treatment_policy_shift"],
                            endpoint,
                            endpoint_index,
                            cell,
                            cell_index,
                            replication,
                            float(truth_index.loc[cell["cell_id"]]),
                        ),
                    )
                )

    runner_path = Path(__file__).resolve()
    config_fingerprint = sha256(config_path)
    runner_fingerprint = sha256(runner_path)
    checkpoint_dir = util.resolved(config["checkpointing"]["directory"]) / args.mode
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, task_elapsed = load_checkpoint(
                checkpoint,
                task_id,
                config_fingerprint,
                runner_fingerprint,
                int(block["delete_groups"]),
            )
            for name in RESULT_NAMES:
                outputs[name].extend(result[name])
            task_times[task_id] = task_elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"Stage5D.6 {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, G={block['delete_groups']}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, task_elapsed = future.result()
                checkpoint = checkpoint_dir / f"{task_id}.json.gz"
                write_checkpoint(
                    checkpoint,
                    task_id,
                    result,
                    task_elapsed,
                    config_fingerprint,
                    runner_fingerprint,
                    int(block["delete_groups"]),
                )
                for name in RESULT_NAMES:
                    outputs[name].extend(result[name])
                task_times[task_id] = task_elapsed
                if completed % max(1, min(10, len(pending) // 12)) == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; total={resumed+completed}/{len(records)}; "
                        f"elapsed={time.time()-started:.1f}s",
                        flush=True,
                    )
    invocation_elapsed = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every formal task has a validated checkpoint")
    estimated_parallel_wall = float(sum(task_times.values()) / workers)
    effective_resource_seconds = max(invocation_elapsed, estimated_parallel_wall)

    output_dir = util.resolved(config["output_directory"]) / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    sort_preference = [
        "endpoint",
        "cell_id",
        "replication",
        "architecture",
        "stage",
        "row_type",
        "fold",
        "deleted_selection_group",
        "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v3_stage5d6_{name}.csv", index=False)

    margins = build_performance_margins(frames["inference"])
    cell_performance = build_cell_performance(frames["inference"])
    selector_summary = build_selector_summary(frames["selectors"])
    stability_summary = stage5d5.summarize_stability(frames["selection_stability"])
    integrity_config = deepcopy(config)
    integrity_config["execution"]["maximum_reachability_wall_minutes"] = int(
        config["execution"]["maximum_formal_wall_minutes"]
    )
    integrity = stage5d5.build_integrity(
        integrity_config,
        block,
        frames,
        design_checks,
        effective_resource_seconds,
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    checkpoint_checks = {
        "checkpoint_count": len(checkpoint_paths) == len(records),
        "checkpoint_task_times": len(task_times) == len(records)
        and all(np.isfinite(value) and value > 0.0 for value in task_times.values()),
        "checkpoint_aggregate_only": True,
        "checkpoint_fingerprints": True,
    }
    integrity["facts"].update(
        {
            "checkpoint_files": int(len(checkpoint_paths)),
            "resumed_tasks": int(resumed),
            "new_tasks": int(len(pending)),
            "sum_task_seconds": float(sum(task_times.values())),
            "estimated_parallel_wall_seconds": estimated_parallel_wall,
            "invocation_elapsed_seconds": invocation_elapsed,
        }
    )
    integrity["checks"].update(checkpoint_checks)
    integrity["integrity_pass"] = bool(all(integrity["checks"].values()))
    gate = build_gate(
        config,
        args.mode,
        frames["inference"],
        margins,
        cell_performance,
        selector_summary,
        integrity,
    )

    margins.to_csv(output_dir / "v3_stage5d6_performance_margins.csv", index=False)
    cell_performance.to_csv(output_dir / "v3_stage5d6_performance_by_cell.csv", index=False)
    selector_summary.to_csv(output_dir / "v3_stage5d6_selector_summary.csv", index=False)
    stability_summary.to_csv(output_dir / "v3_stage5d6_selection_stability_summary.csv", index=False)
    (output_dir / "v3_stage5d6_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_stage5d6_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        util.resolved(config["contract"]),
        util.resolved(config["feasibility_audit"]),
        util.resolved(config["parent_stage5d5_config"]),
        runner_path,
        ROOT / "scripts/run_v3_stage5d5_hnteg_inference_reachability.py",
        ROOT / "src/estimation/v3_hnteg_selected_refit_inference.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/estimation/v3_history_safe_orthogonal_q_aggregation.py",
        ROOT / "src/estimation/v3_history_retentive_sequential_score.py",
        ROOT / "src/estimation/v3_factorized_gformula.py",
        ROOT / "src/estimation/v3_history_retentive_gformula.py",
        ROOT / "src/estimation/v3_finite_v_refit_inference.py",
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
        util.resolved(config["stage3_truth"]),
        util.resolved(config["stage5c_truth"]),
    ]
    output_paths = sorted(path for path in output_dir.iterdir() if path.name != "run_manifest.json")
    manifest = {
        "stage": "V3_Stage_5D6_HNTEG_Sentinel_Coverage",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation_elapsed_seconds": invocation_elapsed,
        "estimated_parallel_wall_seconds": estimated_parallel_wall,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": int(len(records)),
        "resumed_tasks": int(resumed),
        "new_tasks": int(len(pending)),
        "formal_runtime_authorized": bool(args.mode != "formal" or args.authorize_long_run),
        "package_versions": util.package_versions(),
        "config_sha256": config_fingerprint,
        "runner_sha256": runner_fingerprint,
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "output_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in output_paths},
        "checkpoint_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in checkpoint_paths},
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
