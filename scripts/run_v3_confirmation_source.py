#!/usr/bin/env python3
"""Run the frozen source-qualification block of V3 integrated confirmation."""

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
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v3_stage4_source_qualification import (  # noqa: E402
    build_integrity as build_parent_integrity,
    load_json,
    summarize_decisions,
)
from scripts.run_v3_stage4b_iut_adjudication import (  # noqa: E402
    PRIMARY_METHOD,
    build_integrity as build_iut_integrity,
    run_replication_task as run_iut_replication,
    validate_frozen_design as validate_stage4b_design,
)
from scripts.validate_v3_confirmation_design import validate as validate_design  # noqa: E402


RESULT_NAMES = ("stage_scores", "baseline_scores", "decisions", "bootstrap")
VALID_STATES = {"PASS", "FAIL", "UNCERTAIN"}


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_result(result: dict[str, Any]) -> None:
    if set(result) != set(RESULT_NAMES):
        raise AssertionError("source confirmation checkpoint schema mismatch")
    decisions = pd.DataFrame(result["decisions"])
    components = pd.DataFrame(result["stage_scores"])
    calibration = pd.DataFrame(result["bootstrap"])
    primary_decisions = decisions.loc[decisions["method"].eq(PRIMARY_METHOD)]
    primary_components = components.loc[components["method"].eq(PRIMARY_METHOD)]
    primary_calibration = calibration.loc[calibration["method"].eq(PRIMARY_METHOD)]
    checks = {
        "one_primary_decision": len(primary_decisions) == 1,
        "six_primary_components": len(primary_components) == 6,
        "one_primary_calibration": len(primary_calibration) == 1,
        "valid_primary_state": set(primary_decisions["gate_state"]).issubset(VALID_STATES),
        "no_patient_rows": not any(
            key in result for key in ("patients", "trajectories", "hidden_u", "outcomes")
        ),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid source confirmation task result: {failed}")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    runner_hash: str,
) -> None:
    _validate_result(result)
    envelope = {
        "task_id": task_id,
        "config_sha256": config_hash,
        "runner_sha256": runner_hash,
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "task_elapsed_seconds": float(elapsed),
        "result": result,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(envelope, handle, sort_keys=True, default=_json_default)
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path,
    task_id: str,
    config_hash: str,
    runner_hash: str,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "runner": envelope.get("runner_sha256") == runner_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid source confirmation checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_result(result)
    return result, float(envelope["task_elapsed_seconds"])


def _run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = run_iut_replication(payload)
    _validate_result(result)
    return task_id, result, float(time.time() - started)


def _formal_gate(
    decisions: pd.DataFrame,
    integrity_pass: bool,
    confirmation: dict[str, Any],
) -> dict[str, Any]:
    primary = decisions.loc[decisions["method"].eq(PRIMARY_METHOD)].copy()
    rates = (
        primary.groupby("scenario", as_index=True)["gate_state"]
        .agg(
            pass_rate=lambda x: float(x.eq("PASS").mean()),
            uncertain_rate=lambda x: float(x.eq("UNCERTAIN").mean()),
            fail_rate=lambda x: float(x.eq("FAIL").mean()),
        )
    )
    gates = confirmation["gates"]

    def rate(scenario: str, column: str) -> float:
        return float(rates.loc[scenario, column])

    d3_checks = {
        "stable_specificity": rate("S00_stable", "fail_rate")
        <= float(gates["d3_maximum_stable_fail_rate"]),
        "case_mix_specificity": rate("S01_case_mix_stronger", "fail_rate")
        <= float(gates["d3_maximum_case_mix_fail_rate"]),
        "treatment_policy_specificity": rate("S02_policy_partial", "fail_rate")
        <= float(gates["d3_maximum_policy_fail_rate"]),
    }
    moderate = ("S03_rate_moderate_case_mix", "S05_value_moderate_policy", "S07_combined_moderate")
    strong = ("S04_rate_strong_policy", "S06_value_strong_case_mix")
    d4_checks = {
        **{
            f"{name}_power": rate(name, "fail_rate")
            >= float(gates["d4_minimum_each_moderate_shift_fail_rate"])
            for name in moderate
        },
        **{
            f"{name}_power": rate(name, "fail_rate")
            >= float(gates["d4_minimum_each_strong_shift_fail_rate"])
            for name in strong
        },
    }
    identifiable_shift = primary.loc[
        primary["expected_measurement_shift"].astype(bool)
        & primary["history_sufficiency_design_qualified"].astype(bool)
    ]
    identifiable_null = primary.loc[
        primary["scenario"].isin(("S00_stable", "S01_case_mix_stronger", "S02_policy_partial"))
    ]
    latent = primary.loc[primary["scenario"].eq("S09_latent_history")]
    unsafe_continuation = float(identifiable_shift["gate_state"].eq("PASS").mean())
    false_stop = float(identifiable_null["gate_state"].eq("FAIL").mean())
    latent_borrowing = float(
        latent["source_action"].eq("transport_eligible").mean()
    )
    d8_checks = {
        "unsafe_continuation": unsafe_continuation
        <= float(gates["d8_maximum_unsafe_continuation_rate"]),
        "false_stop": false_stop <= float(gates["d8_maximum_false_stop_rate"]),
        "partial_overlap_abstention": rate("S08_partial_overlap", "uncertain_rate") >= 0.90,
        "latent_history_abstention": rate("S09_latent_history", "uncertain_rate") == 1.0,
        "latent_history_no_borrowing": latent_borrowing == 0.0,
    }
    checks = {"integrity": bool(integrity_pass), **d3_checks, **d4_checks, **d8_checks}
    return {
        "stage": "V3_Confirmation_Source",
        "mode": "formal",
        "primary_method": PRIMARY_METHOD,
        "scientific_interpretation_allowed": True,
        "d3_confirmation_pass": bool(all(d3_checks.values())),
        "d4_confirmation_pass": bool(all(d4_checks.values())),
        "d8_confirmation_pass": bool(all(d8_checks.values())),
        "source_confirmation_pass": bool(all(checks.values())),
        "checks": {name: bool(value) for name, value in checks.items()},
        "metrics": {
            "unsafe_continuation_rate": unsafe_continuation,
            "false_stop_rate": false_stop,
            "latent_history_borrowing_rate": latent_borrowing,
            "scenario_rates": rates.reset_index().to_dict("records"),
        },
        "top_tier_candidate_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def _sort_frames(frames: dict[str, pd.DataFrame]) -> None:
    orders = {
        "stage_scores": ["scenario", "replication", "method", "state_time", "channel"],
        "baseline_scores": ["scenario", "replication", "method", "state_time"],
        "decisions": ["scenario", "replication", "method"],
        "bootstrap": ["scenario", "replication", "method"],
    }
    for name, columns in orders.items():
        frames[name].sort_values(columns, inplace=True, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v3_confirmation_v1.json")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit("formal source confirmation requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = load_json(config_path)
    design = validate_design(config_path)
    if not design["design_pass"]:
        raise AssertionError("V3 confirmation design validation failed")
    for variable, expected in confirmation["execution"]["thread_environment"].items():
        if os.environ.get(variable) != str(expected):
            raise AssertionError(f"thread environment mismatch: {variable}")

    stage4 = load_json(confirmation["stage4_config"])
    stage4b = load_json(confirmation["stage4b_config"])
    stage4b_design = validate_stage4b_design(stage4b, stage4)
    parent_v2_1 = load_json(stage4["parent_v2_1_config"])
    v2_2 = load_json(stage4["parent_v2_2_config"])
    v2_3 = load_json(stage4["parent_v2_3_config"])
    observation = load_json(parent_v2_1["parent_observation_config"])
    dgp = load_json(parent_v2_1["known_graph_config"])
    execution_parent = deepcopy(stage4)
    execution_parent["seeds"]["multiplier_offset"] = int(
        confirmation["seed_offsets"]["source_multiplier"]
    )

    block = confirmation["source_confirmation"][args.mode]
    scenarios = confirmation["source_confirmation"]["scenarios"][: int(block["scenario_limit"])]
    replications = int(block["replications"])
    n = int(block["n_per_source"])
    draws = int(block["multiplier_draws"])
    base_seed = int(block["random_seed"])
    records: list[tuple[str, tuple[Any, ...]]] = []
    for scenario_index, scenario in enumerate(scenarios):
        for replication in range(replications):
            task_id = f"s{scenario_index:02d}_r{replication:03d}"
            parent_task = (
                scenario_index,
                scenario,
                replication,
                n,
                base_seed,
                draws,
                execution_parent,
                parent_v2_1,
                v2_2,
                v2_3,
                observation,
                dgp,
            )
            records.append((task_id, (parent_task, stage4b, stage4)))

    runner_path = Path(__file__).resolve()
    config_hash = _sha256(config_path)
    runner_hash = _sha256(runner_path)
    checkpoint_dir = ROOT / confirmation["checkpointing"]["directory"] / "source" / args.mode
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        path = checkpoint_dir / f"{task_id}.json.gz"
        if path.is_file():
            result, elapsed = _load_checkpoint(path, task_id, config_hash, runner_hash)
            for name in RESULT_NAMES:
                outputs[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(confirmation["execution"]["workers"])
    print(
        f"V3 confirmation source {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    result,
                    elapsed,
                    config_hash,
                    runner_hash,
                )
                for name in RESULT_NAMES:
                    outputs[name].extend(result[name])
                task_times[task_id] = elapsed
                step = max(1, min(10, len(pending) // 10))
                if completed % step == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )

    if len(task_times) != len(records):
        raise AssertionError("source confirmation task/checkpoint count mismatch")
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    _sort_frames(frames)
    summary = summarize_decisions(frames["decisions"]).sort_values(["method", "scenario"])
    parent_integrity = build_parent_integrity(
        frames["stage_scores"],
        frames["decisions"],
        frames["bootstrap"],
        scenarios,
        replications,
        True,
    )
    integrity = build_iut_integrity(
        frames["stage_scores"],
        frames["decisions"],
        frames["bootstrap"],
        parent_integrity,
        scenarios,
        replications,
        stage4b_design,
        float(stage4b["equivalence"]["component_coverage"]),
    )
    primary_decisions = frames["decisions"].loc[
        frames["decisions"]["method"].eq(PRIMARY_METHOD)
    ]
    confirmation_checks = {
        "confirmation_design_pass": bool(design["design_pass"]),
        "scenario_count": len(scenarios) == int(block["scenario_limit"]),
        "task_count": len(records) == len(scenarios) * replications,
        "primary_decision_count": len(primary_decisions) == len(records),
        "valid_states": set(primary_decisions["gate_state"]).issubset(VALID_STATES),
        "downstream_closed": not any(
            bool(confirmation[name])
            for name in ("clinical_effect_open", "external_validation_open", "policy_open")
        ),
        "aggregate_only": True,
    }
    integrity["confirmation_checks"] = confirmation_checks
    integrity["integrity_pass"] = bool(
        integrity["integrity_pass"] and all(confirmation_checks.values())
    )
    if args.mode == "formal":
        gate = _formal_gate(frames["decisions"], integrity["integrity_pass"], confirmation)
    else:
        gate = {
            "stage": "V3_Confirmation_Source",
            "mode": "smoke",
            "primary_method": PRIMARY_METHOD,
            "scientific_interpretation_allowed": False,
            "source_confirmation_pass": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "top_tier_candidate_open": False,
            "clinical_effect_open": False,
            "external_validation_open": False,
            "policy_open": False,
        }

    output_dir = ROOT / confirmation["output_directory"] / "source" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "component_scores": frames["stage_scores"],
        "baseline_stage_scores": frames["baseline_scores"],
        "method_decisions": frames["decisions"],
        "decision_summary": summary,
        "multiplier_calibration": frames["bootstrap"],
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"v3_confirmation_source_{name}.csv", index=False)
    (output_dir / "v3_confirmation_source_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_confirmation_source_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / confirmation["contract"],
        ROOT / confirmation["feasibility_audit"],
        ROOT / confirmation["stage4_config"],
        ROOT / confirmation["stage4b_config"],
        runner_path,
        ROOT / "scripts/run_v3_stage4_source_qualification.py",
        ROOT / "scripts/run_v3_stage4b_iut_adjudication.py",
        ROOT / "src/qualification/v3_history_standardized_gate.py",
        ROOT / "src/qualification/v3_iut_equivalence_gate.py",
        ROOT / "src/simulation/v3_source_qualification_dgp.py",
    ]
    output_paths = sorted(path for path in output_dir.iterdir() if path.name != "run_manifest.json")
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3_Confirmation_Source",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": len(records),
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "formal_authorized": bool(args.authorize_formal),
        "n_per_source": n,
        "replications_per_scenario": replications,
        "scenarios": len(scenarios),
        "multiplier_draws": draws,
        "python": platform.python_version(),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in source_paths},
        "output_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in output_paths},
        "checkpoint_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths},
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
