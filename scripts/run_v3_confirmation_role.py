#!/usr/bin/env python3
"""Run the frozen role block of V3 integrated confirmation."""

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

from scripts.run_v3_stage1_maxcal_rescue import _run_replication  # noqa: E402
from scripts.run_v3_stage1_nonlinear_roles import load_json, sha256, summarize  # noqa: E402
from scripts.run_v3_stage1_protected_rescue import build_gate, integrity_audit  # noqa: E402
from scripts.validate_v3_confirmation_design import validate as validate_design  # noqa: E402


RESULT_NAMES = (
    "metrics",
    "classes",
    "assignments",
    "selector_diagnostics",
    "nonlinear_diagnostics",
    "evidence",
    "integrity",
)
EXPECTED_ROWS = {
    "metrics": 8,
    "classes": 24,
    "assignments": 168,
    "selector_diagnostics": 10,
    "nonlinear_diagnostics": 65,
    "evidence": 10,
    "integrity": 1,
}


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
        raise AssertionError("role confirmation checkpoint schema mismatch")
    if any(len(result[name]) != count for name, count in EXPECTED_ROWS.items()):
        raise AssertionError("role confirmation checkpoint row count mismatch")
    if not bool(result["integrity"][0]["integrity_pass"]):
        raise AssertionError("role confirmation replication integrity failed")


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
        raise AssertionError(f"invalid role confirmation checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_result(result)
    return result, float(envelope["task_elapsed_seconds"])


def _run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_replication(payload)
    return task_id, result, float(time.time() - started)


def _role_config(confirmation: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    parent = deepcopy(load_json(confirmation["stage1_config"]))
    parent["contract"] = confirmation["contract"]
    parent["cells"] = deepcopy(confirmation["role_confirmation"]["cells"][: int(block["cell_limit"])])
    parent["random_seed"] = int(block["random_seed"])
    parent["bootstrap_seed"] = int(confirmation["role_confirmation"]["bootstrap_seed"])
    parent["bootstrap_draws"] = int(confirmation["role_confirmation"]["bootstrap_draws"])
    return parent


def _sort_frames(frames: dict[str, pd.DataFrame]) -> None:
    orders = {
        "metrics": ["cell_id", "replication", "method"],
        "classes": ["cell_id", "replication", "method", "role"],
        "assignments": ["cell_id", "replication", "method", "decision_time", "variable"],
        "selector_diagnostics": ["cell_id", "replication", "method", "channel", "decision_time"],
        "nonlinear_diagnostics": ["cell_id", "replication", "decision_time", "fold", "channel", "variable"],
        "evidence": ["cell_id", "replication", "decision_time", "variable"],
        "integrity": ["cell_id", "replication"],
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
        raise SystemExit("formal role confirmation requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = load_json(config_path)
    design = validate_design(config_path)
    if not design["design_pass"]:
        raise AssertionError("V3 confirmation design validation failed")
    for variable, expected in confirmation["execution"]["thread_environment"].items():
        if os.environ.get(variable) != str(expected):
            raise AssertionError(f"thread environment mismatch: {variable}")

    block = confirmation["role_confirmation"][args.mode]
    config = _role_config(confirmation, block)
    base_dgp = load_json(config["base_dgp_config"])
    role_thresholds = load_json(confirmation["role_threshold_config"])
    truth = pd.read_csv(ROOT / confirmation["oracle_roles_path"])
    replications = int(block["replications"])
    records: list[tuple[str, tuple[Any, ...]]] = []
    for cell_index, cell in enumerate(config["cells"]):
        for replication in range(replications):
            task_id = f"c{cell_index:02d}_r{replication:03d}"
            records.append(
                (
                    task_id,
                    (
                        config,
                        base_dgp,
                        role_thresholds,
                        truth.to_dict("records"),
                        cell,
                        cell_index,
                        replication,
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    config_hash = _sha256(config_path)
    runner_hash = _sha256(runner_path)
    checkpoint_dir = ROOT / confirmation["checkpointing"]["directory"] / "role" / args.mode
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
        f"V3 confirmation role {args.mode}: tasks={len(records)}, resumed={resumed}, "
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
                if completed % max(1, min(10, len(pending) // 10)) == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )

    if len(task_times) != len(records):
        raise AssertionError("role confirmation task/checkpoint count mismatch")
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    _sort_frames(frames)
    summary = summarize(frames["metrics"]).sort_values(["cell_id", "method"])
    audit = integrity_audit(frames, config, replications)
    parent_mode = "development" if args.mode == "formal" else "smoke"
    gate, uncertainty, d2, guardrails, evaluation = build_gate(
        frames["metrics"], frames["integrity"], config, parent_mode
    )
    confirmation_pass = bool(
        args.mode == "formal"
        and audit["integrity_pass"]
        and gate["d1_confounder_safety_pass"]
        and gate["d2_role_superiority_preserved"]
        and gate["harmful_variable_guardrails_pass"]
    )
    gate.update(
        {
            "stage": "V3_Confirmation_Role",
            "mode": args.mode,
            "confirmation_interpretation_allowed": args.mode == "formal",
            "role_confirmation_pass": confirmation_pass,
            "v3_d1_confirmation_pass": bool(args.mode == "formal" and gate["d1_confounder_safety_pass"]),
            "v3_d2_confirmation_pass": bool(args.mode == "formal" and gate["d2_role_superiority_preserved"]),
            "top_tier_candidate_open": False,
            "clinical_effect_open": False,
            "external_validation_open": False,
            "policy_open": False,
        }
    )

    output_dir = ROOT / confirmation["output_directory"] / "role" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "role_metrics_by_replication": frames["metrics"],
        "role_metrics_by_cell": summary,
        "role_class_metrics": frames["classes"],
        "role_assignments": frames["assignments"],
        "selector_diagnostics": frames["selector_diagnostics"],
        "nonlinear_model_diagnostics": frames["nonlinear_diagnostics"],
        "nonlinear_evidence": frames["evidence"],
        "replication_integrity": frames["integrity"],
        "metric_uncertainty": uncertainty,
        "d2_comparison": d2,
        "guardrail_comparison": guardrails,
        "candidate_evaluation": evaluation,
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"v3_confirmation_role_{name}.csv", index=False)
    (output_dir / "v3_confirmation_role_integrity.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_confirmation_role_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / confirmation["contract"],
        ROOT / confirmation["feasibility_audit"],
        ROOT / confirmation["stage1_config"],
        ROOT / confirmation["base_dgp_config"],
        ROOT / confirmation["role_threshold_config"],
        ROOT / confirmation["oracle_roles_path"],
        runner_path,
        ROOT / "scripts/run_v3_stage1_maxcal_rescue.py",
        ROOT / "src/simulation/v3_nonlinear_role_dgp.py",
        ROOT / "src/roles/v3_protected_role_learner.py",
        ROOT / "src/roles/v3_maxcal_role_learner.py",
    ]
    output_paths = sorted(path for path in output_dir.iterdir() if path.name != "run_manifest.json")
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3_Confirmation_Role",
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
        "python": platform.python_version(),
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
