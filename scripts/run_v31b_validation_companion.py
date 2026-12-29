#!/usr/bin/env python3
"""Paired binary/target-only companion for frozen V3.1B validation tasks.

The candidate checkpoint is the authoritative upstream record.  This runner
regenerates only the estimation samples and reuses the recorded architecture,
precision interface, Gate state, and role-core decision for every full fit and
delete-group refit.  It therefore changes only the terminal-outcome source
weight: binary V3.1A uses 0/1, while target-only always uses 0.
"""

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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_v31_outcome_only_auxiliary_development as v31a
from scripts import run_v31b_scb_development as scb
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util
from src.estimation.v31_outcome_only_auxiliary import (
    crossfit_selected_q_contrast_outcome_only_auxiliary,
)
from src.estimation.v3_honest_refit_inference import apply_precision_role
from src.simulation.v3_stage5b_factorial_source_dgp import (
    simulate_v3_stage5b_factorial_source_dgp,
)


TARGET = "fixed_delta_2_minus_delta_0.5"
METHOD_BINARY = "v31a_binary"
METHOD_TARGET = "target_only"


def _load(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return json.loads(candidate.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _binary_weight(selection: dict[str, Any]) -> float:
    return float(
        str(selection["source_gate_state"]) == "PASS"
        and bool(selection["role_core_complete"])
    )


def _fit(
    target: pd.DataFrame,
    source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
    weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    target = apply_precision_role(target, bool(selection["include_precision_s"]))
    source = apply_precision_role(source, bool(selection["include_precision_s"]))
    values, diagnostics = crossfit_selected_q_contrast_outcome_only_auxiliary(
        target,
        assignments,
        source if weight > 0.0 else None,
        float(weight),
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )
    summary = {
        "q_folds": int(len(diagnostics)),
        "source_transition_rows": int(diagnostics["source_transition_rows"].sum()),
        "source_basis_rows": int(diagnostics["source_basis_rows"].sum()),
        "effect_evaluation_source_rows": int(
            diagnostics["effect_evaluation_source_rows"].sum()
        ),
        "outcome_source_rows": int(diagnostics["outcome_source_rows"].max()),
        "nonconverged_q_fits": int(
            (~diagnostics["outcome_converged"].astype(bool)).sum()
        ),
        "oracle_u_use": int(diagnostics["oracle_u_used"].astype(bool).sum()),
        "evaluation_outcome_access": int(
            diagnostics["evaluation_outcome_columns_read"].sum()
        ),
    }
    return values, summary


def _inference_row(
    common: dict[str, Any],
    method: str,
    weight: float,
    values: np.ndarray,
    diagnostic: dict[str, Any],
    refits: list[dict[str, Any]],
    execution: dict[str, Any],
    groups: int,
) -> dict[str, Any]:
    target_values = np.asarray(
        [row["estimate"] for row in refits if row["deleted_source"] == "target"],
        dtype=float,
    )
    source_values = np.asarray(
        [row["estimate"] for row in refits if row["deleted_source"] == "source"],
        dtype=float,
    )
    target_variance = float(
        (groups - 1.0)
        / groups
        * np.sum(np.square(target_values - target_values.mean()))
    )
    source_variance = float(
        (groups - 1.0)
        / groups
        * np.sum(np.square(source_values - source_values.mean()))
    )
    variance = target_variance + source_variance
    se = float(np.sqrt(max(variance, 0.0)))
    estimate = float(np.mean(values))
    naive_se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    normal = float(execution["inference"]["normal_critical_value"])
    base = {
        "estimate": estimate,
        "naive_se": naive_se,
        "naive_ci_lower": estimate - normal * naive_se,
        "naive_ci_upper": estimate + normal * naive_se,
        "target_delete_group_variance": target_variance,
        "source_delete_group_variance": source_variance,
        "refit_variance": variance,
        "refit_se": se,
        "refit_ci_lower": estimate - normal * se,
        "refit_ci_upper": estimate + normal * se,
        "target_delete_groups": groups,
        "source_delete_groups": groups,
    }
    finite = scb.pipeline.finite_v_refit_interval(
        base, float(execution["inference"]["alpha"])
    )
    truth = float(common["truth"])
    weights = np.asarray([row["source_outcome_weight"] for row in refits], dtype=float)
    return {
        **common,
        "method": method,
        "source_outcome_weight": float(weight),
        **base,
        **finite,
        "error": estimate - truth,
        "squared_error": (estimate - truth) ** 2,
        "finite_v_covered": bool(
            float(finite["finite_v_ci_lower"])
            <= truth
            <= float(finite["finite_v_ci_upper"])
        ),
        "selected_architecture": str(common["selected_architecture"]),
        "source_gate_state": str(common["source_gate_state"]),
        "role_core_complete": bool(common["role_core_complete"]),
        "mean_absolute_refit_weight_jump": float(np.mean(np.abs(weights - weight))),
        **diagnostic,
    }


def _task(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        execution,
        block,
        stage2,
        base_dgp,
        parent_source,
        sentinel,
        sentinel_index,
        cell,
        profile,
        replication,
        candidate_result,
    ) = payload
    offsets = execution["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(sentinel_index) * int(execution["seed_stride"]["sentinel"])
        + int(replication) * int(execution["seed_stride"]["replication"])
    )
    seeds = {name: base_seed + int(value) for name, value in offsets.items()}
    estimation_n = int(block["estimation_n_per_source"])
    groups = int(block["delete_groups"])

    def simulate(seed_name: str, environment: str) -> pd.DataFrame:
        return scb.pipeline._sanitize(
            simulate_v3_stage5b_factorial_source_dgp(
                estimation_n,
                seeds[seed_name],
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                profile,
                environment,
                parent_source["treatment_policy_shift"],
            )
        )

    target = simulate("estimation_target", "test")
    source = simulate("estimation_source", "discovery")
    assignments = stage5c2d.fold_assignments(
        len(target), int(execution["crossfit_folds"]), seeds["estimation_fold"]
    )
    target_groups = scb.pipeline.balanced_group_assignments(
        len(target), groups, seeds["estimation_target_delete_group"]
    )
    source_groups = scb.pipeline.balanced_group_assignments(
        len(source), groups, seeds["estimation_source_delete_group"]
    )

    candidate_inference = candidate_result["inference"][0]
    full_selection = candidate_result["selection"][0]
    candidate_refits = pd.DataFrame(candidate_result["refits"])
    if int(candidate_inference["base_seed"]) != base_seed:
        raise AssertionError("candidate checkpoint base seed mismatch")
    common = {
        "sentinel_id": str(sentinel["sentinel_id"]),
        "effect_cell": str(cell["cell_id"]),
        "source_scenario": str(profile["name"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "target": TARGET,
        "truth": float(candidate_inference["truth"]),
        "truth_mc_se": float(candidate_inference["truth_mc_se"]),
        "selected_architecture": str(full_selection["selected_architecture"]),
        "source_gate_state": str(full_selection["source_gate_state"]),
        "role_core_complete": bool(full_selection["role_core_complete"]),
    }

    full_binary_weight = _binary_weight(full_selection)
    target_values, target_diag = _fit(
        target,
        source,
        assignments,
        full_selection,
        stage2,
        execution,
        seeds["estimation_q_fit"],
        0.0,
    )
    if full_binary_weight == 0.0:
        binary_values = target_values.copy()
        binary_diag = dict(target_diag)
    else:
        binary_values, binary_diag = _fit(
            target,
            source,
            assignments,
            full_selection,
            stage2,
            execution,
            seeds["estimation_q_fit"],
            full_binary_weight,
        )

    refit_output: list[dict[str, Any]] = []
    method_refits: dict[str, list[dict[str, Any]]] = {
        METHOD_BINARY: [],
        METHOD_TARGET: [],
    }
    for deleted_source in ("target", "source"):
        for group in range(groups):
            stored = candidate_refits.loc[
                candidate_refits["deleted_source"].eq(deleted_source)
                & candidate_refits["deleted_group"].eq(group)
            ]
            if len(stored) != 1:
                raise AssertionError("candidate refit key is not unique")
            selection = stored.iloc[0].to_dict()
            if deleted_source == "target":
                keep_target = target_groups != group
                keep_source = np.ones(len(source), dtype=bool)
            else:
                keep_target = np.ones(len(target), dtype=bool)
                keep_source = source_groups != group
            refit_target = target.loc[keep_target].reset_index(drop=True)
            refit_source = source.loc[keep_source].reset_index(drop=True)
            refit_assignments = assignments[keep_target]
            target_refit_values, target_refit_diag = _fit(
                refit_target,
                refit_source,
                refit_assignments,
                selection,
                stage2,
                execution,
                seeds["estimation_q_fit"],
                0.0,
            )
            binary_weight = _binary_weight(selection)
            if binary_weight == 0.0:
                binary_refit_values = target_refit_values.copy()
                binary_refit_diag = dict(target_refit_diag)
            else:
                binary_refit_values, binary_refit_diag = _fit(
                    refit_target,
                    refit_source,
                    refit_assignments,
                    selection,
                    stage2,
                    execution,
                    seeds["estimation_q_fit"],
                    binary_weight,
                )
            for method, weight, values, diagnostic in (
                (
                    METHOD_TARGET,
                    0.0,
                    target_refit_values,
                    target_refit_diag,
                ),
                (
                    METHOD_BINARY,
                    binary_weight,
                    binary_refit_values,
                    binary_refit_diag,
                ),
            ):
                row = {
                    "sentinel_id": common["sentinel_id"],
                    "effect_cell": common["effect_cell"],
                    "source_scenario": common["source_scenario"],
                    "replication": common["replication"],
                    "base_seed": common["base_seed"],
                    "method": method,
                    "deleted_source": deleted_source,
                    "deleted_group": int(group),
                    "estimate": float(np.mean(values)),
                    "source_outcome_weight": float(weight),
                    "selected_architecture": str(selection["selected_architecture"]),
                    "source_gate_state": str(selection["source_gate_state"]),
                    "role_core_complete": bool(selection["role_core_complete"]),
                    **diagnostic,
                }
                method_refits[method].append(row)
                refit_output.append(row)

    inference = [
        _inference_row(
            common,
            METHOD_TARGET,
            0.0,
            target_values,
            target_diag,
            method_refits[METHOD_TARGET],
            execution,
            groups,
        ),
        _inference_row(
            common,
            METHOD_BINARY,
            full_binary_weight,
            binary_values,
            binary_diag,
            method_refits[METHOD_BINARY],
            execution,
            groups,
        ),
    ]
    integrity = {
        "sentinel_id": common["sentinel_id"],
        "replication": common["replication"],
        "base_seed": common["base_seed"],
        "inference_rows": len(inference),
        "refit_rows": len(refit_output),
        "source_transition_rows": int(
            sum(row["source_transition_rows"] for row in inference + refit_output)
        ),
        "source_basis_rows": int(
            sum(row["source_basis_rows"] for row in inference + refit_output)
        ),
        "effect_evaluation_source_rows": int(
            sum(
                row["effect_evaluation_source_rows"]
                for row in inference + refit_output
            )
        ),
        "nonconverged_q_fits": int(
            sum(row["nonconverged_q_fits"] for row in inference + refit_output)
        ),
        "oracle_u_use": int(
            sum(row["oracle_u_use"] for row in inference + refit_output)
        ),
        "evaluation_outcome_access": int(
            sum(row["evaluation_outcome_access"] for row in inference + refit_output)
        ),
        "target_only_source_outcome_rows": int(
            sum(
                row["outcome_source_rows"]
                for row in inference + refit_output
                if row["method"] == METHOD_TARGET
            )
        ),
        "binary_weight_violations": int(
            sum(
                row["source_outcome_weight"] not in {0.0, 1.0}
                for row in inference + refit_output
                if row["method"] == METHOD_BINARY
            )
        ),
        "target_weight_violations": int(
            sum(
                row["source_outcome_weight"] != 0.0
                for row in inference + refit_output
                if row["method"] == METHOD_TARGET
            )
        ),
    }
    return {"inference": inference, "refits": refit_output, "integrity": [integrity]}


def _run(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _task(payload)
    return task_id, result, float(time.time() - started)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    code_hash: str,
) -> None:
    envelope = {
        "schema": "v31b_validation_companion_aggregate_v1",
        "task_id": task_id,
        "config_sha256": config_hash,
        "code_sha256": code_hash,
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


def _read_checkpoint(
    path: Path,
    task_id: str,
    config_hash: str,
    code_hash: str,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "schema": envelope.get("schema")
        == "v31b_validation_companion_aggregate_v1",
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "code": envelope.get("code_sha256") == code_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid V3.1B companion checkpoint: {failed}")
    return envelope["result"], float(envelope["task_elapsed_seconds"])


def _risk_row(group_type: str, group: str, method: str, data: pd.DataFrame) -> dict[str, Any]:
    error = data["error"].to_numpy(dtype=float)
    mean_se = float(data["refit_se"].mean())
    error_sd = float(np.std(error, ddof=1)) if len(error) > 1 else np.nan
    ratio = float(error_sd / mean_se) if len(error) > 1 and mean_se > 0.0 else np.nan
    return {
        "group_type": group_type,
        "group": group,
        "method": method,
        "tasks": int(len(data)),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "error_sd": error_sd,
        "mean_refit_se": mean_se,
        "sd_to_mean_se": ratio,
        "calibration_loss": float(abs(np.log(ratio)))
        if np.isfinite(ratio) and ratio > 0.0
        else np.nan,
        "mean_absolute_refit_weight_jump": float(
            data["mean_absolute_refit_weight_jump"].mean()
        ),
    }


def _build_risk_summary(
    candidate: pd.DataFrame, companion: pd.DataFrame, candidate_refits: pd.DataFrame
) -> pd.DataFrame:
    scb_rows = candidate.copy()
    jumps = []
    for (sentinel, replication), row in scb_rows.groupby(
        ["sentinel_id", "replication"], sort=True
    ):
        if len(row) != 1:
            raise AssertionError("candidate inference key is not unique")
        full_weight = float(row.iloc[0]["source_outcome_weight"])
        refit = candidate_refits.loc[
            candidate_refits["sentinel_id"].eq(sentinel)
            & candidate_refits["replication"].eq(replication)
        ]
        jumps.append(
            {
                "sentinel_id": sentinel,
                "replication": int(replication),
                "mean_absolute_refit_weight_jump": float(
                    np.mean(
                        np.abs(
                            refit["source_outcome_weight"].to_numpy(dtype=float)
                            - full_weight
                        )
                    )
                ),
            }
        )
    scb_rows = scb_rows.merge(
        pd.DataFrame(jumps), on=["sentinel_id", "replication"], validate="one_to_one"
    )
    scb_rows["method"] = "v31b_scb"
    combined = pd.concat([scb_rows, companion], ignore_index=True, sort=False)
    rows = []
    for method, frame in combined.groupby("method", sort=True):
        rows.append(_risk_row("overall", "overall", str(method), frame))
        rows.extend(
            _risk_row("source_profile", str(group), str(method), subset)
            for group, subset in frame.groupby("source_scenario", sort=True)
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31b_validation_v1.json")
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit(
            "V3.1B formal validation companion requires --authorize-formal"
        )

    validation_path = ROOT / args.config
    validation = _load(validation_path)
    parent_overlay_path = ROOT / validation["base_config"]
    parent_overlay = _load(parent_overlay_path)
    base_path = ROOT / parent_overlay["base_config"]
    base = _load(base_path)
    config = scb._compose_config(parent_overlay, base)
    block_name = "smoke" if args.mode == "smoke" else "validation"
    block = deepcopy(validation[block_name])
    config["development"] = {
        "sentinels": deepcopy(
            parent_overlay["development"]["validation_sentinels"]
        ),
        args.mode: deepcopy(block),
    }
    parent_path = ROOT / base["parent_config"]
    execution = v31a.build_execution_config(config, _load(parent_path))
    execution["inference"]["primary_method"] = scb.PRIMARY
    execution["execution"] = deepcopy(validation["execution"])
    for name, value in validation["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    stage2_path = ROOT / base["stage2_config"]
    base_dgp_path = ROOT / base["base_dgp_config"]
    stage4_path = ROOT / base["stage4_config"]
    stage2 = _load(stage2_path)
    base_dgp = _load(base_dgp_path)
    stage4 = _load(stage4_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)

    output_root = ROOT / validation["output_directory"]
    candidate_name = (
        "validation_smoke_candidate" if args.mode == "smoke" else "validation_candidate"
    )
    candidate_dir = output_root / candidate_name
    candidate_manifest_path = candidate_dir / "run_manifest.json"
    candidate_manifest = _load(candidate_manifest_path)
    candidate_integrity = _load(candidate_dir / "v31b_validation_integrity.json")
    if not bool(candidate_integrity["integrity_pass"]):
        raise AssertionError("candidate integrity did not pass")
    expected_tasks = int(block["sentinel_limit"]) * int(block["replications"])
    if int(candidate_manifest["tasks"]) != expected_tasks:
        raise AssertionError("candidate task count does not match companion block")
    if any(
        not (ROOT / relative).is_file()
        or _sha256(ROOT / relative) != expected
        for relative, expected in candidate_manifest["output_sha256"].items()
    ):
        raise AssertionError("candidate output hashes changed")
    if any(
        not (ROOT / relative).is_file()
        or _sha256(ROOT / relative) != expected
        for relative, expected in candidate_manifest["checkpoint_sha256"].items()
    ):
        raise AssertionError("candidate checkpoint hashes changed")

    candidate_checkpoints: dict[str, dict[str, Any]] = {}
    for relative in candidate_manifest["checkpoint_sha256"]:
        with gzip.open(ROOT / relative, "rt", encoding="utf-8") as handle:
            envelope = json.load(handle)
        candidate_checkpoints[str(envelope["task_id"])] = envelope["result"]

    cells = {str(row["cell_id"]): row for row in parent_overlay["effect_cells"]}
    profiles = {
        str(row["name"]): row for row in parent_overlay["source_profiles"]
    }
    sentinels = parent_overlay["development"]["validation_sentinels"][
        : int(block["sentinel_limit"])
    ]
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
        for replication in range(int(block["replications"])):
            task_id = f"v{sentinel_index:02d}_r{replication:03d}"
            if task_id not in candidate_checkpoints:
                raise AssertionError(f"candidate checkpoint missing {task_id}")
            records.append(
                (
                    task_id,
                    (
                        execution,
                        block,
                        stage2,
                        base_dgp,
                        parent_source,
                        sentinel,
                        sentinel_index,
                        cells[str(sentinel["effect_cell"])],
                        profiles[str(sentinel["source_profile"])],
                        replication,
                        candidate_checkpoints[task_id],
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    code_paths = [
        runner_path,
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
    ]
    config_hash = _combined_hash([validation_path, parent_overlay_path])
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = (
        ROOT / validation["checkpointing"]["companion_directory"] / args.mode
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected = {"inference": [], "refits": [], "integrity": []}
    task_times: dict[str, float] = {}
    pending = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = _read_checkpoint(
                checkpoint, task_id, config_hash, code_hash
            )
            for name in collected:
                collected[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    workers = int(execution["execution"]["workers"])
    started = time.time()
    print(
        f"V3.1B validation companion {args.mode}: tasks={len(records)}, "
        f"resumed={resumed}, pending={len(pending)}, methods=2, "
        f"refits/method/task={2 * int(block['delete_groups'])}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_run, record): record[0] for record in pending
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    result,
                    elapsed,
                    config_hash,
                    code_hash,
                )
                for name in collected:
                    collected[name].extend(result[name])
                task_times[task_id] = elapsed
                print(
                    f"V3.1B validation companion {args.mode} completed "
                    f"{resumed + completed}/{len(records)}; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    elapsed = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("companion checkpoint count incomplete")

    output_name = (
        "validation_smoke_companion" if args.mode == "smoke" else "validation_companion"
    )
    output_dir = output_root / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    inference = pd.DataFrame(collected["inference"]).sort_values(
        ["sentinel_id", "replication", "method"]
    )
    refits = pd.DataFrame(collected["refits"]).sort_values(
        ["sentinel_id", "replication", "method", "deleted_source", "deleted_group"]
    )
    integrity_rows = pd.DataFrame(collected["integrity"]).sort_values(
        ["sentinel_id", "replication"]
    )
    candidate_inference = pd.read_csv(
        candidate_dir / "v31b_validation_inference.csv"
    )
    candidate_refits = pd.read_csv(candidate_dir / "v31b_validation_refits.csv")
    risk = _build_risk_summary(candidate_inference, inference, candidate_refits)

    expected_refits = expected_tasks * 2 * int(block["delete_groups"]) * 2
    semantic_columns = [
        "source_transition_rows",
        "source_basis_rows",
        "effect_evaluation_source_rows",
        "nonconverged_q_fits",
        "oracle_u_use",
        "evaluation_outcome_access",
        "target_only_source_outcome_rows",
        "binary_weight_violations",
        "target_weight_violations",
    ]
    semantic = {
        name: int(integrity_rows[name].sum()) for name in semantic_columns
    }
    checks = {
        "task_count": len(integrity_rows) == expected_tasks,
        "inference_count": len(inference) == expected_tasks * 2,
        "refit_count": len(refits) == expected_refits,
        "method_set": set(inference["method"]) == {METHOD_BINARY, METHOD_TARGET},
        "unique_inference_keys": not inference.duplicated(
            ["sentinel_id", "replication", "method"]
        ).any(),
        "unique_refit_keys": not refits.duplicated(
            ["sentinel_id", "replication", "method", "deleted_source", "deleted_group"]
        ).any(),
        "semantic_zero": sum(semantic.values()) == 0,
        "weights_valid": bool(
            inference["source_outcome_weight"].isin([0.0, 1.0]).all()
            and refits["source_outcome_weight"].isin([0.0, 1.0]).all()
        ),
        "candidate_integrity": bool(candidate_integrity["integrity_pass"]),
        "aggregate_only": True,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    integrity = {
        "stage": "V3.1B_SCB_Validation_Paired_Companion",
        "mode": args.mode,
        "integrity_pass": bool(all(checks.values())),
        "checks": checks,
        "facts": {
            "semantic_violations": semantic,
            "tasks": expected_tasks,
            "inference_rows": len(inference),
            "refit_rows": len(refits),
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_seconds": elapsed,
        },
    }
    gate = {
        "stage": "V3.1B_SCB_Validation_Paired_Companion",
        "mode": args.mode,
        "smoke_pass": bool(args.mode == "smoke" and integrity["integrity_pass"]),
        "integrity_pass": bool(integrity["integrity_pass"]),
        "scientific_adjudication_pending": args.mode == "formal",
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    inference.to_csv(output_dir / "v31b_companion_inference.csv", index=False)
    refits.to_csv(output_dir / "v31b_companion_refits.csv", index=False)
    integrity_rows.to_csv(
        output_dir / "v31b_companion_task_integrity.csv", index=False
    )
    risk.to_csv(output_dir / "v31b_paired_risk_summary.csv", index=False)
    (output_dir / "v31b_companion_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v31b_companion_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        validation_path,
        parent_overlay_path,
        ROOT / validation["validation_addendum"],
        base_path,
        parent_path,
        stage2_path,
        base_dgp_path,
        stage4_path,
        parent_source_path,
        candidate_manifest_path,
        *code_paths,
    ]
    source_paths = list(dict.fromkeys(source_paths))
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1B_SCB_Validation_Paired_Companion",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": expected_tasks,
        "methods": [METHOD_BINARY, METHOD_TARGET],
        "refits_per_method_per_task": 2 * int(block["delete_groups"]),
        "total_companion_refits": expected_refits,
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "code_sha256": code_hash,
        "candidate_manifest_sha256": _sha256(candidate_manifest_path),
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in output_paths
        },
        "checkpoint_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
