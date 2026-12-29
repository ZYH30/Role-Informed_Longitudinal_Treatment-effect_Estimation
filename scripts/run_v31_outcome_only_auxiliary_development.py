#!/usr/bin/env python3
"""Run fresh V3.1A outcome-only-auxiliary development experiments.

The mature whole-pipeline selection/refit machinery is reused without changing
its frozen source file.  Inside every worker, only the effect-fitting callback
is replaced by the V3.1A backend, which enforces target-only transition and
target-only basis fitting.  Runtime provenance is elevated into task integrity.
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
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31a"))
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_v3_confirmation_integrated as pipeline  # noqa: E402
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v31_outcome_only_auxiliary import (  # noqa: E402
    crossfit_selected_q_contrast_outcome_only_auxiliary,
)
from src.estimation.v3_honest_refit_inference import apply_precision_role  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"
PRIMARY = "v31a_binary_gate_outcome_only_auxiliary_hnteg_fv"
FRAME_NAMES = pipeline.FRAME_NAMES
_ORIGINAL_RUN_INNER = pipeline._run_replication_inner
_ORIGINAL_REFIT_ROW = pipeline._refit_row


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


def _combined_code_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def build_execution_config(
    config: dict[str, Any], parent: dict[str, Any]
) -> dict[str, Any]:
    execution = deepcopy(parent)
    candidate = config["candidate"]
    execution["crossfit_folds"] = int(candidate["crossfit_folds"])
    execution["factorized"] = deepcopy(candidate["factorized"])
    execution["target_shift"] = {
        "deltas": list(candidate["deltas"]),
        **deepcopy(candidate["hnteg"]),
    }
    execution["blocks"] = deepcopy(config["development"])
    execution["seed_stride"] = {
        "sentinel": int(config["seed_stride"]["sentinel"]),
        "replication": int(config["seed_stride"]["replication"]),
    }
    offsets = config["seed_offsets"]
    execution["seed_offsets"] = {
        "selection_source": int(offsets["selection_source"]),
        "selection_target": int(offsets["selection_target"]),
        "estimation_source": int(offsets["estimation_source"]),
        "estimation_target": int(offsets["estimation_target"]),
        "selection_observation_source": int(offsets["selection_observation_source"]),
        "selection_observation_target": int(offsets["selection_observation_target"]),
        "role": int(offsets["role"]),
        "source_multiplier": int(offsets["source_multiplier"]),
        "selection_fold": int(offsets["selection_fold"]),
        "estimation_fold": int(offsets["estimation_fold"]),
        "selection_q_fit": int(offsets["selection_q"]),
        "estimation_q_fit": int(offsets["estimation_q"]),
        "behavior_fit": int(offsets["behavior"]),
        "selection_target_delete_group": int(offsets["target_delete_group"]),
        "selection_source_delete_group": int(offsets["source_delete_group"]),
        "estimation_target_delete_group": int(offsets["target_delete_group"]) + 100000,
        "estimation_source_delete_group": int(offsets["source_delete_group"]) + 100000,
    }
    inference = candidate["inference"]
    execution["inference"] = {
        "target": config["target"],
        "deltas": list(candidate["deltas"]),
        "alpha": float(inference["alpha"]),
        "normal_critical_value": float(inference["normal_critical_value"]),
        "primary_method": PRIMARY,
        "variance": inference["variance"],
        "finite_v_rule": inference["finite_v_rule"],
        "center": inference["center"],
        "maximum_finite_v_to_normal_width_ratio": float(
            inference["maximum_finite_v_to_normal_width_ratio"]
        ),
    }
    execution["execution"] = deepcopy(config["execution"])
    return execution


def _effect_fit(
    target: pd.DataFrame,
    source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    include_precision = bool(selection["include_precision_s"])
    target = apply_precision_role(target, include_precision)
    source = apply_precision_role(source, include_precision)
    borrow = bool(selection["final_source_borrowing"])
    source_weight = 1.0 if borrow else 0.0
    values, diagnostics = crossfit_selected_q_contrast_outcome_only_auxiliary(
        target,
        assignments,
        source if borrow else None,
        source_weight,
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )
    diagnostics = diagnostics.copy()
    diagnostics["requested_source_outcome_weight"] = source_weight
    diagnostics["v31a_backend"] = True
    return values, diagnostics


def _refit_row(
    deleted_source: str,
    group: int,
    estimate: float,
    selection: dict[str, Any],
    diagnostics: pd.DataFrame,
    full_selection: dict[str, Any],
    row_counts: dict[str, int],
) -> dict[str, Any]:
    row = _ORIGINAL_REFIT_ROW(
        deleted_source,
        group,
        estimate,
        selection,
        diagnostics,
        full_selection,
        row_counts,
    )
    weight = float(diagnostics["source_outcome_weight"].max())
    expected_weight = 1.0 if bool(selection["final_source_borrowing"]) else 0.0
    row.update(
        {
            "effect_source_transition_rows": int(
                diagnostics["source_transition_rows"].sum()
            ),
            "effect_source_basis_rows": int(diagnostics["source_basis_rows"].sum()),
            "effect_evaluation_source_rows": int(
                diagnostics["effect_evaluation_source_rows"].sum()
            ),
            "effect_outcome_source_rows": int(
                diagnostics["outcome_source_rows"].max()
            ),
            "source_outcome_weight": weight,
            "source_outcome_weight_violation": int(
                abs(weight - expected_weight) > 1e-15
                or (
                    str(selection["decision"]["gate_state"]) != "PASS"
                    and weight != 0.0
                )
            ),
            "v31a_backend_violations": int(
                (~diagnostics["v31a_backend"].astype(bool)).sum()
            ),
        }
    )
    return row


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    # Patch only within this worker call.  The saved pipeline body then reruns
    # Gate, roles, precision choice, HN-TEG, and V3.1A Q for every delete group.
    previous_effect = pipeline._effect_fit
    previous_refit = pipeline._refit_row
    pipeline._effect_fit = _effect_fit
    pipeline._refit_row = _refit_row
    try:
        result = _ORIGINAL_RUN_INNER(payload)
    finally:
        pipeline._effect_fit = previous_effect
        pipeline._refit_row = previous_refit

    full_q = pd.DataFrame(result["full_q_diagnostics"])
    refits = pd.DataFrame(result["refits"])
    selection = result["selection"][0]
    full_weight = float(full_q["source_outcome_weight"].max())
    expected_full_weight = 1.0 if bool(selection["final_source_borrowing"]) else 0.0
    semantic = {
        "source_transition_rows": int(full_q["source_transition_rows"].sum())
        + int(refits["effect_source_transition_rows"].sum()),
        "source_basis_rows": int(full_q["source_basis_rows"].sum())
        + int(refits["effect_source_basis_rows"].sum()),
        "effect_evaluation_source_rows": int(
            full_q["effect_evaluation_source_rows"].sum()
        )
        + int(refits["effect_evaluation_source_rows"].sum()),
        "source_outcome_weight_violations": int(
            abs(full_weight - expected_full_weight) > 1e-15
            or (str(selection["source_gate_state"]) != "PASS" and full_weight != 0.0)
        )
        + int(refits["source_outcome_weight_violation"].sum()),
        "v31a_backend_violations": int(
            (~full_q["v31a_backend"].astype(bool)).sum()
        )
        + int(refits["v31a_backend_violations"].sum()),
    }
    result["task_integrity"][0].update(semantic)
    return result


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_replication_inner(payload)
    return task_id, result, float(time.time() - started)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _validate_result(result: dict[str, Any], groups: int) -> None:
    pipeline._validate_checkpoint_result(result, groups)
    semantic = result["task_integrity"][0]
    required = {
        "source_transition_rows",
        "source_basis_rows",
        "effect_evaluation_source_rows",
        "source_outcome_weight_violations",
        "v31a_backend_violations",
    }
    if not required.issubset(semantic):
        raise AssertionError("V3.1A checkpoint lacks semantic provenance")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    code_hash: str,
    groups: int,
) -> None:
    _validate_result(result, groups)
    envelope = {
        "schema": "v31a_outcome_only_auxiliary_aggregate_v1",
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
    groups: int,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "schema": envelope.get("schema") == "v31a_outcome_only_auxiliary_aggregate_v1",
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "code": envelope.get("code_sha256") == code_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid V3.1A checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_result(result, groups)
    return result, float(envelope["task_elapsed_seconds"])


def _design_checks(
    config: dict[str, Any],
    execution: dict[str, Any],
    mode: str,
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
) -> dict[str, bool]:
    block = config["development"][mode]
    profiles = config["source_profiles"]
    cells = config["effect_cells"]
    smoke = config["development"]["smoke"]
    micro = config["development"]["micro"]
    smoke_hi = int(smoke["random_seed"]) + max(map(int, config["seed_offsets"].values()))
    micro_lo = int(micro["random_seed"])
    checks = {
        "contract_present": (ROOT / config["contract"]).is_file(),
        "candidate_exact": config["candidate_name"] == PRIMARY,
        "target_fixed": config["target"] == TARGET,
        "old_confirmation_not_tuned": not bool(config["old_confirmation_reused_for_tuning"]),
        "two_fresh_effect_cells": len(cells) == 2
        and {(float(x["confounding_strength"]), str(x["nonlinearity"]), float(x["positivity_strength"])) for x in cells}
        == {(1.3, "strong_nonlinear", 1.2), (1.4, "interaction_rich", 1.2)},
        "three_fresh_profiles": len(profiles) == 3
        and [float(x["target_c_mean"]) for x in profiles] == [0.15, 0.45, 1.05]
        and all(str(x["expected_state"]) == "PASS" for x in profiles),
        "six_unique_sentinels": len(config["development"]["sentinels"]) == 6
        and len({x["sentinel_id"] for x in config["development"]["sentinels"]}) == 6,
        "smoke_budget": int(smoke["replications"]) == 1
        and int(smoke["sentinel_limit"]) == 1,
        "micro_budget": int(micro["replications"]) == 2
        and int(micro["sentinel_limit"]) == 6,
        "seed_blocks_disjoint": smoke_hi < micro_lo,
        "seeds_uint32": int(micro["random_seed"])
        + 5 * int(config["seed_stride"]["sentinel"])
        + int(config["seed_stride"]["replication"])
        + max(map(int, execution["seed_offsets"].values()))
        < 2**32,
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_complete": len(truth.loc[truth["target"].eq(TARGET)]) == 6,
        "three_fold_crossfit": int(execution["crossfit_folds"]) == 3,
        "binary_source_weight": float(config["candidate"]["source_outcome_weight"]) == 1.0
        and float(config["candidate"]["fail_uncertain_source_outcome_weight"]) == 0.0,
        "checkpoint_inside_project": (
            ROOT / config["checkpointing"]["directory"]
        ).resolve().is_relative_to(ROOT),
        "output_inside_project": (ROOT / config["output_directory"]).resolve().is_relative_to(ROOT),
        "mode_known": mode in {"smoke", "micro"},
        "task_budget": int(block["sentinel_limit"]) * int(block["replications"])
        == (1 if mode == "smoke" else 12),
        "downstream_closed": not any(
            bool(config[name])
            for name in ("clinical_effect_open", "external_validation_open", "policy_open")
        ),
    }
    return {name: bool(value) for name, value in checks.items()}


def _performance(inference: pd.DataFrame) -> pd.DataFrame:
    output = pipeline.build_performance(inference)
    profile_rows = [
        pipeline._performance_row("source_profile", str(group), frame)
        for group, frame in inference.groupby("source_scenario", sort=True)
    ]
    return pd.concat([output, pd.DataFrame(profile_rows)], ignore_index=True)


def _integrity(
    config: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design: dict[str, bool],
    effective_seconds: float,
) -> dict[str, Any]:
    adapter = {"gates": {"maximum_formula_error": config["development_gates"]["maximum_formula_error"]}}
    base = pipeline.build_integrity(
        adapter, execution, block, frames, design, effective_seconds
    )
    task = frames["task_integrity"]
    semantic = {
        name: int(task[name].sum())
        for name in (
            "source_transition_rows",
            "source_basis_rows",
            "effect_evaluation_source_rows",
            "source_outcome_weight_violations",
            "v31a_backend_violations",
        )
    }
    minimum_recall = float(frames["selection"]["role_confounder_recall"].min())
    maximum_harmful = float(frames["selection"]["role_harmful_exclusion_rate"].max())
    base["facts"]["v31a_semantic_violations"] = semantic
    base["facts"]["minimum_confounder_recall"] = minimum_recall
    base["facts"]["maximum_harmful_exclusion"] = maximum_harmful
    base["checks"]["v31a_outcome_only_semantics"] = sum(semantic.values()) == 0
    base["checks"]["v31a_role_safety"] = (
        minimum_recall >= float(config["development_gates"]["minimum_confounder_recall"])
        and maximum_harmful <= float(config["development_gates"]["maximum_harmful_exclusion"])
    )
    base["integrity_pass"] = bool(all(base["checks"].values()))
    return base


def _gate(mode: str, performance: pd.DataFrame, integrity: dict[str, Any]) -> dict[str, Any]:
    overall = performance.loc[performance["group_type"].eq("overall")].iloc[0]
    return {
        "stage": "V3.1A_Outcome_Only_Auxiliary_Development",
        "mode": mode,
        "smoke_pass": bool(mode == "smoke" and integrity["integrity_pass"]),
        "micro_operational_pass": bool(mode == "micro" and integrity["integrity_pass"]),
        "integrity_pass": bool(integrity["integrity_pass"]),
        "descriptive_metrics_only": {
            "tasks": int(overall["tasks"]),
            "finite_v_coverage": float(overall["finite_v_coverage"]),
            "bias": float(overall["bias"]),
            "mean_refit_se": float(overall["mean_refit_se"]),
            "mean_refit_to_naive_se_ratio": float(overall["mean_se_ratio_vs_naive"]),
        },
        "coverage_success_claim_allowed": False,
        "medium_development_open": False,
        "scb_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v31_outcome_only_auxiliary_development_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "micro"], default="smoke")
    parser.add_argument("--authorize-micro", action="store_true")
    args = parser.parse_args()
    if args.mode == "micro" and not args.authorize_micro:
        raise SystemExit("V3.1A micro pilot requires --authorize-micro")

    config_path = ROOT / args.config
    config = _load(config_path)
    parent_path = ROOT / config["parent_config"]
    parent = _load(parent_path)
    execution = build_execution_config(config, parent)
    block = config["development"][args.mode]
    execution["execution"]["maximum_formal_wall_minutes"] = int(
        block["maximum_wall_minutes"]
    )
    for name, value in config["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    stage2_path = ROOT / config["stage2_config"]
    stage1_path = ROOT / config["stage1_config"]
    role_path = ROOT / config["role_threshold_config"]
    oracle_path = ROOT / config["oracle_roles_path"]
    base_path = ROOT / config["base_dgp_config"]
    stage4_path = ROOT / config["stage4_config"]
    stage4b_path = ROOT / config["stage4b_config"]
    stage2 = _load(stage2_path)
    stage1 = _load(stage1_path)
    role_config = _load(role_path)
    base_dgp = _load(base_path)
    stage4 = _load(stage4_path)
    stage4b = _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle_roles = pd.read_csv(oracle_path)

    output_root = ROOT / config["output_directory"]
    truth_path = output_root / "truth/v31a_truth.csv"
    truth_integrity_path = output_root / "truth/v31a_truth_integrity.json"
    truth_manifest_path = output_root / "truth/run_manifest.json"
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)
    if any(
        _sha256(ROOT / relative) != expected
        for relative, expected in truth_manifest["output_sha256"].items()
    ):
        raise AssertionError("V3.1A truth output hashes changed")
    design = _design_checks(config, execution, args.mode, truth, truth_integrity)
    if not all(design.values()):
        raise AssertionError(
            f"V3.1A design validation failed: {[k for k, v in design.items() if not v]}"
        )

    cells = {str(row["cell_id"]): row for row in config["effect_cells"]}
    profiles = {str(row["name"]): row for row in config["source_profiles"]}
    sentinels = config["development"]["sentinels"][: int(block["sentinel_limit"])]
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
        cell = cells[str(sentinel["effect_cell"])]
        profile = profiles[str(sentinel["source_profile"])]
        for replication in range(int(block["replications"])):
            task_id = f"s{sentinel_index:02d}_r{replication:03d}"
            records.append(
                (
                    task_id,
                    (
                        execution,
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
                        sentinel,
                        sentinel_index,
                        cell,
                        profile,
                        replication,
                        truth_index.loc[str(sentinel["sentinel_id"])].to_dict(),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    backend_path = ROOT / "src/estimation/v31_outcome_only_auxiliary.py"
    pipeline_path = ROOT / "scripts/run_v3_confirmation_integrated.py"
    code_paths = [runner_path, backend_path, pipeline_path]
    config_hash = _sha256(config_path)
    code_hash = _combined_code_hash(code_paths)
    checkpoint_dir = ROOT / config["checkpointing"]["directory"] / args.mode
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in FRAME_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = _read_checkpoint(
                checkpoint,
                task_id,
                config_hash,
                code_hash,
                int(block["delete_groups"]),
            )
            for name in FRAME_NAMES:
                collected[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(execution["execution"]["workers"])
    print(
        f"V3.1A {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, refits/task={2 * int(block['delete_groups'])}, "
        f"workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    result,
                    elapsed,
                    config_hash,
                    code_hash,
                    int(block["delete_groups"]),
                )
                for name in FRAME_NAMES:
                    collected[name].extend(result[name])
                task_times[task_id] = elapsed
                print(
                    f"V3.1A {args.mode} completed {resumed + completed}/{len(records)}; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    invocation_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every V3.1A task has a validated checkpoint")
    effective_seconds = max(invocation_seconds, float(sum(task_times.values()) / workers))

    output_dir = output_root / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_preference = [
        "sentinel_id", "replication", "component", "channel", "decision_time",
        "variable", "architecture", "stage", "row_type", "fold",
        "deleted_source", "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v31a_{name}.csv", index=False)

    performance = _performance(frames["inference"])
    selection_summary = pipeline.build_selection_summary(
        frames["selection"], frames["refits"]
    )
    integrity = _integrity(
        config, execution, block, frames, design, effective_seconds
    )
    integrity["facts"].update(
        {
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_seconds": invocation_seconds,
        }
    )
    gate = _gate(args.mode, performance, integrity)
    performance.to_csv(output_dir / "v31a_performance.csv", index=False)
    selection_summary.to_csv(output_dir / "v31a_selection_summary.csv", index=False)
    integrity_path = output_dir / "v31a_integrity.json"
    gate_path = output_dir / "v31a_gate.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / config["contract"],
        parent_path,
        stage2_path,
        stage1_path,
        role_path,
        oracle_path,
        base_path,
        stage4_path,
        stage4b_path,
        parent_source_path,
        observation_path,
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
        *code_paths,
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1A_Outcome_Only_Auxiliary_Development",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": invocation_seconds,
        "effective_resource_seconds": effective_seconds,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": len(records),
        "whole_pipeline_refits_per_task": 2 * int(block["delete_groups"]),
        "total_whole_pipeline_refits": len(records) * 2 * int(block["delete_groups"]),
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "micro_authorized": bool(args.mode != "micro" or args.authorize_micro),
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "code_sha256": code_hash,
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
