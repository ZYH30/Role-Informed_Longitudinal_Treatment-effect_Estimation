#!/usr/bin/env python3
"""Paired target-only companion for the frozen V3.1A I-block confirmation."""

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
os.environ.setdefault(
    "MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31a-confirmation")
)
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd

from scripts import run_v31_outcome_only_auxiliary_development as core  # noqa: E402
from scripts import run_v31a_confirmation_integrated as integrated  # noqa: E402
from scripts import run_v31a_target_only_companion as companion  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"
ADDENDUM = ROOT / "V3_1A_CONFIRMATION_I_COMPANION_ADDENDUM.md"
BOOTSTRAP_SEED = 4_170_000_001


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


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _write_checkpoint(
    path: Path,
    task_id: str,
    row: dict[str, Any],
    elapsed: float,
    config_hash: str,
    code_hash: str,
) -> None:
    envelope = {
        "schema": "v31a_confirmation_target_only_aggregate_v1",
        "task_id": task_id,
        "config_sha256": config_hash,
        "code_sha256": code_hash,
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "task_elapsed_seconds": float(elapsed),
        "row": row,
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
        == "v31a_confirmation_target_only_aggregate_v1",
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "code": envelope.get("code_sha256") == code_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid target-only checkpoint {path}: {failed}")
    return dict(envelope["row"]), float(envelope["task_elapsed_seconds"])


def _comparison(
    candidate: pd.DataFrame,
    target_only: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["sentinel_id", "replication"]
    candidate_columns = keys + [
        "base_seed",
        "effect_cell",
        "source_scenario",
        "source_expected_state",
        "mechanism_group",
        "truth",
        "estimate",
        "error",
        "selected_architecture",
        "source_gate_state",
        "final_source_borrowing",
    ]
    candidate_frame = candidate[candidate_columns].rename(
        columns={
            column: f"candidate_{column}"
            for column in candidate_columns
            if column not in keys
        }
    )
    target_columns = keys + [
        "base_seed",
        "effect_cell",
        "source_scenario",
        "truth",
        "target_only_estimate",
        "target_only_error",
        "selected_architecture",
        "source_gate_state",
        "full_candidate_borrowing_decision",
        "include_precision_s",
        "source_component_signature",
        "role_signature",
        "target_only_q_folds",
        "target_only_source_transition_rows",
        "target_only_source_basis_rows",
        "target_only_outcome_source_rows",
        "target_only_evaluation_source_rows",
        "target_only_nonconverged_fits",
        "target_only_oracle_use",
        "target_only_outcome_access",
    ]
    target_frame = target_only[target_columns].rename(
        columns={
            "base_seed": "target_only_base_seed",
            "effect_cell": "target_only_effect_cell",
            "source_scenario": "target_only_source_scenario",
            "truth": "target_only_truth",
            "selected_architecture": "target_only_selected_architecture",
            "source_gate_state": "target_only_source_gate_state",
            "full_candidate_borrowing_decision": "target_only_replayed_borrowing_decision",
            "include_precision_s": "target_only_include_precision_s",
            "source_component_signature": "target_only_source_component_signature",
            "role_signature": "target_only_role_signature",
        }
    )
    selection_columns = keys + [
        "base_seed",
        "effect_cell",
        "source_scenario",
        "source_expected_state",
        "selected_architecture",
        "source_gate_state",
        "final_source_borrowing",
        "include_precision_s",
        "source_component_signature",
        "role_signature",
    ]
    stored = selection[selection_columns].rename(
        columns={
            column: f"stored_{column}"
            for column in selection_columns
            if column not in keys
        }
    )
    result = candidate_frame.merge(target_frame, on=keys, validate="one_to_one")
    result = result.merge(stored, on=keys, validate="one_to_one")
    result["candidate_squared_error"] = np.square(result["candidate_error"])
    result["target_only_squared_error"] = np.square(result["target_only_error"])
    return result.sort_values(keys).reset_index(drop=True)


def _summary_row(group_type: str, group: str, frame: pd.DataFrame) -> dict[str, Any]:
    candidate_rmse = float(np.sqrt(frame["candidate_squared_error"].mean()))
    target_rmse = float(np.sqrt(frame["target_only_squared_error"].mean()))
    ratio = float(candidate_rmse / target_rmse)
    return {
        "group_type": group_type,
        "group": group,
        "tasks": int(len(frame)),
        "candidate_rmse": candidate_rmse,
        "target_only_rmse": target_rmse,
        "candidate_to_target_only_rmse_ratio": ratio,
        "relative_rmse_improvement": float(1.0 - ratio),
        "candidate_bias": float(frame["candidate_error"].mean()),
        "target_only_bias": float(frame["target_only_error"].mean()),
        "candidate_borrowing_rate": float(
            frame["candidate_final_source_borrowing"].astype(bool).mean()
        ),
    }


def build_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = [_summary_row("overall", "overall", comparison)]
    for column, group_type in (
        ("candidate_mechanism_group", "mechanism_group"),
        ("sentinel_id", "sentinel"),
    ):
        rows.extend(
            _summary_row(group_type, str(group), frame)
            for group, frame in comparison.groupby(column, sort=True)
        )
    return pd.DataFrame(rows)


def _bootstrap_row(
    group_type: str,
    group: str,
    frame: pd.DataFrame,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    candidate_sum = np.zeros(draws, dtype=float)
    target_sum = np.zeros(draws, dtype=float)
    total = 0
    for _, stratum in frame.groupby("sentinel_id", sort=True):
        candidate = stratum["candidate_squared_error"].to_numpy(dtype=float)
        target = stratum["target_only_squared_error"].to_numpy(dtype=float)
        indices = rng.integers(0, len(stratum), size=(draws, len(stratum)))
        candidate_sum += candidate[indices].sum(axis=1)
        target_sum += target[indices].sum(axis=1)
        total += len(stratum)
    ratio = np.sqrt(candidate_sum / total) / np.sqrt(target_sum / total)
    improvement = 1.0 - ratio
    return {
        "group_type": group_type,
        "group": group,
        "tasks": int(len(frame)),
        "draws": int(draws),
        "seed": int(seed),
        "bootstrap_mean_relative_rmse_improvement": float(improvement.mean()),
        "bootstrap_median_relative_rmse_improvement": float(
            np.median(improvement)
        ),
        "bootstrap_ci_lower": float(np.quantile(improvement, 0.025)),
        "bootstrap_ci_upper": float(np.quantile(improvement, 0.975)),
        "bootstrap_probability_positive": float((improvement > 0.0).mean()),
        "superiority_gate_preregistered": False,
        "bootstrap_changes_gate": False,
    }


def build_bootstrap(comparison: pd.DataFrame, draws: int) -> pd.DataFrame:
    groups: list[tuple[str, str, pd.DataFrame]] = [
        ("overall", "overall", comparison)
    ]
    groups.extend(
        ("mechanism_group", str(group), frame)
        for group, frame in comparison.groupby("candidate_mechanism_group", sort=True)
    )
    groups.extend(
        ("sentinel", str(group), frame)
        for group, frame in comparison.groupby("sentinel_id", sort=True)
    )
    return pd.DataFrame(
        [
            _bootstrap_row(group_type, group, frame, draws, BOOTSTRAP_SEED + index)
            for index, (group_type, group, frame) in enumerate(groups)
        ]
    )


def build_gate(
    confirmation: dict[str, Any],
    mode: str,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    if mode == "formal":
        gates = confirmation["gates"]
        overall = summary.loc[summary["group_type"].eq("overall")].iloc[0]
        mechanisms = summary.loc[summary["group_type"].eq("mechanism_group")]
        pass_row = mechanisms.loc[mechanisms["group"].eq("PASS")].iloc[0]
        sentinels = summary.loc[summary["group_type"].eq("sentinel")]
        expected_pass = comparison["candidate_source_expected_state"].eq("PASS")
        borrowing = comparison["candidate_final_source_borrowing"].astype(bool)
        metrics = {
            "overall_rmse_ratio": float(
                overall["candidate_to_target_only_rmse_ratio"]
            ),
            "pass_rmse_ratio": float(
                pass_row["candidate_to_target_only_rmse_ratio"]
            ),
            "maximum_sentinel_rmse_ratio": float(
                sentinels["candidate_to_target_only_rmse_ratio"].max()
            ),
            "pass_borrowing_rate": float(borrowing.loc[expected_pass].mean()),
            "nonpass_borrowing_rate": float(borrowing.loc[~expected_pass].mean()),
        }
        checks = {
            "overall_rmse_safety": metrics["overall_rmse_ratio"]
            <= float(gates["maximum_overall_rmse_ratio_vs_target_only"]),
            "pass_rmse_safety": metrics["pass_rmse_ratio"]
            <= float(gates["maximum_pass_rmse_ratio_vs_target_only"]),
            "sentinel_rmse_safety": metrics["maximum_sentinel_rmse_ratio"]
            <= float(gates["maximum_sentinel_rmse_ratio_vs_target_only"]),
            "nonpass_zero_borrowing": metrics["nonpass_borrowing_rate"]
            <= float(gates["maximum_nonpass_borrowing_rate"]),
            "pass_borrowing_reachable": metrics["pass_borrowing_rate"]
            >= float(gates["minimum_pass_borrowing_rate"]),
        }
    checks = {name: bool(value) for name, value in checks.items()}
    integrity_pass = bool(integrity["integrity_pass"])
    paired_pass = bool(mode == "formal" and integrity_pass and all(checks.values()))
    return {
        "stage": "V3.1A_Confirmation_Paired_Target_Only",
        "mode": mode,
        "smoke_pass": bool(mode == "smoke" and integrity_pass),
        "paired_ooa_safety_utility_pass": paired_pass,
        "integrity_pass": integrity_pass,
        "scientific_checks": checks,
        "metrics": metrics,
        "bootstrap_superiority_gate_preregistered": False,
        "bootstrap_changes_gate": False,
        "top_tier_candidate_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31a_confirmation_v1.json")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    args = parser.parse_args()
    config_path = ROOT / args.config
    confirmation = _load(config_path)
    base_path = ROOT / "configs/v31a_micro_reachability_v1.json"
    compatibility = integrated._compatibility_config(confirmation, _load(base_path))
    parent_path = ROOT / _load(base_path)["parent_config"]
    execution = core.build_execution_config(compatibility, _load(parent_path))
    block = compatibility["development"][args.mode]
    for name, value in confirmation["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    output_root = ROOT / confirmation["output_directory"]
    main_output = output_root / "integrated" / args.mode
    main_manifest_path = main_output / "run_manifest.json"
    main_gate_path = main_output / "v31a_confirmation_integrated_gate.json"
    main_integrity_path = main_output / "v31a_confirmation_integrated_integrity.json"
    main_audit_path = (
        output_root
        / "posthoc_audit"
        / f"integrated_{args.mode}_independent_recalculation.json"
    )
    main_audit = _load(main_audit_path)
    main_gate = _load(main_gate_path)
    if not bool(main_audit["audit_pass"]) or not bool(main_gate["integrity_pass"]):
        raise AssertionError("integrated candidate must pass integrity and audit first")

    stage2_path = ROOT / confirmation["stage2_config"]
    stage1_path = ROOT / confirmation["stage1_config"]
    role_path = ROOT / confirmation["role_threshold_config"]
    oracle_path = ROOT / confirmation["oracle_roles_path"]
    dgp_path = ROOT / confirmation["base_dgp_config"]
    stage4_path = ROOT / confirmation["stage4_config"]
    stage4b_path = ROOT / confirmation["stage4b_config"]
    stage2, stage1 = _load(stage2_path), _load(stage1_path)
    role_config, base_dgp = _load(role_path), _load(dgp_path)
    stage4, stage4b = _load(stage4_path), _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle = pd.read_csv(oracle_path)
    truth_path = output_root / "truth/integrated_truth.csv"
    truth = pd.read_csv(truth_path)
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
    candidate_path = main_output / "v31a_confirmation_integrated_inference.csv"
    selection_path = main_output / "v31a_confirmation_integrated_selection.csv"
    candidate = pd.read_csv(candidate_path)
    stored_selection = pd.read_csv(selection_path)

    cells = {
        str(row["cell_id"]): row
        for row in confirmation["effect_confirmation"]["cells"]
    }
    profiles = {
        str(row["name"]): row
        for row in confirmation["source_confirmation"]["scenarios"]
    }
    sentinels = confirmation["integrated_confirmation"]["sentinels"][: int(
        block["sentinel_limit"]
    )]
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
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
                        oracle.to_dict("records"),
                        base_dgp,
                        stage4,
                        stage4b,
                        parent_source,
                        observation_parent,
                        sentinel,
                        sentinel_index,
                        cells[str(sentinel["effect_cell"])],
                        profiles[str(sentinel["source_scenario"])],
                        replication,
                        float(truth_index.loc[str(sentinel["sentinel_id"]), "truth"]),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    code_paths = [
        runner_path,
        ROOT / "scripts/run_v31a_target_only_companion.py",
        ROOT / "scripts/run_v31a_confirmation_integrated.py",
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
    ]
    config_sources = [
        config_path,
        ROOT / confirmation["contract"],
        ADDENDUM,
        truth_path,
        main_manifest_path,
        main_gate_path,
        main_integrity_path,
        main_audit_path,
        candidate_path,
        selection_path,
    ]
    config_hash = _combined_hash(config_sources)
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = (
        ROOT
        / confirmation["checkpointing"]["directory"]
        / "target_only_companion"
        / args.mode
    )
    rows: list[dict[str, Any]] = []
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            row, elapsed = _read_checkpoint(
                checkpoint, task_id, config_hash, code_hash
            )
            rows.append(row)
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    workers = int(confirmation["execution"]["workers"])
    started = time.time()
    print(
        f"V3.1A target-only {args.mode}: tasks={len(records)}, "
        f"resumed={resumed}, pending={len(pending)}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(companion._run, payload): task_id
                for task_id, payload in pending
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id = futures[future]
                row, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    row,
                    elapsed,
                    config_hash,
                    code_hash,
                )
                rows.append(row)
                task_times[task_id] = elapsed
                print(
                    f"target-only completed {completed}/{len(pending)}; "
                    f"total={resumed + completed}/{len(records)}",
                    flush=True,
                )
    elapsed = float(time.time() - started)
    if len(rows) != len(records):
        raise AssertionError("target-only task count incomplete")

    target_only = pd.DataFrame(rows).sort_values(
        ["sentinel_id", "replication"]
    ).reset_index(drop=True)
    comparison = _comparison(candidate, target_only, stored_selection)
    summary = build_summary(comparison)
    draws = 499 if args.mode == "smoke" else 20_000
    bootstrap = build_bootstrap(comparison, draws)
    expected = len(records)
    semantic_columns = [
        "target_only_source_transition_rows",
        "target_only_source_basis_rows",
        "target_only_outcome_source_rows",
        "target_only_evaluation_source_rows",
        "target_only_nonconverged_fits",
        "target_only_oracle_use",
        "target_only_outcome_access",
    ]
    mismatch_columns = {
        "base_seed": comparison["candidate_base_seed"].ne(
            comparison["target_only_base_seed"]
        )
        | comparison["candidate_base_seed"].ne(comparison["stored_base_seed"]),
        "effect_cell": comparison["candidate_effect_cell"].ne(
            comparison["target_only_effect_cell"]
        )
        | comparison["candidate_effect_cell"].ne(comparison["stored_effect_cell"]),
        "source_scenario": comparison["candidate_source_scenario"].ne(
            comparison["target_only_source_scenario"]
        )
        | comparison["candidate_source_scenario"].ne(
            comparison["stored_source_scenario"]
        ),
        "expected_state": comparison["candidate_source_expected_state"].ne(
            comparison["stored_source_expected_state"]
        ),
        "architecture": comparison["candidate_selected_architecture"].ne(
            comparison["target_only_selected_architecture"]
        )
        | comparison["candidate_selected_architecture"].ne(
            comparison["stored_selected_architecture"]
        ),
        "source_gate": comparison["candidate_source_gate_state"].ne(
            comparison["target_only_source_gate_state"]
        )
        | comparison["candidate_source_gate_state"].ne(
            comparison["stored_source_gate_state"]
        ),
        "borrowing": comparison["candidate_final_source_borrowing"].astype(bool).ne(
            comparison["target_only_replayed_borrowing_decision"].astype(bool)
        )
        | comparison["candidate_final_source_borrowing"].astype(bool).ne(
            comparison["stored_final_source_borrowing"].astype(bool)
        ),
        "precision": comparison["target_only_include_precision_s"].astype(bool).ne(
            comparison["stored_include_precision_s"].astype(bool)
        ),
        "source_signature": comparison[
            "target_only_source_component_signature"
        ].ne(comparison["stored_source_component_signature"]),
        "role_signature": comparison["target_only_role_signature"].ne(
            comparison["stored_role_signature"]
        ),
    }
    mismatch_counts = {
        name: int(values.sum()) for name, values in mismatch_columns.items()
    }
    formula_errors = {
        "candidate_error_identity": float(
            np.max(
                np.abs(
                    comparison["candidate_error"]
                    - (
                        comparison["candidate_estimate"]
                        - comparison["candidate_truth"]
                    )
                )
            )
        ),
        "target_only_error_identity": float(
            np.max(
                np.abs(
                    comparison["target_only_error"]
                    - (
                        comparison["target_only_estimate"]
                        - comparison["target_only_truth"]
                    )
                )
            )
        ),
        "candidate_squared_error_identity": float(
            np.max(
                np.abs(
                    comparison["candidate_squared_error"]
                    - np.square(comparison["candidate_error"])
                )
            )
        ),
        "target_only_squared_error_identity": float(
            np.max(
                np.abs(
                    comparison["target_only_squared_error"]
                    - np.square(comparison["target_only_error"])
                )
            )
        ),
        "truth_identity": float(
            np.max(
                np.abs(
                    comparison["candidate_truth"]
                    - comparison["target_only_truth"]
                )
            )
        ),
    }
    integrity_checks = {
        "main_integrated_audit": bool(main_audit["audit_pass"]),
        "task_count": len(target_only) == len(comparison) == expected,
        "unique_tasks": not comparison.duplicated(
            ["sentinel_id", "replication"]
        ).any(),
        "selection_replay": sum(mismatch_counts.values()) == 0,
        "target_only_semantics": int(
            comparison[semantic_columns].to_numpy(dtype=int).sum()
        )
        == 0,
        "finite_estimates": bool(
            np.isfinite(
                comparison[
                    [
                        "candidate_estimate",
                        "target_only_estimate",
                        "candidate_error",
                        "target_only_error",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "formula_identity": max(formula_errors.values()) <= 1e-15,
        "three_target_only_folds": comparison["target_only_q_folds"].eq(3).all(),
        "aggregate_only": not any(
            name in comparison.columns
            for name in ("U_hidden", "outcome_probability", "g0", "g1", "g2")
        ),
    }
    integrity_checks = {
        name: bool(value) for name, value in integrity_checks.items()
    }
    integrity = {
        "stage": "V3.1A_Confirmation_Target_Only_Integrity",
        "mode": args.mode,
        "integrity_pass": bool(all(integrity_checks.values())),
        "checks": integrity_checks,
        "facts": {
            "expected_tasks": expected,
            "observed_tasks": len(comparison),
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "selection_replay_mismatches": mismatch_counts,
            "semantic_violations": {
                name: int(comparison[name].sum()) for name in semantic_columns
            },
            "formula_errors": formula_errors,
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_elapsed_seconds": elapsed,
            "patient_trajectories_written": False,
            "hidden_u_written": False,
        },
    }
    gate = build_gate(confirmation, args.mode, summary, comparison, integrity)

    output = output_root / "target_only_companion" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    task_path = output / "v31a_confirmation_target_only_tasks.csv"
    comparison_path = output / "v31a_confirmation_target_only_comparison.csv"
    summary_path = output / "v31a_confirmation_target_only_summary.csv"
    bootstrap_path = output / "v31a_confirmation_target_only_bootstrap.csv"
    integrity_path = output / "v31a_confirmation_target_only_integrity.json"
    gate_path = output / "v31a_confirmation_target_only_gate.json"
    target_only.to_csv(task_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    summary.to_csv(summary_path, index=False)
    bootstrap.to_csv(bootstrap_path, index=False)
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    output_paths = [
        task_path,
        comparison_path,
        summary_path,
        bootstrap_path,
        integrity_path,
        gate_path,
    ]
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1A_Confirmation_Paired_Target_Only",
        "mode": args.mode,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "invocation_elapsed_seconds": elapsed,
        "sum_task_seconds": float(sum(task_times.values())),
        "tasks": expected,
        "workers": workers,
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "bootstrap_draws": draws,
        "bootstrap_seed_base": BOOTSTRAP_SEED,
        "aggregate_only": True,
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "code_sha256": code_hash,
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in config_sources + code_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in output_paths
        },
        "checkpoint_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)
    if not integrity["integrity_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
