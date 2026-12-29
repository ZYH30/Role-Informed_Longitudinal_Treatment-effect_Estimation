#!/usr/bin/env python3
"""Paired target-only point-estimate companion for completed V3.1A tasks.

This script reconstructs each task from frozen seeds, reruns the same upstream
Gate/role/HN-TEG selection, and changes only the effect fit to target-only.
It is an efficiency comparator, not an alternative inferential analysis.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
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
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31a-companion"))
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_v31_outcome_only_auxiliary_development as v31  # noqa: E402
from scripts import run_v3_confirmation_integrated as pipeline  # noqa: E402
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v31_outcome_only_auxiliary import (  # noqa: E402
    crossfit_selected_q_contrast_outcome_only_auxiliary,
)
from src.estimation.v3_honest_refit_inference import apply_precision_role  # noqa: E402
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    simulate_v3_stage5b_factorial_source_dgp,
)


TARGET = "fixed_delta_2_minus_delta_0.5"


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


def _task(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        execution,
        block,
        stage2,
        stage1,
        role_config,
        oracle_records,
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
        truth,
    ) = payload
    offsets = execution["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(sentinel_index) * int(execution["seed_stride"]["sentinel"])
        + int(replication) * int(execution["seed_stride"]["replication"])
    )
    seeds = {name: base_seed + int(value) for name, value in offsets.items()}

    def simulate(n: int, seed_name: str, environment: str) -> pd.DataFrame:
        return pipeline._sanitize(
            simulate_v3_stage5b_factorial_source_dgp(
                n,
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

    selection_n = int(block["selection_n_per_source"])
    estimation_n = int(block["estimation_n_per_source"])
    selection_source = simulate(selection_n, "selection_source", "discovery")
    selection_target = simulate(selection_n, "selection_target", "test")
    estimation_target = simulate(estimation_n, "estimation_target", "test")
    observed_source = pipeline._sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_source,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, profile, "discovery"
            ),
            seeds["selection_observation_source"],
        )
    )
    observed_target = pipeline._sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_target,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, profile, "test"
            ),
            seeds["selection_observation_target"],
        )
    )
    selection_assignments = stage5c2d.fold_assignments(
        len(selection_target), int(execution["crossfit_folds"]), seeds["selection_fold"]
    )
    estimation_assignments = stage5c2d.fold_assignments(
        len(estimation_target), int(execution["crossfit_folds"]), seeds["estimation_fold"]
    )
    selection = pipeline._complete_selection(
        selection_source,
        selection_target,
        observed_source,
        observed_target,
        selection_assignments,
        profile,
        stage2,
        stage1,
        role_config,
        pd.DataFrame(oracle_records),
        stage4,
        stage4b,
        execution,
        block,
        seeds["source_multiplier"],
        seeds["role"],
        seeds["selection_q_fit"],
        seeds["behavior_fit"],
    )
    target = apply_precision_role(
        estimation_target, bool(selection["include_precision_s"])
    )
    values, diagnostic = crossfit_selected_q_contrast_outcome_only_auxiliary(
        target,
        estimation_assignments,
        None,
        0.0,
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        seeds["estimation_q_fit"],
    )
    estimate = float(values.mean())
    return {
        "sentinel_id": str(sentinel["sentinel_id"]),
        "effect_cell": str(cell["cell_id"]),
        "source_scenario": str(profile["name"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "truth": float(truth),
        "target_only_estimate": estimate,
        "target_only_error": estimate - float(truth),
        "selected_architecture": str(selection["selected_architecture"]),
        "source_gate_state": str(selection["decision"]["gate_state"]),
        "full_candidate_borrowing_decision": bool(selection["final_source_borrowing"]),
        "include_precision_s": bool(selection["include_precision_s"]),
        "source_component_signature": str(selection["source_component_signature"]),
        "role_signature": str(selection["role_signature"]),
        "target_only_q_folds": int(len(diagnostic)),
        "target_only_source_transition_rows": int(diagnostic["source_transition_rows"].sum()),
        "target_only_source_basis_rows": int(diagnostic["source_basis_rows"].sum()),
        "target_only_outcome_source_rows": int(diagnostic["outcome_source_rows"].sum()),
        "target_only_evaluation_source_rows": int(
            diagnostic["effect_evaluation_source_rows"].sum()
        ),
        "target_only_nonconverged_fits": int(
            (~diagnostic["outcome_converged"].astype(bool)).sum()
        ),
        "target_only_oracle_use": int(diagnostic["oracle_u_used"].astype(bool).sum()),
        "target_only_outcome_access": int(
            diagnostic["evaluation_outcome_columns_read"].sum()
        ),
    }


def _run(payload: tuple[Any, ...]) -> tuple[dict[str, Any], float]:
    started = time.time()
    with threadpool_limits(limits=1):
        row = _task(payload)
    return row, float(time.time() - started)


def _summary(group_type: str, group: str, data: pd.DataFrame) -> dict[str, Any]:
    candidate_rmse = float(np.sqrt(np.mean(np.square(data["candidate_error"]))))
    target_rmse = float(np.sqrt(np.mean(np.square(data["target_only_error"]))))
    return {
        "group_type": group_type,
        "group": group,
        "tasks": int(len(data)),
        "candidate_rmse": candidate_rmse,
        "target_only_rmse": target_rmse,
        "candidate_to_target_only_rmse_ratio": float(candidate_rmse / target_rmse),
        "candidate_bias": float(data["candidate_error"].mean()),
        "target_only_bias": float(data["target_only_error"].mean()),
        "candidate_borrowing_rate": float(data["final_source_borrowing"].astype(bool).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v31a_micro_reachability_v1.json"
    )
    parser.add_argument(
        "--mode", choices=["smoke", "micro", "medium"], default="micro"
    )
    args = parser.parse_args()
    config_path = ROOT / args.config
    raw_config = _load(config_path)
    config_source_paths = [config_path]
    if "base_config" in raw_config:
        base_path = ROOT / raw_config["base_config"]
        config = deepcopy(_load(base_path))
        config_source_paths.append(base_path)
        config["contract"] = raw_config["contract"]
        config["output_directory"] = raw_config["output_directory"]
        config["checkpointing"] = deepcopy(raw_config["checkpointing"])
        config["execution"] = deepcopy(raw_config["execution"])
        config["seed_stride"] = deepcopy(raw_config["seed_stride"])
        config["development"]["medium"] = deepcopy(raw_config["medium"])
        truth_path = ROOT / raw_config["truth"]["csv"]
    else:
        config = raw_config
        truth_path = ROOT / config["output_directory"] / "truth/v31a_truth.csv"
    parent_path = ROOT / config["parent_config"]
    execution = v31.build_execution_config(config, _load(parent_path))
    block = config["development"][args.mode]
    for name, value in config["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)

    stage2_path = ROOT / config["stage2_config"]
    stage1_path = ROOT / config["stage1_config"]
    role_path = ROOT / config["role_threshold_config"]
    oracle_path = ROOT / config["oracle_roles_path"]
    base_path = ROOT / config["base_dgp_config"]
    stage4_path = ROOT / config["stage4_config"]
    stage4b_path = ROOT / config["stage4b_config"]
    stage2, stage1 = _load(stage2_path), _load(stage1_path)
    role_config, base_dgp = _load(role_path), _load(base_path)
    stage4, stage4b = _load(stage4_path), _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle = pd.read_csv(oracle_path)
    output_root = ROOT / config["output_directory"]
    truth = pd.read_csv(truth_path)
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
    candidate_path = output_root / args.mode / "v31a_inference.csv"
    selection_path = output_root / args.mode / "v31a_selection.csv"
    candidate = pd.read_csv(candidate_path)
    stored_selection = pd.read_csv(selection_path)

    cells = {str(row["cell_id"]): row for row in config["effect_cells"]}
    profiles = {str(row["name"]): row for row in config["source_profiles"]}
    sentinels = config["development"]["sentinels"][: int(block["sentinel_limit"])]
    payloads = []
    for index, sentinel in enumerate(sentinels):
        for replication in range(int(block["replications"])):
            payloads.append(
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
                    index,
                    cells[str(sentinel["effect_cell"])],
                    profiles[str(sentinel["source_profile"])],
                    replication,
                    float(truth_index.loc[str(sentinel["sentinel_id"]), "truth"]),
                )
            )

    started = time.time()
    rows: list[dict[str, Any]] = []
    times: list[float] = []
    with ProcessPoolExecutor(max_workers=int(config["execution"]["workers"])) as executor:
        futures = [executor.submit(_run, payload) for payload in payloads]
        for completed, future in enumerate(as_completed(futures), start=1):
            row, elapsed = future.result()
            rows.append(row)
            times.append(elapsed)
            print(f"target-only companion {completed}/{len(payloads)}", flush=True)
    baseline = pd.DataFrame(rows).sort_values(
        ["sentinel_id", "replication"]
    ).reset_index(drop=True)
    keys = ["sentinel_id", "replication"]
    comparison = candidate.merge(baseline, on=keys, suffixes=("_candidate", "_baseline"))
    comparison = comparison.merge(
        stored_selection[
            keys
            + [
                "selected_architecture",
                "source_gate_state",
                "final_source_borrowing",
                "include_precision_s",
                "source_component_signature",
                "role_signature",
            ]
        ],
        on=keys,
        suffixes=("", "_stored"),
    )
    comparison["candidate_error"] = comparison["error"]
    comparison["candidate_squared_error"] = np.square(comparison["candidate_error"])
    comparison["target_only_squared_error"] = np.square(comparison["target_only_error"])
    selection_mismatches = int(
        (
            comparison["selected_architecture_baseline"]
            != comparison["selected_architecture"]
        ).sum()
        + (
            comparison["selected_architecture_candidate"]
            != comparison["selected_architecture"]
        ).sum()
        + (
            comparison["source_gate_state_baseline"]
            != comparison["source_gate_state"]
        ).sum()
        + (
            comparison["source_gate_state_candidate"]
            != comparison["source_gate_state"]
        ).sum()
        + (
            comparison["include_precision_s"].astype(bool)
            != comparison["include_precision_s_stored"].astype(bool)
        ).sum()
        + (
            comparison["source_component_signature"]
            != comparison["source_component_signature_stored"]
        ).sum()
        + (
            comparison["role_signature"]
            != comparison["role_signature_stored"]
        ).sum()
        + (
            comparison["full_candidate_borrowing_decision"].astype(bool)
            != comparison["final_source_borrowing_stored"].astype(bool)
        ).sum()
        + (
            comparison["final_source_borrowing"].astype(bool)
            != comparison["final_source_borrowing_stored"].astype(bool)
        ).sum()
    )
    summaries = [_summary("overall", "overall", comparison)]
    summaries.extend(
        _summary("source_profile", str(group), frame)
        for group, frame in comparison.groupby("source_scenario_candidate", sort=True)
    )
    summary = pd.DataFrame(summaries)
    semantic_columns = [
        "target_only_source_transition_rows",
        "target_only_source_basis_rows",
        "target_only_outcome_source_rows",
        "target_only_evaluation_source_rows",
        "target_only_nonconverged_fits",
        "target_only_oracle_use",
        "target_only_outcome_access",
    ]
    integrity = {
        "expected_tasks": len(payloads),
        "observed_tasks": int(len(comparison)),
        "selection_replay_mismatches": selection_mismatches,
        "semantic_violations": {
            name: int(comparison[name].sum()) for name in semantic_columns
        },
        "nonfinite_estimates": int(
            (~np.isfinite(comparison["target_only_estimate"])).sum()
        ),
        "patient_trajectories_written": False,
        "hidden_u_written": False,
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_tasks"] == integrity["expected_tasks"]
        and integrity["selection_replay_mismatches"] == 0
        and sum(integrity["semantic_violations"].values()) == 0
        and integrity["nonfinite_estimates"] == 0
    )

    output = output_root / "companion" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    comparison_path = output / "v31a_target_only_comparison.csv"
    summary_path = output / "v31a_target_only_summary.csv"
    integrity_path = output / "v31a_target_only_integrity.json"
    comparison.to_csv(comparison_path, index=False)
    summary.to_csv(summary_path, index=False)
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    runner_path = Path(__file__).resolve()
    source_paths = [
        *config_source_paths,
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
        candidate_path,
        selection_path,
        runner_path,
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
    ]
    manifest = {
        "stage": "V3.1A_Target_Only_Paired_Companion",
        "mode": args.mode,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "sum_task_seconds": float(sum(times)),
        "tasks": len(payloads),
        "workers": int(config["execution"]["workers"]),
        "aggregate_only": True,
        "package_versions": util.package_versions(),
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): _sha256(path)
            for path in (comparison_path, summary_path, integrity_path)
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"integrity": integrity, "summary": summaries}, indent=2))
    if not integrity["integrity_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
