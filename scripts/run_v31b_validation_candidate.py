#!/usr/bin/env python3
"""Run the frozen V3.1B SCB validation candidate.

The validation matrix and seed domains were frozen after tau selection and
before validation results.  This runner reuses the already audited whole-
pipeline SCB callbacks without editing them.  Smoke and formal checkpoints are
kept separate; the formal mode additionally requires an explicit command-line
authorization flag.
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

import pandas as pd

from scripts import run_v31_outcome_only_auxiliary_development as v31a
from scripts import run_v31b_scb_development as scb
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util


TARGET = "fixed_delta_2_minus_delta_0.5"
PRIMARY = scb.PRIMARY
FRAME_NAMES = scb.FRAME_NAMES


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


def _validation_design_checks(
    validation: dict[str, Any],
    parent_overlay: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    mode: str,
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
    truth_manifest: dict[str, Any],
    design: dict[str, Any],
) -> dict[str, bool]:
    evidence = validation["selection_evidence"]
    evidence_hashes = {
        "adjudication": _sha256(ROOT / evidence["adjudication"]),
        "independent_audit": _sha256(ROOT / evidence["independent_audit"]),
        "manifest": _sha256(ROOT / evidence["manifest"]),
    }
    expected_evidence = {
        "adjudication": evidence["adjudication_sha256"],
        "independent_audit": evidence["independent_audit_sha256"],
        "manifest": evidence["manifest_sha256"],
    }
    adjudication = _load(evidence["adjudication"])
    audit = _load(evidence["independent_audit"])
    frozen_parent_match = all(
        (ROOT / relative).is_file() and _sha256(ROOT / relative) == expected
        for relative, expected in validation["frozen_parent_sha256"].items()
    )
    output_hash_match = all(
        (ROOT / relative).is_file() and _sha256(ROOT / relative) == expected
        for relative, expected in truth_manifest["output_sha256"].items()
    )

    validation_cells = [
        row for row in parent_overlay["effect_cells"] if row["matrix"] == "validation"
    ]
    validation_profiles = [
        row
        for row in parent_overlay["source_profiles"]
        if row["matrix"] == "validation"
    ]
    sentinels = parent_overlay["development"]["validation_sentinels"]
    maximum_seed = (
        int(block["random_seed"])
        + (int(block["sentinel_limit"]) - 1)
        * int(execution["seed_stride"]["sentinel"])
        + (int(block["replications"]) - 1)
        * int(execution["seed_stride"]["replication"])
        + max(map(int, execution["seed_offsets"].values()))
    )
    expected_tasks = 1 if mode == "smoke" else 48
    expected_groups = 9 if mode == "smoke" else 12
    checks = {
        "frozen_design_validation": bool(design["design_validation_pass"]),
        "frozen_parent_hashes": frozen_parent_match,
        "selection_evidence_hashes": evidence_hashes == expected_evidence,
        "selection_adjudication_pass": bool(adjudication["tau_selection_pass"])
        and bool(adjudication["validation_open"]),
        "selection_independent_audit_pass": bool(audit["audit_pass"]),
        "selected_tau_identity": float(validation["selected_tau"])
        == float(adjudication["selected_tau"])
        == float(audit["facts"]["recomputed_selected_tau"]),
        "selected_tau_in_grid": float(validation["selected_tau"])
        in set(map(float, parent_overlay["candidate"]["tau_candidates"])),
        "truth_integrity": bool(truth_integrity["integrity_pass"])
        and output_hash_match,
        "truth_complete": len(
            truth.loc[
                truth["target"].eq(TARGET)
                & truth["sentinel_id"].isin(
                    {str(row["sentinel_id"]) for row in sentinels}
                )
            ]
        )
        == 6,
        "two_by_three_validation_matrix": len(validation_cells) == 2
        and len(validation_profiles) == 3
        and len(sentinels) == 6,
        "candidate_exact": parent_overlay["candidate_name"] == PRIMARY,
        "target_fixed": execution["inference"]["target"] == TARGET,
        "three_fold_crossfit": int(execution["crossfit_folds"]) == 3,
        "mode_known": mode in {"smoke", "formal"},
        "task_budget": int(block["sentinel_limit"])
        * int(block["replications"])
        == expected_tasks,
        "delete_group_budget": int(block["delete_groups"]) == expected_groups,
        "seeds_uint32": maximum_seed < 2**32,
        "checkpoint_inside_project": (
            ROOT / validation["checkpointing"]["candidate_directory"]
        )
        .resolve()
        .is_relative_to(ROOT),
        "output_inside_project": (ROOT / validation["output_directory"])
        .resolve()
        .is_relative_to(ROOT),
        "downstream_closed": not any(
            bool(validation[name])
            for name in (
                "confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
    }
    return {name: bool(value) for name, value in checks.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31b_validation_v1.json")
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit(
            "V3.1B formal validation requires explicit --authorize-formal"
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
    block["tau"] = float(validation["selected_tau"])
    config["development"] = {
        "sentinels": deepcopy(
            parent_overlay["development"]["validation_sentinels"]
        ),
        args.mode: deepcopy(block),
    }

    parent_path = ROOT / base["parent_config"]
    parent = _load(parent_path)
    execution = v31a.build_execution_config(config, parent)
    execution["inference"]["primary_method"] = PRIMARY
    execution["execution"] = deepcopy(validation["execution"])
    execution["execution"]["maximum_formal_wall_minutes"] = int(
        block["maximum_wall_minutes"]
    )
    execution["scb_tau"] = float(validation["selected_tau"])
    execution["scb_support_thresholds"] = deepcopy(
        parent_overlay["support_thresholds"]
    )
    for name, value in validation["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    stage2_path = ROOT / base["stage2_config"]
    stage1_path = ROOT / base["stage1_config"]
    role_path = ROOT / base["role_threshold_config"]
    oracle_path = ROOT / base["oracle_roles_path"]
    base_dgp_path = ROOT / base["base_dgp_config"]
    stage4_path = ROOT / base["stage4_config"]
    stage4b_path = ROOT / base["stage4b_config"]
    stage2 = _load(stage2_path)
    stage1 = _load(stage1_path)
    role_config = _load(role_path)
    base_dgp = _load(base_dgp_path)
    stage4 = _load(stage4_path)
    stage4b = _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle_roles = pd.read_csv(oracle_path)

    output_root = ROOT / validation["output_directory"]
    design_path = output_root / "design/design_validation.json"
    truth_path = output_root / "truth/v31b_truth.csv"
    truth_integrity_path = output_root / "truth/v31b_truth_integrity.json"
    truth_manifest_path = output_root / "truth/run_manifest.json"
    design_report = _load(design_path)
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)
    design = _validation_design_checks(
        validation,
        parent_overlay,
        execution,
        block,
        args.mode,
        truth,
        truth_integrity,
        truth_manifest,
        design_report,
    )
    if not all(design.values()):
        failed = [name for name, value in design.items() if not value]
        raise AssertionError(f"V3.1B validation design failed: {failed}")

    cells = {str(row["cell_id"]): row for row in parent_overlay["effect_cells"]}
    profiles = {
        str(row["name"]): row for row in parent_overlay["source_profiles"]
    }
    sentinels = parent_overlay["development"]["validation_sentinels"][
        : int(block["sentinel_limit"])
    ]
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
        cell = cells[str(sentinel["effect_cell"])]
        profile = profiles[str(sentinel["source_profile"])]
        for replication in range(int(block["replications"])):
            task_id = f"v{sentinel_index:02d}_r{replication:03d}"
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
    code_paths = [
        runner_path,
        ROOT / "scripts/run_v31b_scb_development.py",
        ROOT / "src/estimation/v31b_safety_continuous_borrowing.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
    ]
    config_hash = _combined_hash([validation_path, parent_overlay_path])
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = (
        ROOT / validation["checkpointing"]["candidate_directory"] / args.mode
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {
        name: [] for name in FRAME_NAMES
    }
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = scb._read_checkpoint(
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
        f"V3.1B validation {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, refits/task={2 * int(block['delete_groups'])}, "
        f"workers={workers}, tau={execution['scb_tau']}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(scb.run_task, record): record[0]
                for record in pending
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                scb._write_checkpoint(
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
                    f"V3.1B validation {args.mode} completed "
                    f"{resumed + completed}/{len(records)}; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    invocation_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every V3.1B validation task has a checkpoint")
    effective_seconds = max(
        invocation_seconds, float(sum(task_times.values()) / workers)
    )

    output_name = (
        "validation_smoke_candidate" if args.mode == "smoke" else "validation_candidate"
    )
    output_dir = output_root / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_preference = [
        "sentinel_id",
        "replication",
        "component",
        "channel",
        "decision_time",
        "variable",
        "architecture",
        "stage",
        "row_type",
        "fold",
        "deleted_source",
        "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v31b_validation_{name}.csv", index=False)

    performance = scb._performance(frames["inference"])
    selection_summary = scb.pipeline.build_selection_summary(
        frames["selection"], frames["refits"]
    )
    integrity = scb._integrity(
        parent_overlay, execution, block, frames, design, effective_seconds
    )
    integrity["facts"].update(
        {
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_seconds": invocation_seconds,
            "validation_overlay_sha256": _sha256(validation_path),
            "parent_overlay_sha256": _sha256(parent_overlay_path),
        }
    )
    overall = performance.loc[performance["group_type"].eq("overall")].iloc[0]
    gate = {
        "stage": "V3.1B_SCB_Validation_Candidate",
        "mode": args.mode,
        "selected_tau": float(validation["selected_tau"]),
        "smoke_pass": bool(args.mode == "smoke" and integrity["integrity_pass"]),
        "candidate_execution_complete": len(frames["inference"]) == len(records),
        "integrity_pass": bool(integrity["integrity_pass"]),
        "descriptive_metrics_only": {
            "tasks": int(overall["tasks"]),
            "finite_v_coverage": float(overall["finite_v_coverage"]),
            "sd_to_mean_se": float(overall["sd_to_se_ratio"]),
            "bias": float(overall["bias"]),
            "rmse": float(
                (
                    frames["inference"]["error"].astype(float).pow(2).mean()
                )
                ** 0.5
            ),
        },
        "scientific_adjudication_pending": args.mode == "formal",
        "paired_companion_pending": args.mode == "formal",
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    performance.to_csv(
        output_dir / "v31b_validation_performance.csv", index=False
    )
    selection_summary.to_csv(
        output_dir / "v31b_validation_selection_summary.csv", index=False
    )
    (output_dir / "v31b_validation_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v31b_validation_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        validation_path,
        ROOT / validation["validation_addendum"],
        parent_overlay_path,
        ROOT / parent_overlay["contract"],
        ROOT / parent_overlay["root_cause_analysis"],
        ROOT / validation["selection_evidence"]["adjudication"],
        ROOT / validation["selection_evidence"]["independent_audit"],
        ROOT / validation["selection_evidence"]["manifest"],
        base_path,
        parent_path,
        stage2_path,
        stage1_path,
        role_path,
        oracle_path,
        base_dgp_path,
        stage4_path,
        stage4b_path,
        parent_source_path,
        observation_path,
        design_path,
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
        *code_paths,
    ]
    source_paths = list(dict.fromkeys(source_paths))
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1B_SCB_Validation_Candidate",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": invocation_seconds,
        "effective_resource_seconds": effective_seconds,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": len(records),
        "tau": float(execution["scb_tau"]),
        "whole_pipeline_refits_per_task": 2 * int(block["delete_groups"]),
        "total_whole_pipeline_refits": len(records)
        * 2
        * int(block["delete_groups"]),
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "validation_overlay_sha256": _sha256(validation_path),
        "parent_overlay_sha256": _sha256(parent_overlay_path),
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
