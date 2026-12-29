#!/usr/bin/env python3
"""Run V3.1A OOA integrated confirmation with whole-pipeline refits."""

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
os.environ.setdefault(
    "MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31a-confirmation")
)
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd

from scripts import run_v31_outcome_only_auxiliary_development as core  # noqa: E402
from scripts import run_v3_confirmation_integrated as pipeline  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from scripts.validate_v31a_confirmation_design import validate  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"
FRAME_NAMES = core.FRAME_NAMES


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


def _manifest_hashes_match(path: Path, manifest: dict[str, Any]) -> bool:
    for field in ("source_sha256", "output_sha256"):
        for relative, expected in manifest.get(field, {}).items():
            candidate = ROOT / str(relative)
            if not candidate.is_file() or _sha256(candidate) != str(expected):
                return False
    return True


def _compatibility_config(
    confirmation: dict[str, Any], base: dict[str, Any]
) -> dict[str, Any]:
    config = deepcopy(base)
    config["version"] = confirmation["version"]
    config["contract"] = confirmation["contract"]
    config["target"] = confirmation["target"]
    config["candidate_name"] = confirmation["implementation_name"]
    config["candidate"] = deepcopy(confirmation["candidate"])
    config["effect_cells"] = deepcopy(confirmation["effect_confirmation"]["cells"])
    config["source_profiles"] = deepcopy(
        confirmation["source_confirmation"]["scenarios"]
    )
    config["development"] = {
        "sentinels": [
            {
                "sentinel_id": str(row["sentinel_id"]),
                "effect_cell": str(row["effect_cell"]),
                "source_profile": str(row["source_scenario"]),
            }
            for row in confirmation["integrated_confirmation"]["sentinels"]
        ]
    }
    for mode in ("smoke", "formal"):
        block = deepcopy(confirmation["integrated_confirmation"][mode])
        block["maximum_wall_minutes"] = (
            60
            if mode == "smoke"
            else int(
                confirmation["integrated_confirmation"][
                    "maximum_formal_wall_minutes"
                ]
            )
        )
        config["development"][mode] = block
    config["development_gates"] = {
        "maximum_formula_error": float(confirmation["gates"]["maximum_formula_error"]),
        "minimum_confounder_recall": 1.0,
        "maximum_harmful_exclusion": 0.0,
    }
    config["seed_offsets"] = deepcopy(confirmation["seed_offsets"])
    config["seed_stride"] = {
        "sentinel": int(confirmation["seed_stride"]["integrated_sentinel"]),
        "replication": int(confirmation["seed_stride"]["replication"]),
    }
    config["execution"] = deepcopy(confirmation["execution"])
    config["output_directory"] = confirmation["output_directory"]
    config["checkpointing"] = deepcopy(confirmation["checkpointing"])
    return config


def _required_audits(
    confirmation: dict[str, Any], mode: str
) -> dict[str, dict[str, Any]]:
    root = ROOT / confirmation["output_directory"] / "posthoc_audit"
    paths = {
        "truth": root / "truth_independent_audit.json",
        "role_smoke": root / "role_smoke_independent_recalculation.json",
        "source_smoke": root / "source_smoke_independent_recalculation.json",
        "effect_smoke": root / "effect_smoke_independent_recalculation.json",
        "q_smoke": root / "q/independent_recalculation_smoke.json",
    }
    if mode == "formal":
        paths.update(
            {
                "role_formal": root / "role_formal_independent_recalculation.json",
                "source_formal": root / "source_formal_independent_recalculation.json",
                "effect_formal": root / "effect_formal_independent_recalculation.json",
                "q_formal": root / "q/independent_recalculation_formal.json",
            }
        )
    return {name: _load(path) for name, path in paths.items()}


def _design_checks(
    config_path: Path,
    confirmation: dict[str, Any],
    config: dict[str, Any],
    execution: dict[str, Any],
    mode: str,
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
    truth_manifest_path: Path,
    truth_manifest: dict[str, Any],
) -> dict[str, bool]:
    global_design = validate(config_path)
    audits = _required_audits(confirmation, mode)
    block = config["development"][mode]
    expected = 1 if mode == "smoke" else 90
    expected_groups = 9 if mode == "smoke" else 12
    expected_n = 600 if mode == "smoke" else 1800
    target_truth = truth.loc[truth["target"].eq(TARGET)]
    checks = {
        "global_design": bool(global_design["design_pass"]),
        "required_audits": all(bool(row["audit_pass"]) for row in audits.values()),
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_manifest_hashes": _manifest_hashes_match(
            truth_manifest_path, truth_manifest
        ),
        "truth_complete": len(target_truth) == 6
        and not target_truth.duplicated("sentinel_id").any()
        and set(target_truth["sentinel_id"].astype(str))
        == {
            str(row["sentinel_id"])
            for row in confirmation["integrated_confirmation"]["sentinels"]
        },
        "candidate_fixed": config["candidate_name"]
        == "v31a_binary_gate_outcome_only_auxiliary_hnteg_fv",
        "target_fixed": config["target"] == TARGET,
        "task_budget": int(block["sentinel_limit"])
        * int(block["replications"])
        == expected,
        "sample_budget": int(block["selection_n_per_source"]) == expected_n
        and int(block["estimation_n_per_source"]) == expected_n,
        "delete_group_budget": int(block["delete_groups"]) == expected_groups,
        "multiplier_budget": int(block["multiplier_draws"])
        == (499 if mode == "smoke" else 9999),
        "whole_pipeline_refit_budget": expected * 2 * expected_groups
        == (18 if mode == "smoke" else 2160),
        "crossfit_fixed": int(execution["crossfit_folds"]) == 3,
        "checkpoint_inside_project": (
            ROOT / confirmation["checkpointing"]["directory"]
        ).resolve().is_relative_to(ROOT),
        "output_inside_project": (
            ROOT / confirmation["output_directory"]
        ).resolve().is_relative_to(ROOT),
        "downstream_closed": not any(
            bool(confirmation[name])
            for name in (
                "v31a_top_tier_methodological_candidate",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
    }
    return {name: bool(value) for name, value in checks.items()}


def _candidate_gate(
    confirmation: dict[str, Any],
    mode: str,
    performance: pd.DataFrame,
    selection: pd.DataFrame,
    integrity: dict[str, Any],
) -> dict[str, Any]:
    base = pipeline.build_gate(confirmation, mode, performance, integrity)
    expected_pass = selection["source_expected_state"].astype(str).eq("PASS")
    borrowing = selection["final_source_borrowing"].astype(bool)
    pass_rate = float(borrowing.loc[expected_pass].mean()) if expected_pass.any() else 0.0
    nonpass_rate = (
        float(borrowing.loc[~expected_pass].mean()) if (~expected_pass).any() else 0.0
    )
    gates = confirmation["gates"]
    operational = {
        "pass_borrowing_reachable": pass_rate
        >= float(gates["minimum_pass_borrowing_rate"]),
        "nonpass_zero_borrowing": nonpass_rate
        <= float(gates["maximum_nonpass_borrowing_rate"]),
    }
    operational = {name: bool(value) for name, value in operational.items()}
    d7 = bool(base.get("d7_confirmation_pass", False))
    return {
        **base,
        "stage": "V3.1A_Integrated_Confirmation_Candidate",
        "ooa_operational_checks": operational if mode == "formal" else {},
        "pass_sentinel_borrowing_rate": pass_rate,
        "nonpass_sentinel_borrowing_rate": nonpass_rate,
        "ooa_semantic_integrity_pass": bool(integrity["integrity_pass"]),
        "integrated_candidate_pre_companion_pass": bool(
            mode == "formal"
            and d7
            and integrity["integrity_pass"]
            and all(operational.values())
        ),
        "paired_target_only_pending": mode == "formal",
        "integrated_confirmation_final_pass": False,
        "top_tier_candidate_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31a_confirmation_v1.json")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit("V3.1A integrated formal requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = _load(config_path)
    base_path = ROOT / "configs/v31a_micro_reachability_v1.json"
    base = _load(base_path)
    config = _compatibility_config(confirmation, base)
    parent_path = ROOT / base["parent_config"]
    parent = _load(parent_path)
    execution = core.build_execution_config(config, parent)
    block = config["development"][args.mode]
    execution["blocks"] = {args.mode: deepcopy(block)}
    execution["execution"]["maximum_formal_wall_minutes"] = int(
        block["maximum_wall_minutes"]
    )
    for name, value in confirmation["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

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
    oracle_roles = pd.read_csv(oracle_path)

    output_root = ROOT / confirmation["output_directory"]
    truth_path = output_root / "truth/integrated_truth.csv"
    truth_integrity_path = output_root / "truth/integrated_truth_integrity.json"
    truth_manifest_path = output_root / "truth/integrated_truth_manifest.json"
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)
    design = _design_checks(
        config_path,
        confirmation,
        config,
        execution,
        args.mode,
        truth,
        truth_integrity,
        truth_manifest_path,
        truth_manifest,
    )
    if not all(design.values()):
        failed = [name for name, value in design.items() if not value]
        raise AssertionError(f"V3.1A integrated design failed: {failed}")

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
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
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
                        oracle_roles.to_dict("records"),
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
                        truth_index.loc[str(sentinel["sentinel_id"])].to_dict(),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    code_paths = [
        runner_path,
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
    ]
    config_sources = [
        config_path,
        ROOT / confirmation["contract"],
        output_root / "design/design_validation.json",
        output_root / "posthoc_audit/truth_independent_audit.json",
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
    ]
    config_hash = _combined_hash(config_sources)
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = (
        ROOT
        / confirmation["checkpointing"]["directory"]
        / "integrated"
        / args.mode
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in FRAME_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = core._read_checkpoint(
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
    workers = int(confirmation["execution"]["workers"])
    print(
        f"V3.1A integrated {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, refits/task={2 * int(block['delete_groups'])}, "
        f"workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(core.run_task, record): record[0] for record in pending
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                core._write_checkpoint(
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
                if completed % max(1, min(2, len(pending) // 10)) == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )
    invocation_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every integrated task has a validated checkpoint")
    effective_seconds = max(invocation_seconds, float(sum(task_times.values()) / workers))

    output_dir = output_root / "integrated" / args.mode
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
        frame.to_csv(
            output_dir / f"v31a_confirmation_integrated_{name}.csv", index=False
        )
    performance = core._performance(frames["inference"])
    selection_summary = pipeline.build_selection_summary(
        frames["selection"], frames["refits"]
    )
    integrity = core._integrity(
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
    gate = _candidate_gate(
        confirmation, args.mode, performance, frames["selection"], integrity
    )
    performance.to_csv(
        output_dir / "v31a_confirmation_integrated_performance.csv", index=False
    )
    selection_summary.to_csv(
        output_dir / "v31a_confirmation_integrated_selection_summary.csv",
        index=False,
    )
    integrity_path = output_dir / "v31a_confirmation_integrated_integrity.json"
    gate_path = output_dir / "v31a_confirmation_integrated_gate.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        *config_sources,
        base_path,
        parent_path,
        stage2_path,
        stage1_path,
        role_path,
        oracle_path,
        dgp_path,
        stage4_path,
        stage4b_path,
        parent_source_path,
        observation_path,
        *code_paths,
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1A_Integrated_Confirmation",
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
        "formal_runtime_authorized": bool(
            args.mode != "formal" or args.authorize_formal
        ),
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
