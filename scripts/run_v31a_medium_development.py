#!/usr/bin/env python3
"""Run the frozen 48-task V3.1A medium development matrix."""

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
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31a-medium"))
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd

from scripts import run_v31_outcome_only_auxiliary_development as core  # noqa: E402
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402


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


def _resolved_config(
    overlay: dict[str, Any], base: dict[str, Any]
) -> dict[str, Any]:
    config = deepcopy(base)
    config["version"] = overlay["version"]
    config["frozen_at"] = overlay["frozen_at"]
    config["contract"] = overlay["contract"]
    config["output_directory"] = overlay["output_directory"]
    config["checkpointing"] = deepcopy(overlay["checkpointing"])
    config["execution"] = deepcopy(overlay["execution"])
    config["seed_stride"] = deepcopy(overlay["seed_stride"])
    config["development"]["medium"] = deepcopy(overlay["medium"])
    config["development_gates"] = {
        **config["development_gates"],
        "maximum_formula_error": float(overlay["gates"]["maximum_formula_error"]),
        "minimum_confounder_recall": float(
            overlay["gates"]["minimum_confounder_recall"]
        ),
        "maximum_harmful_exclusion": float(
            overlay["gates"]["maximum_harmful_exclusion"]
        ),
    }
    config["candidate"]["inference"]["maximum_finite_v_to_normal_width_ratio"] = float(
        overlay["gates"]["maximum_finite_v_to_normal_width_ratio"]
    )
    return config


def _design_checks(
    overlay_path: Path,
    overlay: dict[str, Any],
    base_path: Path,
    base: dict[str, Any],
    execution: dict[str, Any],
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
) -> dict[str, bool]:
    block = overlay["medium"]
    prerequisite = overlay["prerequisites"]
    micro_audit_path = ROOT / prerequisite["micro_audit"]
    companion_audit_path = ROOT / prerequisite["companion_audit"]
    micro_audit = _load(micro_audit_path)
    companion_audit = _load(companion_audit_path)
    truth_block = overlay["truth"]
    truth_paths = {
        "csv": ROOT / truth_block["csv"],
        "integrity": ROOT / truth_block["integrity"],
        "manifest": ROOT / truth_block["manifest"],
    }
    maximum_seed = (
        int(block["random_seed"])
        + 5 * int(overlay["seed_stride"]["sentinel"])
        + 7 * int(overlay["seed_stride"]["replication"])
        + max(map(int, execution["seed_offsets"].values()))
    )
    checks = {
        "overlay_frozen": overlay["version"].startswith("v3.1a.2-medium-development"),
        "contract_present": (ROOT / overlay["contract"]).is_file(),
        "base_hash": _sha256(base_path) == overlay["base_config_sha256"],
        "micro_audit_hash": _sha256(micro_audit_path)
        == prerequisite["micro_audit_sha256"],
        "companion_audit_hash": _sha256(companion_audit_path)
        == prerequisite["companion_audit_sha256"],
        "micro_audit_pass": bool(micro_audit["audit_pass"]),
        "companion_audit_pass": bool(companion_audit["audit_pass"]),
        "truth_csv_hash": _sha256(truth_paths["csv"])
        == truth_block["csv_sha256"],
        "truth_integrity_hash": _sha256(truth_paths["integrity"])
        == truth_block["integrity_sha256"],
        "truth_manifest_hash": _sha256(truth_paths["manifest"])
        == truth_block["manifest_sha256"],
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_complete": len(truth.loc[truth["target"].eq(TARGET)]) == 6,
        "target_fixed": base["target"] == TARGET,
        "candidate_fixed": base["candidate_name"]
        == "v31a_binary_gate_outcome_only_auxiliary_hnteg_fv",
        "task_budget": int(block["sentinel_limit"]) == 6
        and int(block["replications"]) == 8
        and int(block["sentinel_limit"]) * int(block["replications"]) == 48,
        "sample_budget": int(block["selection_n_per_source"]) == 1500
        and int(block["estimation_n_per_source"]) == 1500,
        "refit_budget": int(block["delete_groups"]) == 12
        and 48 * 2 * int(block["delete_groups"]) == 1152,
        "multiplier_budget": int(block["multiplier_draws"]) == 4999,
        "wall_budget": int(block["maximum_wall_minutes"]) == 240,
        "crossfit_fixed": int(execution["crossfit_folds"]) == 3,
        "seed_uint32": maximum_seed < 2**32,
        "seed_after_micro": int(block["random_seed"]) > 3845111512,
        "checkpoint_inside_project": (
            ROOT / overlay["checkpointing"]["directory"]
        ).resolve().is_relative_to(ROOT),
        "output_inside_project": (
            ROOT / overlay["output_directory"]
        ).resolve().is_relative_to(ROOT),
        "downstream_closed": not any(
            bool(overlay[name])
            for name in (
                "confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "overlay_path_inside_project": overlay_path.resolve().is_relative_to(ROOT),
    }
    return {name: bool(value) for name, value in checks.items()}


def _candidate_gate(
    overlay: dict[str, Any], performance: pd.DataFrame, integrity: dict[str, Any]
) -> dict[str, Any]:
    gates = overlay["gates"]
    overall = performance.loc[performance["group_type"].eq("overall")].iloc[0]
    profiles = performance.loc[performance["group_type"].eq("source_profile")]
    metrics = {
        "overall_coverage": float(overall["finite_v_coverage"]),
        "overall_sd_to_se": float(overall["sd_to_se_ratio"]),
        "minimum_profile_sd_to_se": float(profiles["sd_to_se_ratio"].min()),
        "maximum_profile_sd_to_se": float(profiles["sd_to_se_ratio"].max()),
        "maximum_bias_to_se": float(
            max(
                float(overall["absolute_bias_to_mean_se"]),
                float(profiles["absolute_bias_to_mean_se"].max()),
            )
        ),
        "refit_to_naive_se_ratio": float(overall["mean_se_ratio_vs_naive"]),
        "source_borrowing_rate": float(overall["source_borrowing_rate"]),
    }
    scientific = {
        "overall_coverage": float(gates["overall_coverage_lower"])
        <= metrics["overall_coverage"]
        <= float(gates["overall_coverage_upper"]),
        "overall_sd_to_se": float(gates["overall_sd_to_se_lower"])
        <= metrics["overall_sd_to_se"]
        <= float(gates["overall_sd_to_se_upper"]),
        "profile_sd_to_se": bool(
            len(profiles) == 3
            and profiles["sd_to_se_ratio"].between(
                float(gates["profile_sd_to_se_lower"]),
                float(gates["profile_sd_to_se_upper"]),
                inclusive="both",
            ).all()
        ),
        "bias_to_se": metrics["maximum_bias_to_se"]
        <= float(gates["maximum_absolute_bias_to_mean_se"]),
        "se_inflation": metrics["refit_to_naive_se_ratio"]
        >= float(gates["minimum_refit_to_naive_se_ratio"]),
    }
    scientific = {name: bool(value) for name, value in scientific.items()}
    preliminary = bool(integrity["integrity_pass"] and all(scientific.values()))
    return {
        "stage": "V3.1A_Medium_Development_Candidate",
        "integrity_pass": bool(integrity["integrity_pass"]),
        "candidate_inference_scientific_pass": preliminary,
        "scientific_checks": scientific,
        "metrics": metrics,
        "paired_target_only_comparison_pending": True,
        "medium_development_final_pass": False,
        "coverage_success_claim_allowed": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v31a_medium_development_v1.json"
    )
    parser.add_argument("--authorize-medium", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.authorize_medium and not args.validate_only:
        raise SystemExit("V3.1A medium development requires --authorize-medium")

    overlay_path = ROOT / args.config
    overlay = _load(overlay_path)
    base_path = ROOT / overlay["base_config"]
    base = _load(base_path)
    config = _resolved_config(overlay, base)
    execution = core.build_execution_config(config, _load(ROOT / base["parent_config"]))
    block = overlay["medium"]
    execution["blocks"] = {"medium": deepcopy(block)}
    execution["execution"]["maximum_formal_wall_minutes"] = int(
        block["maximum_wall_minutes"]
    )
    for name, value in overlay["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    stage2_path = ROOT / base["stage2_config"]
    stage1_path = ROOT / base["stage1_config"]
    role_path = ROOT / base["role_threshold_config"]
    oracle_path = ROOT / base["oracle_roles_path"]
    dgp_path = ROOT / base["base_dgp_config"]
    stage4_path = ROOT / base["stage4_config"]
    stage4b_path = ROOT / base["stage4b_config"]
    stage2, stage1 = _load(stage2_path), _load(stage1_path)
    role_config, base_dgp = _load(role_path), _load(dgp_path)
    stage4, stage4b = _load(stage4_path), _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle_roles = pd.read_csv(oracle_path)
    truth_path = ROOT / overlay["truth"]["csv"]
    truth_integrity_path = ROOT / overlay["truth"]["integrity"]
    truth_manifest_path = ROOT / overlay["truth"]["manifest"]
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    design = _design_checks(
        overlay_path, overlay, base_path, base, execution, truth, truth_integrity
    )
    if not all(design.values()):
        raise AssertionError(
            f"V3.1A medium design failed: {[k for k, v in design.items() if not v]}"
        )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "stage": "V3.1A_Medium_Development_Design",
                    "design_pass": True,
                    "checks": design,
                    "tasks": 48,
                    "whole_pipeline_refits": 1152,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    cells = {str(row["cell_id"]): row for row in base["effect_cells"]}
    profiles = {str(row["name"]): row for row in base["source_profiles"]}
    sentinels = base["development"]["sentinels"][: int(block["sentinel_limit"])]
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
                        profiles[str(sentinel["source_profile"])],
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
    config_hash = _combined_hash([overlay_path, base_path])
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = ROOT / overlay["checkpointing"]["directory"] / "medium"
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
    workers = int(overlay["execution"]["workers"])
    print(
        f"V3.1A medium: tasks={len(records)}, resumed={resumed}, pending={len(pending)}, "
        f"refits/task={2 * int(block['delete_groups'])}, workers={workers}",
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
                if completed % 2 == 0 or completed == len(pending):
                    print(
                        f"V3.1A medium completed {resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )
    invocation_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every medium task has a validated checkpoint")
    effective_seconds = max(invocation_seconds, float(sum(task_times.values()) / workers))

    output_dir = ROOT / overlay["output_directory"] / "medium"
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
    performance = core._performance(frames["inference"])
    selection_summary = core.pipeline.build_selection_summary(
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
    gate = _candidate_gate(overlay, performance, integrity)
    performance.to_csv(output_dir / "v31a_performance.csv", index=False)
    selection_summary.to_csv(output_dir / "v31a_selection_summary.csv", index=False)
    integrity_path = output_dir / "v31a_integrity.json"
    gate_path = output_dir / "v31a_candidate_gate.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    gate_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        overlay_path, base_path, ROOT / overlay["contract"],
        stage2_path, stage1_path, role_path, oracle_path, dgp_path,
        stage4_path, stage4b_path, parent_source_path, observation_path,
        truth_path, truth_integrity_path, truth_manifest_path, *code_paths,
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1A_Medium_Development",
        "mode": "medium",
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
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "overlay_sha256": _sha256(overlay_path),
        "base_config_sha256": _sha256(base_path),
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
