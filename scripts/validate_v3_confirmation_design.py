#!/usr/bin/env python3
"""Validate the frozen V3 confirmation design without generating outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / target
    return json.loads(target.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_hashes_match(path: Path) -> tuple[bool, int, list[str]]:
    manifest = load_json(path)
    mismatches: list[str] = []
    checked = 0
    for field in ("source_sha256", "output_sha256", "checkpoint_sha256"):
        for relative, expected in manifest.get(field, {}).items():
            checked += 1
            candidate = ROOT / relative
            if not candidate.is_file():
                candidate = path.parent / relative
            if not candidate.is_file() or sha256(candidate) != str(expected):
                mismatches.append(str(relative))
    return not mismatches, checked, mismatches


def _tuples(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> set[tuple[Any, ...]]:
    return {tuple(row.get(field) for field in fields) for row in rows}


def _intervals(config: dict[str, Any]) -> dict[str, tuple[int, int]]:
    role = config["role_confirmation"]
    effect = config["effect_confirmation"]
    source = config["source_confirmation"]
    integrated = config["integrated_confirmation"]
    q_block = config["q_confirmation"]
    return {
        "truth_effect": (int(effect["truth_random_seed"]), int(effect["truth_random_seed"]) + 20_000),
        "truth_integrated": (int(integrated["truth_random_seed"]), int(integrated["truth_random_seed"]) + 20_000),
        "truth_q": (int(q_block["truth_random_seed"]), int(q_block["truth_random_seed"]) + 20_000),
        "role_smoke": (int(role["smoke"]["random_seed"]), int(role["smoke"]["random_seed"]) + 2_000_000),
        "role_formal": (int(role["formal"]["random_seed"]), int(role["formal"]["random_seed"]) + 7_000_000),
        "role_bootstrap": (int(role["bootstrap_seed"]), int(role["bootstrap_seed"])),
        "effect_smoke": (int(effect["smoke"]["random_seed"]), int(effect["smoke"]["random_seed"]) + 100_000_000),
        "effect_formal": (int(effect["formal"]["random_seed"]), int(effect["formal"]["random_seed"]) + 105_000_000),
        "effect_bootstrap": (int(effect["bootstrap_seed"]), int(effect["bootstrap_seed"])),
        "source_smoke": (int(source["smoke"]["random_seed"]), int(source["smoke"]["random_seed"]) + 3_000_000),
        "source_formal": (int(source["formal"]["random_seed"]), int(source["formal"]["random_seed"]) + 12_000_000),
        "integrated_smoke": (int(integrated["smoke"]["random_seed"]), int(integrated["smoke"]["random_seed"]) + 3_000_000),
        "integrated_formal": (int(integrated["formal"]["random_seed"]), int(integrated["formal"]["random_seed"]) + 8_000_000),
        "q_smoke": (int(q_block["smoke"]["random_seed"]), int(q_block["smoke"]["random_seed"]) + 5_000_000),
        "q_formal": (int(q_block["formal"]["random_seed"]), int(q_block["formal"]["random_seed"]) + 12_000_000),
        "q_bootstrap": (int(q_block["bootstrap_seed"]), int(q_block["bootstrap_seed"])),
    }


def validate(config_path: Path) -> dict[str, Any]:
    config = load_json(config_path)
    if str(config.get("version", "")).startswith("v3.1a-confirmation."):
        from scripts.validate_v31a_confirmation_design import (
            validate as validate_v31a,
        )

        return validate_v31a(config_path)
    stage1 = load_json(config["stage1_config"])
    stage2 = load_json(config["stage2_config"])
    stage3 = load_json(config["stage3_config"])
    stage4 = load_json(config["stage4_config"])
    parents = config["parent_development"]

    parent_gates = {
        "stage1": load_json(parents["stage1_gate"]),
        "stage2l": load_json(parents["stage2l_gate"]),
        "stage4b": load_json(parents["stage4b_gate"]),
        "stage5c2d": load_json(parents["stage5c2d_gate"]),
        "stage5d7": load_json(parents["stage5d7_gate"]),
    }
    manifest_results = {
        name: manifest_hashes_match(ROOT / parents[f"{name}_manifest"])
        for name in parent_gates
    }
    stage5c2d_audit = load_json(parents["stage5c2d_audit"])
    stage5d7_audit = load_json(parents["stage5d7_audit"])

    role_tasks = len(config["role_confirmation"]["cells"]) * int(
        config["role_confirmation"]["formal"]["replications"]
    )
    effect_tasks = len(config["effect_confirmation"]["cells"]) * int(
        config["effect_confirmation"]["formal"]["replications"]
    )
    source_tasks = len(config["source_confirmation"]["scenarios"]) * int(
        config["source_confirmation"]["formal"]["replications"]
    )
    integrated_tasks = len(config["integrated_confirmation"]["sentinels"]) * int(
        config["integrated_confirmation"]["formal"]["replications"]
    )
    q_tasks = (
        len(config["q_confirmation"]["structures"])
        * len(config["q_confirmation"]["cells"])
        * int(config["q_confirmation"]["formal"]["replications"])
    )

    effect_names = {row["cell_id"] for row in config["effect_confirmation"]["cells"]}
    source_names = {row["name"] for row in config["source_confirmation"]["scenarios"]}
    sentinels = config["integrated_confirmation"]["sentinels"]
    structures = {row["name"] for row in stage3["structures"]}

    effect_fields = ("confounding_strength", "nonlinearity", "positivity_strength")
    source_fields = (
        "source_mode",
        "drift_fraction",
        "target_c_mean",
        "target_u_mean",
        "treatment_policy_fraction",
        "latent_state_loading",
    )
    new_effect_count = len(
        _tuples(config["effect_confirmation"]["cells"], effect_fields)
        - _tuples(stage2["cells"], effect_fields)
    )
    new_role_count = len(
        _tuples(config["role_confirmation"]["cells"], effect_fields)
        - _tuples(stage1["cells"], effect_fields)
    )
    new_source_count = len(
        _tuples(config["source_confirmation"]["scenarios"], source_fields)
        - _tuples(stage4["scenarios"], source_fields)
    )

    intervals = _intervals(config)
    interval_names = list(intervals)
    overlaps: list[str] = []
    for left_index, left_name in enumerate(interval_names):
        left = intervals[left_name]
        for right_name in interval_names[left_index + 1 :]:
            right = intervals[right_name]
            if max(left[0], right[0]) <= min(left[1], right[1]):
                overlaps.append(f"{left_name}:{right_name}")

    checks = {
        "contract_exists": (ROOT / config["contract"]).is_file(),
        "feasibility_audit_exists": (ROOT / config["feasibility_audit"]).is_file(),
        "parent_stage1_pass": bool(parent_gates["stage1"]["stage1_pass"]),
        "parent_stage2l_pass": bool(parent_gates["stage2l"]["factorized_shared_action_development_pass"]),
        "parent_stage4b_pass": bool(parent_gates["stage4b"]["stage4b_formal_development_pass"]),
        "parent_stage5c2d_pass": bool(parent_gates["stage5c2d"]["v3_d7_full_pass"]),
        "parent_stage5d7_pass": bool(parent_gates["stage5d7"]["v3_d10_full_pass"]),
        "parent_stage5c2d_audit": bool(stage5c2d_audit["audit_pass"]),
        "parent_stage5d7_audit": bool(stage5d7_audit["audit_pass"]),
        "parent_manifest_hashes": all(value[0] for value in manifest_results.values()),
        "role_task_count": role_tasks == 240,
        "effect_task_count": effect_tasks == 160,
        "source_task_count": source_tasks == 500,
        "integrated_task_count": integrated_tasks == 90,
        "q_task_count": q_tasks == 120,
        "new_role_combinations": new_role_count == len(config["role_confirmation"]["cells"]),
        "new_effect_combinations": new_effect_count == len(config["effect_confirmation"]["cells"]),
        "new_source_combinations": new_source_count >= 7,
        "integrated_references_exist": all(
            row["effect_cell"] in effect_names and row["source_scenario"] in source_names
            for row in sentinels
        ),
        "q_structures_exist": set(config["q_confirmation"]["structures"]).issubset(structures),
        "candidate_architectures_exact": config["candidate"]["architectures"]
        == ["factorized_shared_action", "history_additive_shared"],
        "fixed_target": config["target"] == "fixed_delta_2_minus_delta_0.5",
        "finite_v_groups": int(config["candidate"]["inference"]["delete_groups"]) == 12,
        "confirmation_unseen": not bool(config["confirmation_results_seen"]),
        "downstream_closed": not any(
            bool(config[name])
            for name in (
                "v3_top_tier_methodological_candidate",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "seed_intervals_disjoint": not overlaps,
        "seeds_uint32": max(end for _, end in intervals.values()) <= 2**32 - 1,
        "output_inside_project": (ROOT / config["output_directory"]).resolve().is_relative_to(ROOT),
        "checkpoint_inside_project": (ROOT / config["checkpointing"]["directory"]).resolve().is_relative_to(ROOT),
        "workers_four": int(config["execution"]["workers"]) == 4,
        "long_run_threshold": int(config["execution"]["long_run_visible_5h_limit_threshold_percent"]) == 10,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "stage": "V3_Integrated_Confirmation_Design",
        "design_pass": bool(all(checks.values())),
        "checks": checks,
        "facts": {
            "role_tasks": role_tasks,
            "effect_tasks": effect_tasks,
            "source_tasks": source_tasks,
            "integrated_tasks": integrated_tasks,
            "q_tasks": q_tasks,
            "new_role_combinations": new_role_count,
            "new_effect_combinations": new_effect_count,
            "new_source_combinations": new_source_count,
            "manifest_hash_files_checked": int(
                sum(value[1] for value in manifest_results.values())
            ),
            "manifest_hash_mismatches": {
                name: value[2] for name, value in manifest_results.items() if value[2]
            },
            "seed_intervals": {name: list(value) for name, value in intervals.items()},
            "seed_interval_overlaps": overlaps,
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v3_confirmation_v1.json")
    parser.add_argument(
        "--output",
        default="results/simulation/v3_integrated_confirmation_v1/design_validation.json",
    )
    args = parser.parse_args()
    result = validate(ROOT / args.config)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["design_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
