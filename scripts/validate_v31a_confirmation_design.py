#!/usr/bin/env python3
"""Validate the frozen V3.1A independent-confirmation design before results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
UINT32_MAX = 2**32 - 1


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


def _effect_signature(row: dict[str, Any]) -> tuple[float, str, float]:
    return (
        float(row["confounding_strength"]),
        str(row["nonlinearity"]),
        float(row["positivity_strength"]),
    )


def _source_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row["source_mode"]),
        float(row["drift_fraction"]),
        float(row["target_c_mean"]),
        float(row["target_u_mean"]),
        float(row["treatment_policy_fraction"]),
        float(row["latent_state_loading"]),
        bool(row["history_sufficiency_qualified"]),
    )


def _seed_intervals(config: dict[str, Any]) -> dict[str, tuple[int, int]]:
    stride = config["seed_stride"]
    maximum_offset = max(map(int, config["seed_offsets"].values()))

    def block(
        anchor: int,
        unit_count: int,
        unit_stride: int,
        replications: int = 1,
    ) -> tuple[int, int]:
        upper = (
            int(anchor)
            + (int(unit_count) - 1) * int(unit_stride)
            + (int(replications) - 1) * int(stride["replication"])
            + maximum_offset
        )
        return int(anchor), int(upper)

    role = config["role_confirmation"]
    effect = config["effect_confirmation"]
    source = config["source_confirmation"]
    integrated = config["integrated_confirmation"]
    q = config["q_confirmation"]
    intervals = {
        "effect_truth": block(
            effect["truth_random_seed"], len(effect["cells"]), stride["effect_cell"]
        ),
        "integrated_truth": block(
            integrated["truth_random_seed"],
            len(integrated["sentinels"]),
            stride["integrated_sentinel"],
        ),
        "q_truth": block(
            q["truth_random_seed"],
            (len(q["structures"]) - 1) * int(stride["q_structure"])
            // int(stride["q_cell"])
            + len(q["cells"]),
            stride["q_cell"],
        ),
    }
    for name, section, count_key, stride_key in (
        ("role", role, "cell_limit", "role_cell"),
        ("effect", effect, "cell_limit", "effect_cell"),
        ("source", source, "scenario_limit", "source_scenario"),
        ("integrated", integrated, "sentinel_limit", "integrated_sentinel"),
    ):
        for mode in ("smoke", "formal"):
            spec = section[mode]
            intervals[f"{name}_{mode}"] = block(
                spec["random_seed"],
                spec[count_key],
                stride[stride_key],
                spec["replications"],
            )
    for mode in ("smoke", "formal"):
        spec = q[mode]
        upper = (
            int(spec["random_seed"])
            + (int(spec["structure_limit"]) - 1) * int(stride["q_structure"])
            + (int(spec["cell_limit"]) - 1) * int(stride["q_cell"])
            + (int(spec["replications"]) - 1) * int(stride["replication"])
            + maximum_offset
        )
        intervals[f"q_{mode}"] = (int(spec["random_seed"]), int(upper))
    intervals["role_bootstrap"] = (
        int(role["bootstrap_seed"]),
        int(role["bootstrap_seed"]),
    )
    intervals["effect_bootstrap"] = (
        int(effect["bootstrap_seed"]),
        int(effect["bootstrap_seed"]),
    )
    intervals["q_bootstrap"] = (int(q["bootstrap_seed"]), int(q["bootstrap_seed"]))
    return intervals


def validate(
    config_path: str | Path = "configs/v31a_confirmation_v1.json",
    *,
    require_preresult_zero: bool = False,
) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = ROOT / path
    config = _load(path)
    for variable, expected in config["execution"]["thread_environment"].items():
        os.environ.setdefault(str(variable), str(expected))

    medium = config["parent_development"]
    adjudication = _load(medium["medium_adjudication"])
    medium_audit = _load(medium["medium_audit"])
    companion_audit = _load(medium["medium_companion_audit"])
    old = _load("configs/v3_confirmation_v1.json")
    development = _load("configs/v31a_micro_reachability_v1.json")

    role = config["role_confirmation"]
    effect = config["effect_confirmation"]
    source = config["source_confirmation"]
    integrated = config["integrated_confirmation"]
    q = config["q_confirmation"]
    candidate = config["candidate"]
    gates = config["gates"]

    old_role = {
        _effect_signature(row) for row in old["role_confirmation"]["cells"]
    }
    old_effect = {
        _effect_signature(row) for row in old["effect_confirmation"]["cells"]
    }
    old_q = {_effect_signature(row) for row in old["q_confirmation"]["cells"]}
    development_effect = {
        _effect_signature(row) for row in development["effect_cells"]
    }
    old_sources = {
        _source_signature(row) for row in old["source_confirmation"]["scenarios"]
    }
    development_sources = {
        _source_signature(row) for row in development["source_profiles"]
    }

    intervals = _seed_intervals(config)
    ordered_intervals = sorted(
        ((lower, upper, name) for name, (lower, upper) in intervals.items()),
        key=lambda item: (item[0], item[1], item[2]),
    )
    overlaps: list[dict[str, Any]] = []
    for left, right in zip(ordered_intervals, ordered_intervals[1:]):
        if left[1] >= right[0]:
            overlaps.append(
                {
                    "left": left[2],
                    "left_upper": left[1],
                    "right": right[2],
                    "right_lower": right[0],
                }
            )

    effect_ids = {str(row["cell_id"]) for row in effect["cells"]}
    source_ids = {str(row["name"]) for row in source["scenarios"]}
    output_root = (ROOT / config["output_directory"]).resolve()
    checkpoint_root = (ROOT / config["checkpointing"]["directory"]).resolve()
    existing_checkpoints = (
        len(list(checkpoint_root.rglob("*.json.gz"))) if checkpoint_root.exists() else 0
    )
    scientific_outputs = (
        len(
            [
                item
                for item in output_root.rglob("*")
                if item.is_file() and "design" not in item.parts
            ]
        )
        if output_root.exists()
        else 0
    )
    normal = float(candidate["inference"]["normal_critical_value"])
    g = int(integrated["formal"]["delete_groups"])
    width_floor = float(stats.t.ppf(0.975, df=g - 1) / normal)

    source_state_counts = {
        state: sum(str(row["expected_state"]) == state for row in source["scenarios"])
        for state in ("PASS", "FAIL", "UNCERTAIN")
    }
    checks = {
        "version_frozen": str(config["version"]).startswith(
            "v3.1a-confirmation.0-frozen-before-any-confirmation-result"
        ),
        "contract_present": (ROOT / config["contract"]).is_file(),
        "feasibility_audit_present": (ROOT / config["feasibility_audit"]).is_file(),
        "candidate_fixed": config["candidate_name"] == "dr_sq_hnteg_ooa_fv_v1"
        and config["implementation_name"]
        == "v31a_binary_gate_outcome_only_auxiliary_hnteg_fv",
        "target_fixed": config["target"] == "fixed_delta_2_minus_delta_0.5",
        "ooa_semantics_fixed": candidate["transition_training"] == "target_only"
        and candidate["outcome_basis_training"] == "target_only"
        and candidate["effect_evaluation"] == "target_only"
        and "outcome_coefficients_only" in candidate["source_borrowing_rule"],
        "medium_adjudication_pass": bool(
            adjudication["v31a_medium_development_pass"]
        ),
        "medium_audit_pass": bool(medium_audit["audit_pass"]),
        "medium_companion_audit_pass": bool(companion_audit["audit_pass"]),
        "role_design": len(role["cells"]) == 6
        and int(role["formal"]["replications"]) == 40
        and int(role["formal"]["cell_limit"]) == 6
        and all(int(row["n"]) == 1800 for row in role["cells"]),
        "effect_design": len(effect["cells"]) == 4
        and int(effect["formal"]["replications"]) == 30
        and int(effect["formal"]["cell_limit"]) == 4
        and int(effect["formal"]["selection_n"]) == 1800
        and int(effect["formal"]["estimation_n"]) == 1800,
        "source_design": len(source["scenarios"]) == 10
        and int(source["formal"]["replications"]) == 50
        and int(source["formal"]["scenario_limit"]) == 10
        and int(source["formal"]["n_per_source"]) == 1800
        and int(source["formal"]["multiplier_draws"]) == 9999
        and source_state_counts == {"PASS": 3, "FAIL": 5, "UNCERTAIN": 2},
        "q_design": len(q["structures"]) == 3
        and len(q["cells"]) == 2
        and int(q["formal"]["replications"]) == 15
        and int(q["formal"]["selection_n"]) == 1800
        and int(q["formal"]["estimation_n"]) == 1800
        and int(q["formal"]["delete_groups"]) == 12,
        "integrated_design": len(integrated["sentinels"]) == 6
        and int(integrated["formal"]["replications"]) == 15
        and int(integrated["formal"]["selection_n_per_source"]) == 1800
        and int(integrated["formal"]["estimation_n_per_source"]) == 1800
        and int(integrated["formal"]["delete_groups"]) == 12
        and int(integrated["maximum_formal_wall_minutes"]) == 270,
        "integrated_references": all(
            str(row["effect_cell"]) in effect_ids
            and str(row["source_scenario"]) in source_ids
            for row in integrated["sentinels"]
        ),
        "role_combinations_unseen": all(
            _effect_signature(row) not in old_role for row in role["cells"]
        ),
        "effect_combinations_unseen": all(
            _effect_signature(row) not in old_effect | development_effect
            for row in effect["cells"]
        ),
        "q_combinations_unseen": all(
            _effect_signature(row) not in old_q | development_effect
            for row in q["cells"]
        ),
        "source_combinations_unseen": all(
            _source_signature(row) not in old_sources | development_sources
            for row in source["scenarios"]
        ),
        "seed_intervals_disjoint": len(overlaps) == 0,
        "seed_intervals_uint32": max(upper for _, upper, _ in ordered_intervals)
        <= UINT32_MAX,
        "seeds_after_development": min(lower for lower, _, _ in ordered_intervals)
        > 3_975_071_512,
        "finite_v_width_reachable": width_floor
        <= float(gates["maximum_finite_v_to_normal_width_ratio"]),
        "task_budgets": int(role["formal"]["cell_limit"])
        * int(role["formal"]["replications"])
        == 240
        and int(effect["formal"]["cell_limit"])
        * int(effect["formal"]["replications"])
        == 120
        and int(source["formal"]["scenario_limit"])
        * int(source["formal"]["replications"])
        == 500
        and int(q["formal"]["structure_limit"])
        * int(q["formal"]["cell_limit"])
        * int(q["formal"]["replications"])
        == 90
        and int(integrated["formal"]["sentinel_limit"])
        * int(integrated["formal"]["replications"])
        == 90,
        "integrated_refit_budget": 90 * 2 * g == 2160,
        "paths_inside_project": output_root.is_relative_to(ROOT)
        and checkpoint_root.is_relative_to(ROOT)
        and Path(config["execution"]["thread_environment"]["MPLCONFIGDIR"])
        .resolve()
        .is_relative_to(ROOT)
        and Path(config["execution"]["thread_environment"]["TMPDIR"])
        .resolve()
        .is_relative_to(ROOT),
        "checkpoint_atomic": bool(config["checkpointing"]["enabled"])
        and bool(config["checkpointing"]["atomic_per_task"])
        and bool(
            config["checkpointing"]["resume_requires_config_and_runner_hash_match"]
        ),
        "workers_fixed": int(config["execution"]["workers"]) == 4,
        "resource_rule_fixed": int(
            config["execution"]["long_run_visible_5h_limit_threshold_percent"]
        )
        == 10,
        "downstream_closed": not any(
            bool(config[name])
            for name in (
                "v31a_top_tier_methodological_candidate",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
        "formal_results_flag_false": not bool(config["confirmation_results_seen"]),
        "preresult_checkpoint_zero": existing_checkpoints == 0
        if require_preresult_zero
        else True,
        "preresult_scientific_output_zero": scientific_outputs == 0
        if require_preresult_zero
        else True,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    source_paths = [
        path,
        ROOT / config["contract"],
        ROOT / config["feasibility_audit"],
        ROOT / medium["medium_adjudication"],
        ROOT / medium["medium_audit"],
        ROOT / medium["medium_companion_audit"],
        ROOT / medium["medium_manifest"],
        ROOT / medium["development_contract"],
        ROOT / medium["medium_contract"],
        ROOT / medium["medium_report"],
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        Path(__file__).resolve(),
    ]
    facts = {
        "task_counts": {
            "role": 240,
            "effect": 120,
            "source": 500,
            "q": 90,
            "integrated": 90,
        },
        "integrated_whole_pipeline_refits": 2160,
        "finite_v_to_normal_width_floor": width_floor,
        "seed_minimum": min(lower for lower, _, _ in ordered_intervals),
        "seed_maximum": max(upper for _, upper, _ in ordered_intervals),
        "seed_overlaps": overlaps,
        "source_state_counts": source_state_counts,
        "existing_checkpoints": existing_checkpoints,
        "existing_scientific_outputs": scientific_outputs,
    }
    return {
        "stage": "V3.1A_Independent_Confirmation_Design_Validation",
        "design_pass": bool(all(checks.values())),
        "checks": checks,
        "facts": facts,
        "source_sha256": {
            str(item.relative_to(ROOT)): _sha256(item) for item in source_paths
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31a_confirmation_v1.json")
    parser.add_argument("--require-preresult-zero", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = validate(
        args.config, require_preresult_zero=bool(args.require_preresult_zero)
    )
    if args.write:
        config = _load(args.config)
        output = ROOT / config["output_directory"] / "design/design_validation.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["design_pass"]:
        failed = [name for name, value in result["checks"].items() if not value]
        raise SystemExit(f"V3.1A confirmation design failed: {failed}")


if __name__ == "__main__":
    main()
