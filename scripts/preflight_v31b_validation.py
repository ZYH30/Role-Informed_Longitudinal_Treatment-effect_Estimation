#!/usr/bin/env python3
"""Pre-result integrity and resource preflight for V3.1B validation.

This script is intentionally independent of the validation runner.  It checks
the tau-selection evidence, frozen-parent hashes, unused validation matrix,
seed separation, output containment, and absence of an already running formal
candidate process.  It never reads task-level validation results.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v31b_validation_v1.json"
TARGET = "fixed_delta_2_minus_delta_0.5"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_maximum_offset(parent: dict[str, Any]) -> int:
    offsets = {name: int(value) for name, value in parent["seed_offsets"].items()}
    return max(
        *offsets.values(),
        offsets["target_delete_group"] + 100_000,
        offsets["source_delete_group"] + 100_000,
    )


def _seed_envelope(
    block: dict[str, Any], parent: dict[str, Any]
) -> tuple[int, int]:
    low = int(block["random_seed"])
    high = (
        low
        + (int(block["sentinel_limit"]) - 1)
        * int(parent["seed_stride"]["sentinel"])
        + (int(block["replications"]) - 1)
        * int(parent["seed_stride"]["replication"])
        + _runtime_maximum_offset(parent)
    )
    return low, high


def _matching_processes() -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    current = os.getpid()
    parent = os.getppid()
    proc = Path("/proc")
    if not proc.is_dir():
        return matches
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in {current, parent}:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "run_v31b_validation_candidate.py" in command:
            matches.append({"pid": pid, "command": command.strip()})
    return matches


def build_report(config_path: Path = CONFIG) -> dict[str, Any]:
    overlay = _load(config_path)
    parent_path = ROOT / overlay["base_config"]
    parent = _load(parent_path)
    adjudication_path = ROOT / overlay["selection_evidence"]["adjudication"]
    audit_path = ROOT / overlay["selection_evidence"]["independent_audit"]
    manifest_path = ROOT / overlay["selection_evidence"]["manifest"]
    adjudication = _load(adjudication_path)
    audit = _load(audit_path)
    design_path = (
        ROOT
        / "results/simulation/v31b_scb_development_v1/design/design_validation.json"
    )
    design = _load(design_path)
    truth_path = (
        ROOT / "results/simulation/v31b_scb_development_v1/truth/v31b_truth.csv"
    )
    truth_integrity_path = (
        ROOT
        / "results/simulation/v31b_scb_development_v1/truth/v31b_truth_integrity.json"
    )
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)

    evidence_hashes = {
        "adjudication": _sha256(adjudication_path),
        "independent_audit": _sha256(audit_path),
        "manifest": _sha256(manifest_path),
    }
    expected_evidence = {
        "adjudication": overlay["selection_evidence"]["adjudication_sha256"],
        "independent_audit": overlay["selection_evidence"][
            "independent_audit_sha256"
        ],
        "manifest": overlay["selection_evidence"]["manifest_sha256"],
    }
    frozen_parent_errors = {
        relative: {
            "expected": expected,
            "observed": _sha256(ROOT / relative) if (ROOT / relative).is_file() else None,
        }
        for relative, expected in overlay["frozen_parent_sha256"].items()
        if not (ROOT / relative).is_file() or _sha256(ROOT / relative) != expected
    }

    validation_cells = [
        row for row in parent["effect_cells"] if row["matrix"] == "validation"
    ]
    selection_cells = [
        row for row in parent["effect_cells"] if row["matrix"] == "selection"
    ]
    validation_profiles = [
        row for row in parent["source_profiles"] if row["matrix"] == "validation"
    ]
    selection_profiles = [
        row for row in parent["source_profiles"] if row["matrix"] == "selection"
    ]
    validation_sentinels = parent["development"]["validation_sentinels"]
    validation_cell_ids = {row["cell_id"] for row in validation_cells}
    validation_profile_ids = {row["name"] for row in validation_profiles}

    selection_envelope = _seed_envelope(
        parent["development"]["tau_selection"], parent
    )
    validation_envelope = _seed_envelope(overlay["validation"], parent)
    smoke_envelope = _seed_envelope(overlay["smoke"], parent)
    seed_envelopes = {
        "tau_selection": list(selection_envelope),
        "validation": list(validation_envelope),
        "validation_smoke": list(smoke_envelope),
    }

    candidate_checkpoint = ROOT / overlay["checkpointing"]["candidate_directory"]
    companion_checkpoint = ROOT / overlay["checkpointing"]["companion_directory"]
    formal_candidate_checkpoints = sorted((candidate_checkpoint / "formal").glob("*.json.gz"))
    formal_companion_checkpoints = sorted((companion_checkpoint / "formal").glob("*.json.gz"))
    output_root = ROOT / overlay["output_directory"]
    formal_outputs = list((output_root / "validation_candidate").glob("*"))
    duplicate_processes = _matching_processes()

    selected_tau = float(overlay["selected_tau"])
    validation_truth = truth.loc[
        truth["sentinel_id"].isin(
            {str(row["sentinel_id"]) for row in validation_sentinels}
        )
        & truth["target"].eq(TARGET)
    ]
    checks = {
        "selection_evidence_hashes": evidence_hashes == expected_evidence,
        "frozen_parent_hashes": not frozen_parent_errors,
        "tau_selection_passed": bool(adjudication["tau_selection_pass"])
        and bool(adjudication["validation_open"]),
        "selection_audit_passed": bool(audit["audit_pass"]),
        "selected_tau_identity": selected_tau
        == float(adjudication["selected_tau"])
        == float(audit["facts"]["recomputed_selected_tau"]),
        "selected_tau_in_frozen_grid": selected_tau
        in set(map(float, parent["candidate"]["tau_candidates"])),
        "design_and_truth_integrity": bool(design["design_validation_pass"])
        and bool(truth_integrity["integrity_pass"]),
        "validation_matrix_two_by_three": len(validation_cells) == 2
        and len(validation_profiles) == 3
        and len(validation_sentinels) == 6,
        "validation_references_exact": all(
            row["effect_cell"] in validation_cell_ids
            and row["source_profile"] in validation_profile_ids
            for row in validation_sentinels
        ),
        "selection_validation_cells_disjoint": {
            (
                float(row["confounding_strength"]),
                str(row["nonlinearity"]),
                float(row["positivity_strength"]),
            )
            for row in selection_cells
        }.isdisjoint(
            {
                (
                    float(row["confounding_strength"]),
                    str(row["nonlinearity"]),
                    float(row["positivity_strength"]),
                )
                for row in validation_cells
            }
        ),
        "selection_validation_profiles_disjoint": {
            float(row["target_c_mean"]) for row in selection_profiles
        }.isdisjoint(
            {float(row["target_c_mean"]) for row in validation_profiles}
        ),
        "validation_truth_complete": len(validation_truth) == 6
        and validation_truth["sentinel_id"].nunique() == 6,
        "validation_budget_exact": int(overlay["validation"]["replications"]) == 8
        and int(overlay["validation"]["sentinel_limit"]) == 6
        and int(overlay["validation"]["delete_groups"]) == 12,
        "validation_smoke_budget_exact": int(overlay["smoke"]["replications"]) == 1
        and int(overlay["smoke"]["sentinel_limit"]) == 1
        and int(overlay["smoke"]["delete_groups"]) == 9,
        "seed_envelopes_disjoint": selection_envelope[1] < validation_envelope[0]
        and validation_envelope[1] < smoke_envelope[0],
        "seeds_uint32": max(smoke_envelope[1], validation_envelope[1]) < 2**32,
        "paths_inside_project": all(
            path.resolve().is_relative_to(ROOT)
            for path in (candidate_checkpoint, companion_checkpoint, output_root)
        ),
        "formal_candidate_checkpoint_empty": len(formal_candidate_checkpoints) == 0,
        "formal_companion_checkpoint_empty": len(formal_companion_checkpoints) == 0,
        "formal_output_empty": len(formal_outputs) == 0,
        "no_duplicate_candidate_process": len(duplicate_processes) == 0,
        "formal_not_pre_authorized": not bool(overlay["formal_long_run_authorized"]),
        "validation_result_unseen": not bool(overlay["validation_result_seen"]),
        "downstream_closed": not any(
            bool(overlay[name])
            for name in (
                "confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "stage": "V3.1B_SCB_Validation_Preflight",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_pass": bool(all(checks.values())),
        "checks": checks,
        "facts": {
            "selected_tau": selected_tau,
            "validation_tasks": int(overlay["validation"]["replications"])
            * int(overlay["validation"]["sentinel_limit"]),
            "validation_refits": int(overlay["validation"]["replications"])
            * int(overlay["validation"]["sentinel_limit"])
            * 2
            * int(overlay["validation"]["delete_groups"]),
            "seed_envelopes": seed_envelopes,
            "evidence_hashes": evidence_hashes,
            "frozen_parent_hash_errors": frozen_parent_errors,
            "formal_candidate_checkpoint_count": len(formal_candidate_checkpoints),
            "formal_companion_checkpoint_count": len(formal_companion_checkpoints),
            "formal_output_count": len(formal_outputs),
            "duplicate_candidate_processes": duplicate_processes,
        },
    }


def main() -> None:
    report = build_report()
    output = (
        ROOT
        / "results/simulation/v31b_scb_development_v1/validation_preflight/preflight.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["preflight_pass"]:
        failed = [name for name, value in report["checks"].items() if not value]
        raise SystemExit(f"V3.1B validation preflight failed: {failed}")


if __name__ == "__main__":
    main()
