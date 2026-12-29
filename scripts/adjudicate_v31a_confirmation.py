#!/usr/bin/env python3
"""Mechanical final adjudication for the frozen V3.1A confirmation contract."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_adjudication(
    gates: dict[str, dict[str, Any]],
    integrities: dict[str, dict[str, Any]],
    audits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    mandatory = {
        "d1": bool(gates["role"]["v3_d1_confirmation_pass"]),
        "d3": bool(gates["source"]["d3_confirmation_pass"]),
        "d4": bool(gates["source"]["d4_confirmation_pass"]),
        "d5": bool(gates["effect"]["d5_confirmation_pass"]),
        "d7": bool(gates["integrated"]["d7_confirmation_pass"]),
        "d8": bool(gates["source"]["d8_confirmation_pass"]),
    }
    optional = {
        "d2": bool(gates["role"]["v3_d2_confirmation_pass"]),
        "d6": bool(gates["effect"]["d6_confirmation_pass"]),
        "d10": bool(gates["q"]["d10_confirmation_pass"]),
    }
    block_integrity = {
        name: bool(integrities[name]["integrity_pass"])
        for name in ("role", "source", "effect", "q", "integrated")
    }
    block_audits = {
        name: bool(audits[name]["audit_pass"])
        for name in ("role", "source", "effect", "q", "integrated")
    }
    paired_checks = {
        "paired_gate": bool(gates["paired"]["paired_ooa_safety_utility_pass"]),
        "paired_integrity": bool(integrities["paired"]["integrity_pass"]),
        "paired_audit": bool(audits["paired"]["audit_pass"]),
    }
    integrated_audit_checks = audits["integrated"].get("checks", {})
    paired_audit_checks = audits["paired"].get("checks", {})
    ooa_semantics = {
        "integrated_gate_semantics": bool(
            gates["integrated"]["ooa_semantic_integrity_pass"]
        ),
        "integrated_task_semantics": bool(
            integrated_audit_checks.get("semantic_task", False)
        ),
        "integrated_raw_semantics": bool(
            integrated_audit_checks.get("semantic_raw", False)
        ),
        "paired_target_only_semantics": bool(
            paired_audit_checks.get("semantic_zero", False)
        ),
        "paired_selection_replay": bool(
            paired_audit_checks.get("selection_replay", False)
        ),
        "paired_bootstrap_non_gating": bool(
            paired_audit_checks.get("bootstrap_non_gating", False)
        ),
    }
    optional_count = int(sum(optional.values()))
    formula_terms = {
        "all_mandatory_scientific_gates": bool(all(mandatory.values())),
        "minimum_optional_gate_count": optional_count >= 2,
        "paired_ooa_safety_utility": bool(all(paired_checks.values())),
        "all_ooa_semantic_checks": bool(all(ooa_semantics.values())),
        "all_five_block_integrity": bool(all(block_integrity.values())),
        "all_five_block_independent_audits": bool(all(block_audits.values())),
    }
    top_tier = bool(all(formula_terms.values()))
    return {
        "stage": "V3.1A_Integrated_Independent_Confirmation_Final_Adjudication",
        "mandatory_gates": mandatory,
        "optional_gates": optional,
        "optional_gate_count": optional_count,
        "block_integrity": block_integrity,
        "block_independent_audits": block_audits,
        "paired_checks": paired_checks,
        "ooa_semantic_checks": ooa_semantics,
        "formula_terms": formula_terms,
        "v31a_top_tier_methodological_candidate": top_tier,
        "methodological_confirmation_complete": True,
        "observed_data_identification_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "interpretation": (
            "frozen methodological confirmation passed; observed-data, clinical, "
            "external-validation, and policy claims remain closed"
            if top_tier
            else "frozen methodological confirmation failed; downstream claims remain closed"
        ),
    }


def main() -> None:
    config_path = ROOT / "configs/v31a_confirmation_v1.json"
    config = _load(config_path)
    output = ROOT / config["output_directory"]
    paths = {
        "gate_role": output / "role/formal/v3_confirmation_role_gate.json",
        "gate_source": output / "source/formal/v3_confirmation_source_gate.json",
        "gate_effect": output / "effect/formal/v3_confirmation_effect_gate.json",
        "gate_q": output / "q/formal/v3_confirmation_q_gate.json",
        "gate_integrated": output
        / "integrated/formal/v31a_confirmation_integrated_gate.json",
        "gate_paired": output
        / "target_only_companion/formal/v31a_confirmation_target_only_gate.json",
        "integrity_role": output / "role/formal/v3_confirmation_role_integrity.json",
        "integrity_source": output
        / "source/formal/v3_confirmation_source_integrity.json",
        "integrity_effect": output
        / "effect/formal/v3_confirmation_effect_integrity.json",
        "integrity_q": output / "q/formal/v3_confirmation_q_integrity.json",
        "integrity_integrated": output
        / "integrated/formal/v31a_confirmation_integrated_integrity.json",
        "integrity_paired": output
        / "target_only_companion/formal/v31a_confirmation_target_only_integrity.json",
        "audit_role": output
        / "posthoc_audit/role_formal_independent_recalculation.json",
        "audit_source": output
        / "posthoc_audit/source_formal_independent_recalculation.json",
        "audit_effect": output
        / "posthoc_audit/effect_formal_independent_recalculation.json",
        "audit_q": output
        / "posthoc_audit/q/independent_recalculation_formal.json",
        "audit_integrated": output
        / "posthoc_audit/integrated_formal_independent_recalculation.json",
        "audit_paired": output
        / "posthoc_audit/target_only_companion_formal_independent_recalculation.json",
    }
    gates = {
        name: _load(paths[f"gate_{name}"])
        for name in ("role", "source", "effect", "q", "integrated", "paired")
    }
    integrities = {
        name: _load(paths[f"integrity_{name}"])
        for name in ("role", "source", "effect", "q", "integrated", "paired")
    }
    audits = {
        name: _load(paths[f"audit_{name}"])
        for name in ("role", "source", "effect", "q", "integrated", "paired")
    }
    decision = build_adjudication(gates, integrities, audits)
    decision.update(
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "contract_sha256": _sha256(ROOT / config["contract"]),
            "companion_addendum_sha256": _sha256(
                ROOT / "V3_1A_CONFIRMATION_I_COMPANION_ADDENDUM.md"
            ),
            "config_sha256": _sha256(config_path),
            "adjudicator_sha256": _sha256(Path(__file__).resolve()),
            "input_sha256": {
                str(path.relative_to(ROOT)): _sha256(path)
                for path in paths.values()
            },
            "legacy_or_development_inputs_used": False,
        }
    )
    destination = output / "v31a_confirmation_final_adjudication.json"
    destination.write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
