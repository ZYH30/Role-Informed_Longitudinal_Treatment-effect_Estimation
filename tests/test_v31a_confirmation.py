from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

import pandas as pd

from scripts.adjudicate_v31a_confirmation import build_adjudication
from scripts.run_v31a_confirmation_target_only_companion import (
    build_gate,
    build_summary,
)


ROOT = Path(__file__).resolve().parents[1]


class TestV31AConfirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs/v31a_confirmation_v1.json").read_text(
                encoding="utf-8"
            )
        )

    def test_five_block_budgets_and_fresh_seed_domain(self) -> None:
        config = self.config
        budgets = {
            "role": len(config["role_confirmation"]["cells"])
            * int(config["role_confirmation"]["formal"]["replications"]),
            "effect": len(config["effect_confirmation"]["cells"])
            * int(config["effect_confirmation"]["formal"]["replications"]),
            "source": len(config["source_confirmation"]["scenarios"])
            * int(config["source_confirmation"]["formal"]["replications"]),
            "q": len(config["q_confirmation"]["structures"])
            * len(config["q_confirmation"]["cells"])
            * int(config["q_confirmation"]["formal"]["replications"]),
            "integrated": len(config["integrated_confirmation"]["sentinels"])
            * int(config["integrated_confirmation"]["formal"]["replications"]),
        }
        self.assertEqual(
            budgets,
            {"role": 240, "effect": 120, "source": 500, "q": 90, "integrated": 90},
        )
        seeds = [
            config["role_confirmation"]["formal"]["random_seed"],
            config["effect_confirmation"]["formal"]["random_seed"],
            config["source_confirmation"]["formal"]["random_seed"],
            config["integrated_confirmation"]["formal"]["random_seed"],
            config["q_confirmation"]["formal"]["random_seed"],
        ]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(4_000_000_000 < int(seed) < 2**32 for seed in seeds))

    def test_paired_gate_uses_only_frozen_safety_thresholds(self) -> None:
        rows = []
        expected = ["PASS", "PASS", "PASS", "FAIL", "UNCERTAIN", "UNCERTAIN"]
        for index, state in enumerate(expected):
            rows.append(
                {
                    "sentinel_id": f"I{index}",
                    "candidate_mechanism_group": state,
                    "candidate_error": 0.9,
                    "target_only_error": 1.0,
                    "candidate_squared_error": 0.81,
                    "target_only_squared_error": 1.0,
                    "candidate_final_source_borrowing": state == "PASS",
                }
            )
        comparison = pd.DataFrame(rows)
        summary = build_summary(comparison)
        gate = build_gate(
            self.config,
            "formal",
            summary,
            comparison.assign(candidate_source_expected_state=expected),
            {"integrity_pass": True},
        )
        self.assertTrue(gate["paired_ooa_safety_utility_pass"])
        self.assertFalse(gate["bootstrap_changes_gate"])
        comparison.loc[comparison["sentinel_id"].eq("I5"), "candidate_error"] = 1.5
        comparison["candidate_squared_error"] = comparison["candidate_error"] ** 2
        failed = build_gate(
            self.config,
            "formal",
            build_summary(comparison),
            comparison.assign(candidate_source_expected_state=expected),
            {"integrity_pass": True},
        )
        self.assertFalse(failed["paired_ooa_safety_utility_pass"])
        self.assertFalse(failed["scientific_checks"]["sentinel_rmse_safety"])

    def _adjudication_inputs(self):
        gates = {
            "role": {
                "v3_d1_confirmation_pass": True,
                "v3_d2_confirmation_pass": True,
            },
            "source": {
                "d3_confirmation_pass": True,
                "d4_confirmation_pass": True,
                "d8_confirmation_pass": True,
            },
            "effect": {"d5_confirmation_pass": True, "d6_confirmation_pass": True},
            "q": {"d10_confirmation_pass": True},
            "integrated": {
                "d7_confirmation_pass": True,
                "ooa_semantic_integrity_pass": True,
            },
            "paired": {"paired_ooa_safety_utility_pass": True},
        }
        integrities = {
            name: {"integrity_pass": True}
            for name in ("role", "source", "effect", "q", "integrated", "paired")
        }
        audits = {
            name: {"audit_pass": True, "checks": {}}
            for name in ("role", "source", "effect", "q", "integrated", "paired")
        }
        audits["integrated"]["checks"] = {
            "semantic_task": True,
            "semantic_raw": True,
        }
        audits["paired"]["checks"] = {
            "semantic_zero": True,
            "selection_replay": True,
            "bootstrap_non_gating": True,
        }
        return gates, integrities, audits

    def test_final_formula_requires_mandatory_and_two_optional_gates(self) -> None:
        gates, integrities, audits = self._adjudication_inputs()
        passed = build_adjudication(gates, integrities, audits)
        self.assertTrue(passed["v31a_top_tier_methodological_candidate"])
        mandatory_failure = deepcopy(gates)
        mandatory_failure["integrated"]["d7_confirmation_pass"] = False
        self.assertFalse(
            build_adjudication(mandatory_failure, integrities, audits)[
                "v31a_top_tier_methodological_candidate"
            ]
        )
        optional_failure = deepcopy(gates)
        optional_failure["role"]["v3_d2_confirmation_pass"] = False
        optional_failure["effect"]["d6_confirmation_pass"] = False
        decision = build_adjudication(optional_failure, integrities, audits)
        self.assertEqual(decision["optional_gate_count"], 1)
        self.assertFalse(decision["v31a_top_tier_methodological_candidate"])

    def test_companion_smoke_resume_and_audit(self) -> None:
        output = ROOT / self.config["output_directory"]
        manifest = json.loads(
            (
                output / "target_only_companion/smoke/run_manifest.json"
            ).read_text(encoding="utf-8")
        )
        gate = json.loads(
            (
                output
                / "target_only_companion/smoke/v31a_confirmation_target_only_gate.json"
            ).read_text(encoding="utf-8")
        )
        audit = json.loads(
            (
                output
                / "posthoc_audit/target_only_companion_smoke_independent_recalculation.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["tasks"], 1)
        self.assertEqual(manifest["resumed_tasks"], 1)
        self.assertEqual(manifest["new_tasks"], 0)
        self.assertTrue(gate["smoke_pass"])
        self.assertTrue(audit["audit_pass"])


if __name__ == "__main__":
    unittest.main()
