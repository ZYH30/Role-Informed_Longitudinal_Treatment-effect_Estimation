from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from scripts import run_v3_stage5d4_hnteg_dual_sentinel as parent
from scripts.run_v3_stage5d5_hnteg_inference_reachability import (
    ANCHOR,
    HISTORY,
    build_gate,
    leave_group_selection_stability,
    seed_envelope,
)


ROOT = Path(__file__).resolve().parents[1]


class Stage5D5HNTEGInferenceReachabilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (
                ROOT
                / "configs/v3_stage5d5_hnteg_inference_reachability_v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.parent = json.loads(
            (ROOT / cls.config["parent_stage5d4_config"]).read_text(encoding="utf-8")
        )

    def test_budget_is_bounded_and_coverage_is_not_claimed(self) -> None:
        smoke = self.config["blocks"]["smoke"]
        reachability = self.config["blocks"]["reachability"]
        self.assertEqual(2 * 1 * int(smoke["replications"]), 2)
        self.assertEqual(2 * 4 * int(reachability["replications"]), 16)
        self.assertEqual(int(reachability["delete_groups"]), 6)
        self.assertEqual(int(self.config["execution"]["maximum_reachability_wall_minutes"]), 20)
        self.assertTrue(self.config["reachability_only"])
        self.assertFalse(self.config["formal_coverage_contract_open"])
        self.assertFalse(self.config["stage5d_inference_open"])
        self.assertFalse(self.config["v3_d10_full_pass"])

    def test_seed_blocks_are_disjoint_from_parent(self) -> None:
        new = [seed_envelope(self.config, block) for block in self.config["blocks"].values()]
        old = [parent.seed_envelope(self.parent, block) for block in self.parent["blocks"].values()]
        self.assertLess(new[0][1], new[1][0])
        self.assertTrue(all(candidate[0] > prior[1] for candidate in new for prior in old))
        self.assertLessEqual(max(value[1] for value in new), 2**32 - 1)

    def test_leave_group_stability_is_diagnostic_and_truth_free(self) -> None:
        rows = 24
        assignments = np.arange(rows) % 3
        groups = np.arange(rows) % 4
        anchor = np.zeros(rows)
        history = np.full(rows, 0.02)
        selector = {
            "selected_alpha": 1.0,
            "weight_brake_pass": True,
            "convergence_brake_pass": True,
        }
        output = leave_group_selection_stability(
            anchor,
            history,
            assignments,
            groups,
            selector,
            self.config["target_shift"],
        )
        self.assertEqual(len(output), 4)
        self.assertTrue(output["leave_group_selected_architecture"].eq(HISTORY).all())
        self.assertTrue(output["matches_full_selection"].all())
        self.assertFalse(output["used_as_variance_component"].any())
        self.assertFalse(output["selection_uses_truth"].any())
        self.assertFalse(output["selection_uses_oracle_u"].any())

    def test_gate_opens_only_formal_contract(self) -> None:
        integrity = {"integrity_pass": True, "checks": {"formula": True}}
        gate = build_gate(self.config, "reachability", integrity)
        self.assertTrue(gate["reachability_pass"])
        self.assertTrue(gate["formal_coverage_contract_open"])
        self.assertFalse(gate["stage5d_inference_open"])
        self.assertFalse(gate["v3_d10_full_pass"])
        self.assertFalse(gate["integrated_confirmation_open"])
        self.assertFalse(gate["policy_open"])
        smoke_gate = build_gate(self.config, "smoke", integrity)
        self.assertTrue(smoke_gate["smoke_pass"])
        self.assertFalse(smoke_gate["formal_coverage_contract_open"])

    def test_frozen_reachability_and_independent_audit_pass(self) -> None:
        output = (
            ROOT
            / self.config["output_directory"]
            / "reachability"
            / "v3_stage5d5_gate.json"
        )
        audit = (
            ROOT
            / self.config["output_directory"]
            / "posthoc_audit"
            / "independent_recalculation_reachability.json"
        )
        gate = json.loads(output.read_text(encoding="utf-8"))
        audited = json.loads(audit.read_text(encoding="utf-8"))
        self.assertTrue(gate["reachability_pass"])
        self.assertTrue(audited["audit_pass"])
        self.assertTrue(audited["gate_agreement"])
        self.assertEqual(audited["hash_mismatches"], [])
        self.assertEqual(audited["observed_refit_rows"], 96)


if __name__ == "__main__":
    unittest.main()
