from __future__ import annotations

import json
from pathlib import Path
import unittest

import pandas as pd

from scripts.run_v3_stage5d6_hnteg_sentinel_coverage import (
    build_cell_performance,
    build_performance_margins,
    seed_envelope as parent_seed_envelope,
)
from scripts.run_v3_stage5d7_hnteg_structure_coverage import (
    ANCHOR,
    EXPECTED_STRUCTURES,
    HISTORY,
    PRIMARY,
    build_gate,
    build_point_tables,
    seed_envelope,
)


ROOT = Path(__file__).resolve().parents[1]


class Stage5D7HNTEGStructureCoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (
                ROOT
                / "configs/v3_stage5d7_hnteg_structure_coverage_v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.parent = json.loads(
            (ROOT / cls.config["parent_stage5d6_config"]).read_text(
                encoding="utf-8"
            )
        )

    def test_frozen_budget_and_downstream_boundary(self) -> None:
        formal = self.config["blocks"]["formal"]
        self.assertEqual(tuple(self.config["structures"]), EXPECTED_STRUCTURES)
        self.assertEqual(3 * 4 * int(formal["replications"]), 360)
        self.assertEqual(int(formal["delete_groups"]), 12)
        self.assertEqual(
            int(self.config["execution"]["maximum_formal_wall_minutes"]), 240
        )
        self.assertEqual(
            int(
                self.config["execution"][
                    "long_run_visible_5h_limit_threshold_percent"
                ]
            ),
            10,
        )
        self.assertTrue(self.config["formal_launch_requires_runtime_authorization"])
        self.assertFalse(self.config["v3_d10_full_pass"])
        self.assertFalse(self.config["integrated_confirmation_open"])
        self.assertFalse(self.config["clinical_effect_open"])
        self.assertFalse(self.config["policy_open"])

    def test_seed_blocks_are_new_disjoint_and_uint32(self) -> None:
        new = [
            seed_envelope(self.config, block)
            for block in self.config["blocks"].values()
        ]
        old = [
            parent_seed_envelope(self.parent, block)
            for block in self.parent["blocks"].values()
        ]
        self.assertLess(new[0][1], new[1][0])
        self.assertTrue(
            all(candidate[0] > prior[1] for candidate in new for prior in old)
        )
        self.assertGreater(
            int(self.config["bootstrap"]["random_seed"]), max(value[1] for value in new)
        )
        self.assertLessEqual(
            int(self.config["bootstrap"]["random_seed"]), 2**32 - 1
        )

    def test_parent_point_evidence_is_preserved_for_three_structures(self) -> None:
        stage3b = json.loads(
            (ROOT / self.config["parent_stage3b_gate"]).read_text(encoding="utf-8")
        )
        stage5d0 = json.loads(
            (ROOT / self.config["parent_stage5d0_gate"]).read_text(encoding="utf-8")
        )
        stage3b_rows = {row["structure"]: row for row in stage3b["structure_results"]}
        stage5d0_rows = {row["structure"]: row for row in stage5d0["structure_results"]}
        for structure in EXPECTED_STRUCTURES:
            self.assertTrue(stage3b_rows[structure]["structure_pass_without_integrity"])
            self.assertTrue(stage3b_rows[structure]["bootstrap_pass"])
            self.assertTrue(stage5d0_rows[structure]["structure_pass_without_integrity"])

    def test_point_tables_keep_selected_candidate_identity(self) -> None:
        rows = []
        for structure in EXPECTED_STRUCTURES:
            for cell_index in range(4):
                for replication in range(4):
                    anchor_error = 0.01 if replication % 2 == 0 else -0.01
                    history_error = 0.009 if replication % 2 == 0 else -0.009
                    rows.append(
                        {
                            "endpoint": structure,
                            "cell_id": f"B{cell_index:02d}",
                            "replication": replication,
                            "anchor_error": anchor_error,
                            "history_error": history_error,
                            "hnteg_error": history_error,
                        }
                    )
        performance, comparison, summary = build_point_tables(
            pd.DataFrame(rows), self.config["point_gates"]
        )
        self.assertEqual(len(performance), 3 * 4 * 3)
        self.assertEqual(len(comparison), 3 * 4)
        self.assertEqual(len(summary), 3)
        self.assertTrue(summary["structure_point_pass"].all())
        self.assertTrue((summary["mean_rmse_ratio_vs_candidate_oracle"] == 1.0).all())

    def test_calibrated_structure_results_open_only_confirmation_design(self) -> None:
        rows = []
        for structure in EXPECTED_STRUCTURES:
            for cell_index in range(4):
                for replication in range(30):
                    error = 0.01 if replication % 2 == 0 else -0.01
                    covered = replication != 0
                    rows.append(
                        {
                            "endpoint": structure,
                            "cell_id": f"B{cell_index:02d}",
                            "replication": replication,
                            "selected_architecture": ANCHOR,
                            "truth": 0.0,
                            "estimate": error,
                            "error": error,
                            "refit_se": 0.01,
                            "naive_se": 0.001,
                            "finite_v_covered": covered,
                            "refit_normal_covered": covered,
                            "naive_covered": False,
                            "finite_v_width": 0.044,
                            "refit_normal_width": 0.0392,
                            "finite_v_to_normal_width_ratio": 1.123,
                        }
                    )
        inference = pd.DataFrame(rows)
        margins = build_performance_margins(inference)
        cells = build_cell_performance(inference)
        stability = pd.DataFrame(
            [
                {
                    "endpoint": structure,
                    "match_rate": 0.99,
                }
                for structure in EXPECTED_STRUCTURES
            ]
        )
        point = pd.DataFrame(
            [
                {"structure": structure, "structure_point_pass": True}
                for structure in EXPECTED_STRUCTURES
            ]
        )
        gate = build_gate(
            self.config,
            "formal",
            inference,
            margins,
            cells,
            stability,
            point,
            {"integrity_pass": True, "checks": {"all": True}},
        )
        self.assertTrue(gate["formal_structure_coverage_pass"])
        self.assertTrue(gate["v3_d10_full_pass"])
        self.assertTrue(gate["integrated_confirmation_open"])
        self.assertFalse(gate["clinical_effect_open"])
        self.assertFalse(gate["external_validation_open"])
        self.assertFalse(gate["policy_open"])

    def test_checkpoint_smoke_resume_and_independent_audit_pass(self) -> None:
        root = ROOT / self.config["output_directory"]
        gate = json.loads(
            (root / "smoke/v3_stage5d7_gate.json").read_text(encoding="utf-8")
        )
        audit = json.loads(
            (root / "posthoc_audit/independent_recalculation_smoke.json").read_text(
                encoding="utf-8"
            )
        )
        manifest = json.loads(
            (root / "smoke/run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertTrue(gate["smoke_pass"])
        self.assertTrue(audit["audit_pass"])
        self.assertTrue(audit["gate_agreement"])
        self.assertEqual(audit["hash_mismatches"], [])
        self.assertEqual(int(manifest["tasks"]), 3)
        self.assertEqual(int(manifest["resumed_tasks"]), 3)
        self.assertEqual(int(manifest["new_tasks"]), 0)
        self.assertEqual(audit["observed_refits"], 12)


if __name__ == "__main__":
    unittest.main()
