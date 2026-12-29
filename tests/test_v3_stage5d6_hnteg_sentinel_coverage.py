from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_v3_stage5d5_hnteg_inference_reachability import seed_envelope as parent_seed_envelope
from scripts.run_v3_stage5d6_hnteg_sentinel_coverage import (
    ANCHOR,
    HISTORY,
    build_cell_performance,
    build_gate,
    build_performance_margins,
    load_checkpoint,
    seed_envelope,
    validate_checkpoint_result,
    write_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]


def checkpoint_fixture(groups: int) -> dict[str, list[dict[str, object]]]:
    return {
        "inference": [{"estimate": 0.0}],
        "selectors": [{"selected_alpha": 0.0}],
        "selection_q_diagnostics": [{"fold": index} for index in range(6)],
        "behavior_diagnostics": [{"fold": index} for index in range(9)],
        "shift_diagnostics": [{"fold": index} for index in range(4)],
        "selection_stability": [{"deleted_selection_group": index} for index in range(groups)],
        "full_q_diagnostics": [{"fold": index} for index in range(3)],
        "estimation_refits": [{"deleted_group": index} for index in range(groups)],
        "task_integrity": [
            {"patient_trajectory_written": False, "hidden_u_written": False}
        ],
    }


class Stage5D6HNTEGSentinelCoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs/v3_stage5d6_hnteg_sentinel_coverage_v1.json").read_text(
                encoding="utf-8"
            )
        )
        cls.parent = json.loads(
            (ROOT / cls.config["parent_stage5d5_config"]).read_text(encoding="utf-8")
        )

    def test_formal_budget_and_long_run_guard_are_frozen(self) -> None:
        formal = self.config["blocks"]["formal"]
        self.assertEqual(2 * 4 * int(formal["replications"]), 240)
        self.assertEqual(int(formal["delete_groups"]), 12)
        self.assertEqual(int(self.config["execution"]["maximum_formal_wall_minutes"]), 240)
        self.assertEqual(
            int(self.config["execution"]["long_run_visible_5h_limit_threshold_percent"]),
            10,
        )
        self.assertTrue(self.config["formal_launch_requires_runtime_authorization"])
        self.assertFalse(self.config["stage5d_inference_open"])
        self.assertFalse(self.config["v3_d10_full_pass"])

    def test_seed_blocks_are_new_disjoint_and_uint32(self) -> None:
        new = [seed_envelope(self.config, block) for block in self.config["blocks"].values()]
        parent = [
            parent_seed_envelope(self.parent, block)
            for block in self.parent["blocks"].values()
        ]
        self.assertLess(new[0][1], new[1][0])
        self.assertTrue(all(candidate[0] > prior[1] for candidate in new for prior in parent))
        self.assertLessEqual(max(value[1] for value in new), 2**32 - 1)

    def test_checkpoint_roundtrip_requires_both_fingerprints(self) -> None:
        result = checkpoint_fixture(4)
        validate_checkpoint_result(result, 4)
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            path = Path(directory) / "task.json.gz"
            write_checkpoint(path, "task", result, 1.25, "config-hash", "runner-hash", 4)
            loaded, elapsed = load_checkpoint(
                path, "task", "config-hash", "runner-hash", 4
            )
            self.assertEqual(loaded, result)
            self.assertEqual(elapsed, 1.25)
            with self.assertRaises(AssertionError):
                load_checkpoint(path, "task", "wrong", "runner-hash", 4)

    def test_checkpoint_rejects_patient_output(self) -> None:
        result = checkpoint_fixture(4)
        result["task_integrity"][0]["patient_trajectory_written"] = True
        with self.assertRaises(AssertionError):
            validate_checkpoint_result(result, 4)

    def test_calibrated_formal_summary_opens_only_structure_stage(self) -> None:
        rows = []
        for endpoint_index, endpoint in enumerate(
            ("shared_reference", "s10_latent_residual_case_mix")
        ):
            architecture = ANCHOR if endpoint_index == 0 else HISTORY
            for cell_index in range(4):
                for replication in range(30):
                    error = 0.01 if replication % 2 == 0 else -0.01
                    covered = replication != 0
                    rows.append(
                        {
                            "endpoint": endpoint,
                            "cell_id": f"B{cell_index:02d}",
                            "replication": replication,
                            "selected_architecture": architecture,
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
        selectors = pd.DataFrame(
            [
                {
                    "endpoint": "shared_reference",
                    "tasks": 120,
                    "departure_rate": 0.05,
                    "mean_selected_alpha": 0.05,
                },
                {
                    "endpoint": "s10_latent_residual_case_mix",
                    "tasks": 120,
                    "departure_rate": 0.95,
                    "mean_selected_alpha": 0.95,
                },
            ]
        )
        integrity = {"integrity_pass": True, "checks": {"all": True}}
        gate = build_gate(
            self.config, "formal", inference, margins, cells, selectors, integrity
        )
        self.assertTrue(gate["formal_sentinel_coverage_pass"])
        self.assertTrue(gate["stage5d_structure_coverage_open"])
        self.assertFalse(gate["stage5d_inference_open"])
        self.assertFalse(gate["v3_d10_full_pass"])
        self.assertFalse(gate["policy_open"])


if __name__ == "__main__":
    unittest.main()
