from __future__ import annotations

import json
from pathlib import Path
import unittest

import pandas as pd
from scipy.stats import norm, t

from scripts.run_v31a_medium_development import _candidate_gate


ROOT = Path(__file__).resolve().parents[1]


class TestV31AMediumDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.overlay = json.loads(
            (ROOT / "configs/v31a_medium_development_v1.json").read_text()
        )

    def test_frozen_budget_and_finite_v_reachability(self) -> None:
        block = self.overlay["medium"]
        self.assertEqual(int(block["sentinel_limit"]) * int(block["replications"]), 48)
        self.assertEqual(48 * 2 * int(block["delete_groups"]), 1152)
        worst_one_component = float(
            t.ppf(0.975, int(block["delete_groups"]) - 1) / norm.ppf(0.975)
        )
        self.assertLessEqual(
            worst_one_component,
            self.overlay["gates"]["maximum_finite_v_to_normal_width_ratio"],
        )

    def test_candidate_gate_requires_all_profile_calibration(self) -> None:
        rows = [
            {
                "group_type": "overall",
                "group": "overall",
                "finite_v_coverage": 0.94,
                "sd_to_se_ratio": 0.9,
                "absolute_bias_to_mean_se": 0.1,
                "mean_se_ratio_vs_naive": 5.0,
                "source_borrowing_rate": 0.5,
            }
        ]
        rows.extend(
            {
                "group_type": "source_profile",
                "group": name,
                "finite_v_coverage": 0.94,
                "sd_to_se_ratio": 0.9,
                "absolute_bias_to_mean_se": 0.1,
                "mean_se_ratio_vs_naive": 5.0,
                "source_borrowing_rate": 0.5,
            }
            for name in ("low", "mid", "high")
        )
        performance = pd.DataFrame(rows)
        gate = _candidate_gate(
            self.overlay, performance, {"integrity_pass": True}
        )
        self.assertTrue(gate["candidate_inference_scientific_pass"])
        self.assertFalse(gate["medium_development_final_pass"])
        performance.loc[
            performance["group"].eq("mid"), "sd_to_se_ratio"
        ] = 0.54
        failed = _candidate_gate(
            self.overlay, performance, {"integrity_pass": True}
        )
        self.assertFalse(failed["candidate_inference_scientific_pass"])
        self.assertFalse(failed["scientific_checks"]["profile_sd_to_se"])

    def test_scb_trigger_thresholds_are_frozen(self) -> None:
        gates = self.overlay["gates"]
        self.assertEqual(gates["minimum_switch_se_spearman_for_scb"], 0.30)
        self.assertEqual(
            gates["minimum_top_to_bottom_switch_se_ratio_for_scb"], 1.25
        )


if __name__ == "__main__":
    unittest.main()
