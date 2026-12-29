import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_v31b_validation_companion import _binary_weight, _risk_row


ROOT = Path(__file__).resolve().parents[1]


class V31BValidationCompanionTests(unittest.TestCase):
    def test_binary_weight_requires_pass_and_complete_role_core(self):
        self.assertEqual(
            _binary_weight({"source_gate_state": "PASS", "role_core_complete": True}),
            1.0,
        )
        self.assertEqual(
            _binary_weight(
                {"source_gate_state": "UNCERTAIN", "role_core_complete": True}
            ),
            0.0,
        )
        self.assertEqual(
            _binary_weight({"source_gate_state": "PASS", "role_core_complete": False}),
            0.0,
        )

    def test_risk_row_reconstructs_calibration_and_jump(self):
        frame = pd.DataFrame(
            {
                "error": [-1.0, 1.0],
                "refit_se": [2.0, 2.0],
                "mean_absolute_refit_weight_jump": [0.1, 0.3],
            }
        )
        row = _risk_row("overall", "overall", "method", frame)
        expected_ratio = np.std([-1.0, 1.0], ddof=1) / 2.0
        self.assertAlmostEqual(row["rmse"], 1.0)
        self.assertAlmostEqual(row["sd_to_mean_se"], expected_ratio)
        self.assertAlmostEqual(row["calibration_loss"], abs(np.log(expected_ratio)))
        self.assertAlmostEqual(row["mean_absolute_refit_weight_jump"], 0.2)

    def test_validation_smoke_audits_are_fully_closed(self):
        paths = [
            ROOT
            / "results/simulation/v31b_scb_development_v1/posthoc_audit/validation_smoke_independent_audit.json",
            ROOT
            / "results/simulation/v31b_scb_development_v1/posthoc_audit/validation_companion_smoke_independent_audit.json",
        ]
        for path in paths:
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(report["audit_pass"])
            self.assertTrue(all(report["checks"].values()))

    def test_smoke_exercises_boundary_switch_with_smaller_scb_jump(self):
        path = (
            ROOT
            / "results/simulation/v31b_scb_development_v1/posthoc_audit/validation_companion_smoke_independent_audit.json"
        )
        facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
        self.assertGreater(facts["binary_mean_absolute_weight_jump"], 0.0)
        self.assertGreater(facts["scb_mean_absolute_weight_jump"], 0.0)
        self.assertLess(
            facts["scb_mean_absolute_weight_jump"],
            facts["binary_mean_absolute_weight_jump"],
        )


if __name__ == "__main__":
    unittest.main()
