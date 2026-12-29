import unittest
from pathlib import Path

from scripts.preflight_v31b_validation import CONFIG, ROOT, build_report


class V31BValidationFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build_report(CONFIG)

    def test_preflight_contract_is_fully_satisfied(self):
        failed = [
            name for name, value in self.report["checks"].items() if not value
        ]
        self.assertEqual(failed, [])
        self.assertTrue(self.report["preflight_pass"])

    def test_tau_is_reconstructed_from_independent_selection_evidence(self):
        self.assertEqual(self.report["facts"]["selected_tau"], 0.1)
        self.assertTrue(self.report["checks"]["selection_evidence_hashes"])
        self.assertTrue(self.report["checks"]["selected_tau_identity"])

    def test_fresh_validation_budget_is_exact(self):
        self.assertEqual(self.report["facts"]["validation_tasks"], 48)
        self.assertEqual(self.report["facts"]["validation_refits"], 1152)
        self.assertTrue(self.report["checks"]["validation_matrix_two_by_three"])
        self.assertTrue(self.report["checks"]["seed_envelopes_disjoint"])

    def test_all_outputs_remain_inside_project(self):
        self.assertTrue(CONFIG.resolve().is_relative_to(ROOT))
        self.assertTrue(self.report["checks"]["paths_inside_project"])


if __name__ == "__main__":
    unittest.main()
