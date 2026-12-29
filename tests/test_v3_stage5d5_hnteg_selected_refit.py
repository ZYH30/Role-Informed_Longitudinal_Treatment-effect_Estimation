from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from scripts.run_fixed_target_propensity_benchmark import fold_assignments
from src.estimation.v3_hnteg_selected_refit_inference import (
    ANCHOR,
    HISTORY,
    crossfit_selected_q_contrast,
    selected_q_delete_group_refit,
)
from src.estimation.v3_honest_refit_inference import balanced_group_assignments
from src.simulation.v3_q_robustness_dgp import simulate_v3_q_robustness_dgp


ROOT = Path(__file__).resolve().parents[1]


class Stage5D5HNTEGSelectedRefitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs/v3_stage5d4_hnteg_dual_sentinel_v1.json").read_text(
                encoding="utf-8"
            )
        )
        stage2 = json.loads(
            (ROOT / cls.config["stage2_config"]).read_text(encoding="utf-8")
        )
        stage3 = json.loads(
            (ROOT / cls.config["stage3_config"]).read_text(encoding="utf-8")
        )
        base = json.loads(
            (ROOT / cls.config["base_dgp_config"]).read_text(encoding="utf-8")
        )
        structure = next(
            row for row in stage3["structures"] if row["name"] == "shared_reference"
        )
        cls.data = simulate_v3_q_robustness_dgp(
            180, 995501, base, 1.0, "mild_nonlinear", 0.9, structure
        )
        cls.assignments = fold_assignments(180, 3, 995502)
        cls.groups = balanced_group_assignments(180, 3, 995503)
        cls.policy = stage2["fixed_policy"]
        cls.deltas = cls.config["target_shift"]["deltas"]

    def test_both_fixed_architectures_are_finite_and_history_valid(self) -> None:
        for index, architecture in enumerate((ANCHOR, HISTORY)):
            values, diagnostics = crossfit_selected_q_contrast(
                self.data,
                self.assignments,
                architecture,
                self.policy,
                self.deltas,
                self.config["factorized"],
                995600 + index,
            )
            self.assertEqual(values.shape, (len(self.data),))
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(diagnostics["outcome_converged"].all())
            self.assertFalse(diagnostics["oracle_u_used"].any())
            self.assertEqual(
                int(diagnostics["evaluation_outcome_columns_read"].sum()), 0
            )
            self.assertTrue(
                diagnostics["architecture_fixed_from_independent_selection"].all()
            )

    def test_delete_group_variance_and_finite_v_formula(self) -> None:
        inference, refits, diagnostics, full_values = selected_q_delete_group_refit(
            self.data,
            self.assignments,
            self.groups,
            HISTORY,
            self.policy,
            self.deltas,
            self.config["factorized"],
            995701,
        )
        values = refits.sort_values("deleted_group")["estimate"].to_numpy()
        expected_variance = (len(values) - 1.0) / len(values) * np.sum(
            np.square(values - values.mean())
        )
        self.assertAlmostEqual(
            inference["target_delete_group_variance"], expected_variance, places=15
        )
        self.assertAlmostEqual(inference["refit_se"] ** 2, expected_variance, places=15)
        self.assertEqual(inference["finite_v_effective_df"], 2.0)
        self.assertEqual(inference["finite_v_method"], "target_t")
        self.assertTrue(inference["finite_v_point_estimate_unchanged"])
        self.assertTrue(np.isfinite(inference["finite_v_ci_lower"]))
        self.assertTrue(np.isfinite(inference["finite_v_ci_upper"]))
        self.assertTrue((refits["selected_architecture"] == HISTORY).all())
        self.assertFalse(refits["selection_rerun_on_estimation"].any())
        self.assertEqual(refits["refit_seed"].nunique(), len(refits))
        self.assertTrue(refits["q_fold_fits"].eq(3).all())
        self.assertEqual(len(diagnostics), 3)
        self.assertAlmostEqual(inference["estimate"], float(np.mean(full_values)), places=15)

    def test_anchor_refit_keeps_anchor_in_every_delete_group(self) -> None:
        inference, refits, _, full_values = selected_q_delete_group_refit(
            self.data,
            self.assignments,
            self.groups,
            ANCHOR,
            self.policy,
            self.deltas,
            self.config["factorized"],
            995801,
        )
        self.assertEqual(inference["selected_architecture"], ANCHOR)
        self.assertTrue((refits["selected_architecture"] == ANCHOR).all())
        self.assertEqual(int(refits["history_retention_violations"].sum()), 0)
        self.assertEqual(int(refits["oracle_u_use_violations"].sum()), 0)
        self.assertEqual(
            int(refits["effect_evaluation_outcome_columns_read"].sum()), 0
        )
        self.assertAlmostEqual(inference["estimate"], float(np.mean(full_values)), places=15)

    def test_unknown_architecture_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            crossfit_selected_q_contrast(
                self.data,
                self.assignments,
                "truth_selected_architecture",
                self.policy,
                self.deltas,
                self.config["factorized"],
                995901,
            )


if __name__ == "__main__":
    unittest.main()
