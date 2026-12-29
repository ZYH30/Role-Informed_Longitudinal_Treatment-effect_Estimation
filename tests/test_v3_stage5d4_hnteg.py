from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from scripts.run_fixed_target_propensity_benchmark import fold_assignments
from scripts.run_v3_stage5d4_hnteg_dual_sentinel import (
    LATENT_ENDPOINT,
    SHARED_ENDPOINT,
    build_gate,
)
from src.estimation.v3_history_necessity_target_equivalence import (
    ANCHOR,
    HISTORY,
    PRIMARY,
    independent_selection_estimation_hnteg,
    practical_non_equivalence_evidence,
)
from src.simulation.v3_q_robustness_dgp import simulate_v3_q_robustness_dgp


ROOT = Path(__file__).resolve().parents[1]


class Stage5D4HNTEGTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (ROOT / "configs/v3_stage5d4_hnteg_dual_sentinel_v1.json").read_text(
                encoding="utf-8"
            )
        )
        cls.stage2 = json.loads(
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
        cls.selection = simulate_v3_q_robustness_dgp(
            240, 992301, base, 1.0, "mild_nonlinear", 0.9, structure
        )
        cls.estimation = simulate_v3_q_robustness_dgp(
            240, 992302, base, 1.0, "mild_nonlinear", 0.9, structure
        )
        (
            cls.predictions,
            cls.q_fits,
            cls.behavior_fits,
            cls.shift_rows,
            cls.selector,
        ) = independent_selection_estimation_hnteg(
            cls.selection,
            fold_assignments(240, 3, 992303),
            cls.estimation,
            fold_assignments(240, 3, 992304),
            cls.stage2["fixed_policy"],
            cls.config,
            992305,
            992306,
            992307,
        )

    def test_practical_non_equivalence_selects_material_shift_only(self) -> None:
        assignments = np.tile(np.arange(3), 100)
        anchor = np.linspace(-0.02, 0.02, 300)
        large, _ = practical_non_equivalence_evidence(
            anchor, anchor + 0.02, assignments, 0.005, 1.2815515655446004
        )
        equal, _ = practical_non_equivalence_evidence(
            anchor, anchor, assignments, 0.005, 1.2815515655446004
        )
        self.assertTrue(large["history_non_equivalence_pass"])
        self.assertFalse(equal["history_non_equivalence_pass"])

    def test_pipeline_is_complete_honest_and_binary(self) -> None:
        self.assertEqual(set(self.predictions), {ANCHOR, HISTORY, PRIMARY})
        self.assertEqual(len(self.q_fits), 12)
        self.assertEqual(len(self.behavior_fits), 9)
        self.assertEqual(len(self.shift_rows), 4)
        self.assertTrue(self.q_fits["outcome_converged"].all())
        self.assertTrue(self.behavior_fits["history_only"].all())
        self.assertFalse(self.selector["selection_uses_truth"])
        self.assertFalse(self.selector["selection_uses_oracle_u"])
        self.assertFalse(self.selector["selection_uses_dgp_structure_label"])
        self.assertIn(float(self.selector["selected_alpha"]), (0.0, 1.0))

    def test_selected_prediction_is_exact_endpoint(self) -> None:
        expected = (
            self.predictions[HISTORY]
            if self.selector["selected_alpha"] == 1.0
            else self.predictions[ANCHOR]
        )
        np.testing.assert_array_equal(self.predictions[PRIMARY], expected)
        self.assertLessEqual(self.selector["endpoint_identity_error"], 1e-15)

    def test_margin_and_budget_are_frozen(self) -> None:
        self.assertEqual(self.config["target_shift"]["practical_margin"], 0.005)
        blocks = self.config["blocks"]
        self.assertEqual(2 * int(blocks["smoke"]["replications"]), 2)
        self.assertEqual(2 * 4 * int(blocks["pilot"]["replications"]), 80)
        contract = (ROOT / self.config["contract"]).read_text(encoding="utf-8")
        self.assertIn("0.005", contract)
        self.assertIn("alpha=1", contract)

    def test_seed_envelopes_are_disjoint_and_bounded(self) -> None:
        stride = self.config["seed_stride"]
        maximum_offset = max(map(int, self.config["seed_offsets"].values()))

        def envelope(block: dict, cells: int) -> tuple[int, int]:
            start = int(block["random_seed"])
            end = (
                start
                + int(stride["endpoint"])
                + (cells - 1) * int(stride["cell"])
                + (int(block["replications"]) - 1) * int(stride["replication"])
                + maximum_offset
            )
            return start, end

        smoke = envelope(self.config["blocks"]["smoke"], 1)
        pilot = envelope(self.config["blocks"]["pilot"], 4)
        self.assertLess(smoke[1], pilot[0])
        self.assertLess(pilot[1], int(self.config["bootstrap"]["seed"]))
        self.assertLess(int(self.config["bootstrap"]["seed"]), 1_920_000_000)

    def _gate_frames(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        aggregate = pd.DataFrame(
            [
                {
                    "endpoint": LATENT_ENDPOINT,
                    "method": ANCHOR,
                    "pooled_rmse": 0.020,
                    "mean_cell_absolute_bias": 0.020,
                },
                {
                    "endpoint": LATENT_ENDPOINT,
                    "method": HISTORY,
                    "pooled_rmse": 0.0095,
                    "mean_cell_absolute_bias": 0.002,
                },
                {
                    "endpoint": LATENT_ENDPOINT,
                    "method": PRIMARY,
                    "pooled_rmse": 0.010,
                    "mean_cell_absolute_bias": 0.002,
                },
            ]
        )
        rows = []
        for endpoint in (SHARED_ENDPOINT, LATENT_ENDPOINT):
            for cell in range(4):
                rows.append(
                    {
                        "endpoint": endpoint,
                        "cell_id": f"B0{cell}",
                        "primary_bias": 0.002,
                        "anchor_bias": 0.020 if endpoint == LATENT_ENDPOINT else 0.0018,
                        "relative_rmse_improvement_vs_anchor": 0.50 if endpoint == LATENT_ENDPOINT else -0.05,
                        "absolute_bias_improvement_vs_anchor": 0.018 if endpoint == LATENT_ENDPOINT else -0.0002,
                        "shift_toward_truth": endpoint == LATENT_ENDPOINT,
                    }
                )
        selector = pd.DataFrame(
            [
                {
                    "endpoint": SHARED_ENDPOINT,
                    "departure_rate": 0.20,
                    "mean_selected_alpha": 0.20,
                    "weight_pass_rate": 1.0,
                    "convergence_pass_rate": 1.0,
                    "truth_free_rate": 1.0,
                },
                {
                    "endpoint": LATENT_ENDPOINT,
                    "departure_rate": 0.80,
                    "mean_selected_alpha": 0.80,
                    "weight_pass_rate": 1.0,
                    "convergence_pass_rate": 1.0,
                    "truth_free_rate": 1.0,
                },
            ]
        )
        return aggregate, pd.DataFrame(rows), selector

    def test_dual_sentinel_gate_can_pass_without_opening_inference(self) -> None:
        aggregate, comparison, selector = self._gate_frames()
        gate = build_gate(
            self.config,
            "pilot",
            aggregate,
            comparison,
            selector,
            {"integrity_pass": True},
        )
        self.assertTrue(gate["hnteg_dual_sentinel_pass"])
        self.assertTrue(gate["full_q_structure_bridge_open"])
        self.assertFalse(gate["stage5d_inference_open"])
        self.assertFalse(gate["v3_d10_full_pass"])
        self.assertFalse(gate["policy_open"])

    def test_selector_failure_closes_bridge(self) -> None:
        aggregate, comparison, selector = self._gate_frames()
        selector.loc[
            selector["endpoint"].eq(LATENT_ENDPOINT),
            ["departure_rate", "mean_selected_alpha"],
        ] = [0.40, 0.40]
        gate = build_gate(
            self.config,
            "pilot",
            aggregate,
            comparison,
            selector,
            {"integrity_pass": True},
        )
        self.assertFalse(
            gate["selector_discrimination"]["checks"]["latent_departure_rate"]
        )
        self.assertFalse(gate["hnteg_dual_sentinel_pass"])
        self.assertFalse(gate["full_q_structure_bridge_open"])

    def test_shared_scientific_failure_closes_bridge(self) -> None:
        aggregate, comparison, selector = self._gate_frames()
        comparison.loc[
            comparison["endpoint"].eq(SHARED_ENDPOINT),
            "relative_rmse_improvement_vs_anchor",
        ] = -0.30
        gate = build_gate(
            self.config,
            "pilot",
            aggregate,
            comparison,
            selector,
            {"integrity_pass": True},
        )
        self.assertFalse(gate["shared_reference"]["checks"]["mean_rmse_guardrail"])
        self.assertFalse(gate["hnteg_dual_sentinel_pass"])
        self.assertFalse(gate["full_q_structure_bridge_open"])


if __name__ == "__main__":
    unittest.main()
