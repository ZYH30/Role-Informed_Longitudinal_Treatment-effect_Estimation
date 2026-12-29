from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
import pandas as pd

from src.estimation.v31b_safety_continuous_borrowing import (
    SupportThresholds,
    normalized_slacks,
    safety_continuous_borrowing_weight,
    smoothstep_weight,
)


def _components(bound: float = 0.135) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "component": ["rate_t0", "value_t0"],
            "practical_margin": [0.15, 0.15],
            "componentwise_equivalence_lower": [-bound, -0.03],
            "componentwise_equivalence_upper": [bound, 0.04],
            "component_equivalent_iut": [True, True],
            "source_models_converged": [True, True],
            "response_models_converged": [True, True],
            "target_history_overlap_fraction": [0.92, 0.90],
            "source_weight_ess_fraction": [0.70, 0.65],
            "source_probability_clip_fraction": [0.0, 0.0],
            "maximum_weighted_absolute_smd": [0.06, 0.06],
        }
    )


def _selection(bound: float = 0.135) -> dict[str, object]:
    return {
        "decision": {
            "gate_state": "PASS",
            "history_sufficiency_qualified": True,
            "support_qualified": True,
        },
        "components": _components(bound),
        "role_core_complete": True,
    }


class TestV31BSafetyContinuousBorrowing(unittest.TestCase):
    def test_smoothstep_endpoints_monotonicity_and_flat_boundary(self) -> None:
        self.assertEqual(smoothstep_weight(-0.1, 0.1), 0.0)
        self.assertEqual(smoothstep_weight(0.0, 0.1), 0.0)
        self.assertEqual(smoothstep_weight(0.1, 0.1), 1.0)
        values = [smoothstep_weight(value, 0.1) for value in np.linspace(0, 0.1, 51)]
        self.assertTrue(np.all(np.diff(values) >= 0.0))
        epsilon = 1e-7
        derivative = smoothstep_weight(epsilon, 0.1) / epsilon
        self.assertLess(derivative, 1e-3)

    def test_component_and_support_slacks_use_frozen_normalization(self) -> None:
        slacks = normalized_slacks(_components(), SupportThresholds())
        self.assertAlmostEqual(slacks["component_minimum_slack"], 0.1)
        self.assertAlmostEqual(slacks["overlap_slack"], 0.5)
        self.assertAlmostEqual(slacks["ess_slack"], (0.65 - 0.25) / 0.75)
        self.assertAlmostEqual(slacks["clipping_slack"], 1.0)
        self.assertAlmostEqual(slacks["balance_slack"], 0.6)
        self.assertAlmostEqual(slacks["minimum_slack"], 0.1)

    def test_pass_weight_matches_formula_and_changes_smoothly(self) -> None:
        result = safety_continuous_borrowing_weight(_selection(), 0.2)
        self.assertTrue(result.eligible)
        self.assertAlmostEqual(result.weight, 0.5)
        closer = safety_continuous_borrowing_weight(_selection(0.1425), 0.2)
        self.assertGreater(result.weight, closer.weight)
        self.assertGreater(closer.weight, 0.0)

    def test_every_safety_failure_forces_exact_zero(self) -> None:
        mutations = [
            ("gate", lambda x: x["decision"].update(gate_state="UNCERTAIN")),
            ("history", lambda x: x["decision"].update(history_sufficiency_qualified=False)),
            ("support", lambda x: x["decision"].update(support_qualified=False)),
            ("role", lambda x: x.update(role_core_complete=False)),
            ("component", lambda x: x["components"].__setitem__("component_equivalent_iut", [False, True])),
            ("source convergence", lambda x: x["components"].__setitem__("source_models_converged", [False, True])),
            ("response convergence", lambda x: x["components"].__setitem__("response_models_converged", [False, True])),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                selection = deepcopy(_selection())
                mutate(selection)
                result = safety_continuous_borrowing_weight(selection, 0.1)
                self.assertFalse(result.eligible)
                self.assertEqual(result.weight, 0.0)
                self.assertTrue(result.zero_reason)

    def test_refit_must_recompute_weight_from_its_own_margin(self) -> None:
        full = safety_continuous_borrowing_weight(_selection(0.10), 0.2)
        refit = safety_continuous_borrowing_weight(_selection(0.149), 0.2)
        self.assertGreater(full.weight, refit.weight)
        self.assertGreater(refit.weight, 0.0)
        self.assertNotEqual(full.minimum_slack, refit.minimum_slack)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            smoothstep_weight(0.1, 0.0)
        broken = _components().drop(columns=["practical_margin"])
        selection = _selection()
        selection["components"] = broken
        with self.assertRaises(ValueError):
            safety_continuous_borrowing_weight(selection, 0.1)


if __name__ == "__main__":
    unittest.main()
