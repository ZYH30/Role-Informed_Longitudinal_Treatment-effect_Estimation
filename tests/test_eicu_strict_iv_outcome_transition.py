import json
import unittest
from pathlib import Path

from scripts.audit_eicu_strict_iv_outcome_transition import (
    PROJECT_ROOT,
    build_queries,
    effective_grid_config,
    evaluate_gate,
)


class EicuStrictIvOutcomeTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = (
            PROJECT_ROOT / "configs/eicu_strict_iv_outcome_transition_v1.json"
        )
        cls.config = json.loads(cls.config_path.read_text(encoding="utf-8"))
        cls.grid_config, _ = effective_grid_config(cls.config)

    def test_queries_are_aggregate_and_transition_query_is_outcome_free(self) -> None:
        queries = build_queries(self.config, self.grid_config)
        self.assertEqual(set(queries), {"outcome_feasibility", "transition_support"})
        self.assertIn("documented_hypoglycemia", queries["outcome_feasibility"])
        self.assertNotIn("documented_hypoglycemia", queries["transition_support"])
        self.assertNotIn("hospitaldischargestatus", queries["transition_support"])
        self.assertNotIn("COUNT(*) AS rows", queries["transition_support"])
        self.assertIn("COUNT(*) AS cell_rows", queries["transition_support"])
        self.assertIn("GROUP BY t.decision_index", queries["transition_support"])

    def test_gate_requires_complete_two_sided_transition_cells(self) -> None:
        outcome = {
            "common_cohort_stays": 12000,
            "stage_zero_action_stays": 12000,
            "recorded_death_events": 200,
            "documented_hypoglycemia_events": 300,
            "followup_glucose_coverage": 0.8,
            "hospitals_with_100_stays": 25,
        }
        transitions = [
            {
                "decision_index": stage,
                "prior_positive_state": state,
                "state_rows": 100,
                "current_action_one": 20,
                "current_action_zero": 80,
            }
            for stage in range(3)
            for state in (False, True)
        ]
        gate = evaluate_gate(
            self.config,
            {
                "outcome_feasibility": [outcome],
                "transition_support": transitions,
            },
        )
        self.assertTrue(gate["outcome_transition_feasibility_gate_pass"])
        transitions[0]["current_action_one"] = 0
        gate = evaluate_gate(
            self.config,
            {
                "outcome_feasibility": [outcome],
                "transition_support": transitions,
            },
        )
        self.assertFalse(gate["outcome_transition_feasibility_gate_pass"])
