import json
import unittest

import pandas as pd

from scripts.extract_eicu_strict_iv_external_panel import (
    PROJECT_ROOT,
    RAW_IDENTIFIER_COLUMNS,
    build_panel_query,
    effective_configs,
    validate_panel,
)


class EicuStrictIvExternalPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = PROJECT_ROOT / "configs/eicu_strict_iv_external_panel_v1.json"
        cls.config = json.loads(cls.config_path.read_text(encoding="utf-8"))
        cls.parent, cls.grid, _ = effective_configs(cls.config)
        cls.query = build_panel_query(cls.config, cls.parent, cls.grid)

    def test_contract_is_frozen_pre_effect(self) -> None:
        self.assertEqual(self.config["version"], "1.0-frozen-pre-effect")
        self.assertFalse(self.config["treatment_outcome_contrasts_computed"])
        self.assertFalse(self.config["clinical_effect_interpretation_gate_open"])
        self.assertFalse(self.config["policy_gate_open"])

    def test_histories_are_strictly_before_decision(self) -> None:
        self.assertGreaterEqual(self.query.count("< d.decision_offset"), 5)
        self.assertIn("g.event_offset < d.decision_offset", self.query)
        self.assertIn("l.event_offset < d.decision_offset", self.query)
        self.assertIn("v.observationoffset < d.decision_offset", self.query)
        self.assertIn("m.event_offset < d.decision_offset", self.query)
        self.assertIn("i.intakeoutputoffset < d.decision_offset", self.query)

    def test_outcomes_join_only_at_final_panel(self) -> None:
        before_final = self.query.split("final_panel AS", 1)[0]
        decision_base = before_final.split("decision_base AS", 1)[1]
        self.assertNotIn("JOIN outcomes", decision_base)
        self.assertIn("JOIN outcomes o", self.query.split("final_panel AS", 1)[1])

    def test_decision_action_join_has_unambiguous_keys(self) -> None:
        decision_base = self.query.split("decision_base AS", 1)[1].split(
            "action_history AS", 1
        )[0]
        self.assertIn(
            "SELECT patientunitstayid FROM common_cohort", decision_base
        )
        self.assertIn("d.hospitalid = a.hospitalid", decision_base)
        self.assertNotIn("USING (patientunitstayid, hospitalid", decision_base)

    def test_identifiers_are_hashed_in_output(self) -> None:
        final_select = self.query.split("final_panel AS", 1)[1]
        self.assertIn("TO_HEX(SHA256", final_select)
        self.assertIn("AS stay_key", final_select)
        self.assertIn("AS hospital_key", final_select)
        final_projection = final_select.split("FROM action_history", 1)[0]
        for column in RAW_IDENTIFIER_COLUMNS:
            self.assertNotIn(f"AS {column}", final_projection)

    def test_frozen_counts_match_completed_feasibility(self) -> None:
        expected = self.config["expected"]
        self.assertEqual(expected["stage_rows"], {"0": 45282, "1": 43280, "2": 39680})
        self.assertEqual(expected["stage_action_one"], {"0": 7236, "1": 6428, "2": 4965})
        self.assertEqual(expected["landmark_recorded_death"], 839)
        self.assertEqual(expected["landmark_documented_hypoglycemia"], 1034)

    def test_validator_accepts_consistent_synthetic_panel(self) -> None:
        config = json.loads(json.dumps(self.config))
        config["expected"] = {
            "stage_rows": {"0": 2, "1": 1, "2": 1},
            "stage_action_one": {"0": 1, "1": 1, "2": 0},
            "stage_prior_off": {"0": 1, "1": 0, "2": 0},
            "stage_prior_on": {"0": 1, "1": 1, "2": 1},
            "landmark_recorded_death": 1,
            "landmark_documented_hypoglycemia": 1,
            "landmark_composite": 2,
            "hospitals": 2,
        }
        rows = []
        for stay, hospital, stages, action, death, hypo in [
            ("s1", "h1", [0, 1, 2], [1, 1, 0], True, False),
            ("s2", "h2", [0], [0], False, True),
        ]:
            for position, stage in enumerate(stages):
                rows.append(
                    {
                        "stay_key": stay,
                        "healthsystem_key": stay,
                        "patient_key": stay,
                        "hospital_key": hospital,
                        "decision_index": stage,
                        "a_iv_event": action[position],
                        "prior_positive_state": stay == "s1",
                        "recorded_death_by_24h": death,
                        "unit_death_by_24h": death,
                        "hospital_death_by_24h": death,
                        "documented_hypoglycemia_lt54": hypo,
                        "primary_outcome": death or hypo,
                        "followup_glucose_rows": 1,
                        "followup_glucose_min": 40 if hypo else 100,
                    }
                )
        audit = validate_panel(pd.DataFrame(rows), config)
        self.assertTrue(audit["all_integrity_checks_pass"])


if __name__ == "__main__":
    unittest.main()
