import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.roles.dynamic_role_learner import RoleThresholds, learn_dynamic_roles
from src.roles.v3_nonlinear_role_learner import NonlinearEvidenceConfig
from src.roles.v3_protected_role_learner import (
    PROTECTED_ROLE_METHODS,
    ProtectedEvidenceConfig,
    build_protected_role_records,
    protected_nonlinear_evidence,
)
from src.simulation.v3_nonlinear_role_dgp import simulate_v3_nonlinear_role_dgp


ROOT = Path(__file__).resolve().parents[1]


class V3ProtectedRoleStage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(
            (ROOT / "configs/known_graph_dgp.json").read_text(encoding="utf-8")
        )

    def simulate(self, mode="interaction_only", n=600, seed=404):
        return simulate_v3_nonlinear_role_dgp(
            n,
            seed,
            self.base,
            1.0,
            mode,
            0.9,
        )

    def evidence_config(self):
        return ProtectedEvidenceConfig(
            nonlinear=NonlinearEvidenceConfig(folds=5),
            conditional_correlation_margin=0.05,
            conditional_z_threshold=2.58,
        )

    def test_nested_evidence_is_deterministic_complete_and_finite(self):
        data = self.simulate(n=500)
        first = protected_nonlinear_evidence(data, self.evidence_config(), 91)
        second = protected_nonlinear_evidence(data, self.evidence_config(), 91)
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])
        self.assertEqual(first[2], second[2])
        self.assertTrue(first[2]["integrity_pass"])
        self.assertEqual(len(first[0]), 10)
        self.assertEqual(len(first[1]), 65)
        self.assertTrue(
            np.isfinite(first[0].select_dtypes(include=[np.number])).all().all()
        )

    def test_protected_core_is_monotone_and_history_valid(self):
        data = self.simulate(mode="u_shaped", n=700, seed=505)
        evidence, _, _ = protected_nonlinear_evidence(
            data, self.evidence_config(), 92
        )
        v2 = learn_dynamic_roles(
            data,
            bootstraps=4,
            seed=93,
            thresholds=RoleThresholds(),
        )
        base = v2.loc[v2["role"].ne("treatment_history")].copy()
        base["base_adjustment"] = base["role"].isin({"C", "abstain"})
        for method in PROTECTED_ROLE_METHODS:
            records = build_protected_role_records(evidence, v2, method)
            merged = records.merge(
                base[["decision_time", "variable", "base_adjustment"]],
                on=["decision_time", "variable"],
                validate="one_to_one",
            )
            self.assertTrue(
                merged.loc[merged["base_adjustment"], "adjustment_selected"].all()
            )
            self.assertEqual(len(records), 21)
            for row in records.itertuples(index=False):
                if row.variable[0] in {"L", "Z", "K"} and row.variable[1:].isdigit():
                    self.assertLessEqual(int(row.variable[1:]), row.decision_time)

    def test_instrument_like_core_cannot_be_rescued(self):
        data = self.simulate(n=500, seed=606)
        evidence, _, _ = protected_nonlinear_evidence(
            data, self.evidence_config(), 94
        )
        v2 = learn_dynamic_roles(
            data,
            bootstraps=4,
            seed=95,
            forced=True,
            thresholds=RoleThresholds(),
        )
        arrivals = v2.loc[v2["source"].eq("learned_at_arrival")]
        instruments = arrivals.loc[
            arrivals["treatment_signal"].eq("present")
            & arrivals["outcome_signal"].eq("absent"),
            ["decision_time", "variable"],
        ]
        for row in instruments.itertuples(index=False):
            mask = evidence["decision_time"].eq(row.decision_time) & evidence[
                "variable"
            ].eq(row.variable)
            evidence.loc[mask, "nested_risk_status"] = "present"
            evidence.loc[mask, "conditional_score_status"] = "unsafe"
        records = build_protected_role_records(
            evidence, v2, "v3_protected_joint_rescue"
        )
        checked = records.merge(instruments, on=["decision_time", "variable"])
        self.assertFalse(checked["adjustment_selected"].any())
        self.assertFalse(checked["rescue_applied"].any())

    def test_config_has_one_eligible_candidate_and_independent_seed(self):
        config = json.loads(
            (ROOT / "configs/v3_stage1_protected_rescue_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(config["eligible_candidate"], "v3_protected_joint_rescue")
        self.assertNotEqual(config["random_seed"], 2026090701)
        self.assertEqual(config["development_replications"], 60)
        self.assertFalse(config["downstream_gate_defaults"]["stage2_bias_variance_open"])


if __name__ == "__main__":
    unittest.main()
