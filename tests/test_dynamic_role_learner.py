import json
import unittest
from pathlib import Path

from src.roles.dynamic_role_learner import (
    learn_dynamic_roles,
    role_adjustment_features,
    role_q_features,
    role_recovery,
    stage_candidates,
    treatment_history,
)
from src.simulation.known_graph_dgp import simulate_longitudinal_dgp


class DynamicRoleLearnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            Path("configs/known_graph_dgp.json").read_text(encoding="utf-8")
        )
        cls.data = simulate_longitudinal_dgp(
            5000, 8181, cls.config, 0.7, intervention="observational"
        )
        cls.truth = __import__("pandas").read_csv(
            "results/simulation/known_graph_v1/oracle_roles.csv"
        )

    def test_history_only_q_features(self) -> None:
        learned = learn_dynamic_roles(self.data, bootstraps=5, seed=9, forced=True)
        features = role_q_features(learned)
        for stage, selected in features.items():
            allowed = set(stage_candidates()[stage] + treatment_history(stage))
            self.assertTrue(set(selected).issubset(allowed))

    def test_history_only_adjustment_features(self) -> None:
        learned = learn_dynamic_roles(self.data, bootstraps=5, seed=12, forced=False)
        features = role_adjustment_features(learned)
        for stage, selected in features.items():
            allowed = set(stage_candidates()[stage] + treatment_history(stage))
            self.assertTrue(set(selected).issubset(allowed))
            self.assertFalse("S" in selected)

    def test_treatment_history_is_not_relearned(self) -> None:
        learned = learn_dynamic_roles(self.data, bootstraps=5, seed=10, forced=True)
        actions = learned.loc[learned["role"].eq("treatment_history")]
        self.assertEqual(actions.groupby("decision_time").size().to_dict(), {1: 1, 2: 2})

    def test_recovery_metrics_are_bounded(self) -> None:
        learned = learn_dynamic_roles(self.data, bootstraps=5, seed=11, forced=False)
        _, metrics = role_recovery(learned, self.truth)
        for name in ("macro_f1", "accuracy", "abstention_rate"):
            self.assertGreaterEqual(metrics[name], 0.0)
            self.assertLessEqual(metrics[name], 1.0)
        self.assertEqual(metrics["history_only_violations"], 0.0)


if __name__ == "__main__":
    unittest.main()
