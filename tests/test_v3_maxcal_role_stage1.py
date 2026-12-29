import json
from pathlib import Path
import unittest

from scipy.stats import norm

from src.roles.v3_maxcal_role_learner import maxcal_score_status


ROOT = Path(__file__).resolve().parents[1]


class V3MaxcalRoleStage1Tests(unittest.TestCase):
    def test_frozen_threshold_is_candidate_level_bonferroni(self):
        config = json.loads(
            (ROOT / "configs/v3_stage1_maxcal_rescue_v1.json").read_text(
                encoding="utf-8"
            )
        )
        expected = norm.ppf(
            1
            - config["conditional_score_familywise_alpha"]
            / (2 * config["conditional_score_transform_count"])
        )
        self.assertAlmostEqual(
            config["conditional_score_maxcal_z_threshold"], expected, places=14
        )
        self.assertEqual(config["eligible_candidate"], "v3_protected_maxcal_joint_rescue")
        self.assertNotEqual(config["random_seed"], 3026090701)

    def test_maxcal_requires_practical_and_statistical_departure(self):
        args = {"correlation_margin": 0.05, "maxcal_z_threshold": 3.090232306167813}
        self.assertEqual(maxcal_score_status(0.06, 3.2, **args), "unsafe")
        self.assertEqual(maxcal_score_status(0.04, 3.2, **args), "uncertain")
        self.assertEqual(maxcal_score_status(0.06, 3.0, **args), "uncertain")
        self.assertEqual(maxcal_score_status(0.04, 3.0, **args), "safe")


if __name__ == "__main__":
    unittest.main()
