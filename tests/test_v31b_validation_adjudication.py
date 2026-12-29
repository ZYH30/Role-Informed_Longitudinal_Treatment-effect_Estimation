import unittest

from scripts.adjudicate_v31b_validation import evaluate_metrics


GATES = {
    "overall_coverage_lower": 0.88,
    "overall_coverage_upper": 0.99,
    "overall_sd_to_se_lower": 0.65,
    "overall_sd_to_se_upper": 1.35,
    "profile_sd_to_se_lower": 0.55,
    "profile_sd_to_se_upper": 1.45,
    "maximum_absolute_bias_to_mean_se": 0.35,
    "minimum_refit_to_naive_se_ratio": 3.0,
    "maximum_rmse_ratio_vs_target_only": 1.1,
    "maximum_profile_rmse_ratio_vs_target_only": 1.2,
    "maximum_rmse_ratio_vs_binary": 1.1,
    "maximum_weight_jump_ratio_vs_binary": 0.75,
    "maximum_calibration_loss_ratio_vs_binary": 1.0,
}


def passing_metrics():
    row = {
        "finite_v_coverage": 0.94,
        "sd_to_mean_se": 1.0,
        "absolute_bias_to_mean_se": 0.1,
        "mean_refit_to_naive_se_ratio": 4.0,
    }
    return {
        "scb_overall": dict(row),
        "scb_profiles": {"a": dict(row), "b": dict(row), "c": dict(row)},
        "overall_rmse_ratio_vs_target_only": 0.95,
        "maximum_profile_rmse_ratio_vs_target_only": 1.05,
        "overall_rmse_ratio_vs_binary": 1.0,
        "weight_jump_ratio_vs_binary": 0.7,
        "calibration_loss_ratio_vs_binary": 0.9,
    }


class V31BValidationAdjudicationTests(unittest.TestCase):
    def test_all_frozen_scientific_checks_can_pass(self):
        checks = evaluate_metrics(passing_metrics(), GATES)
        self.assertTrue(all(checks.values()))
        self.assertEqual(len(checks), 10)

    def test_weight_jump_boundary_is_inclusive(self):
        metrics = passing_metrics()
        metrics["weight_jump_ratio_vs_binary"] = 0.75
        self.assertTrue(evaluate_metrics(metrics, GATES)["weight_jump_vs_binary"])
        metrics["weight_jump_ratio_vs_binary"] = 0.7500001
        self.assertFalse(evaluate_metrics(metrics, GATES)["weight_jump_vs_binary"])

    def test_each_profile_calibration_is_mandatory(self):
        metrics = passing_metrics()
        metrics["scb_profiles"]["b"]["sd_to_mean_se"] = 1.450001
        self.assertFalse(evaluate_metrics(metrics, GATES)["profile_sd_to_se"])

    def test_binary_calibration_comparison_is_mandatory(self):
        metrics = passing_metrics()
        metrics["calibration_loss_ratio_vs_binary"] = 1.000001
        self.assertFalse(
            evaluate_metrics(metrics, GATES)["calibration_loss_vs_binary"]
        )


if __name__ == "__main__":
    unittest.main()
