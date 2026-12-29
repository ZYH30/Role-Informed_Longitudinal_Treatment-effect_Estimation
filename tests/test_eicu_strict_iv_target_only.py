import json
import unittest

import numpy as np
import pandas as pd

from scripts.run_eicu_strict_iv_target_only import (
    PROJECT_ROOT,
    _classification_metrics,
    contrast_rows,
    load_analysis_data,
    update_recursion,
)


class EicuStrictIvTargetOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = PROJECT_ROOT / "configs/eicu_strict_iv_target_only_v1.json"
        cls.config = json.loads(cls.config_path.read_text(encoding="utf-8"))

    def test_frozen_configuration_uses_state_stratified_target_only(self) -> None:
        self.assertEqual(
            self.config["primary_scientific_estimator"],
            "state_stratified_crossfit_sequential_dr",
        )
        self.assertFalse(self.config["source_borrowing_enabled"])
        self.assertEqual(self.config["n_estimators_g"], 80)
        self.assertEqual(self.config["n_estimators_q"], 40)
        self.assertEqual(self.config["n_jobs"], 1)
        self.assertEqual(self.config["model_matrix_dtype"], "float32")
        self.assertTrue(self.config["runtime_selected_by_outcome_free_benchmark"])

    def test_features_exclude_current_action_and_outcomes(self) -> None:
        features = set(self.config["features"])
        self.assertNotIn(self.config["action_column"], features)
        self.assertFalse(features.intersection(self.config["outcomes"]))
        self.assertIn(self.config["state_column"], features)

    def test_delta_one_recursion_integrates_observed_q_without_weight_change(self) -> None:
        pseudo = pd.Series([0.2, 0.8], index=["s1", "s2"])
        action = np.array([0, 1])
        propensity = np.array([0.25, 0.75])
        predictions = {
            "q0": np.array([0.1, 0.3]),
            "q1": np.array([0.4, 0.9]),
            "qobs": np.array([0.1, 0.9]),
        }
        updated, target = update_recursion(
            pseudo,
            np.array(["s1", "s2"]),
            action,
            propensity,
            predictions,
            1.0,
            "sdr",
        )
        expected = (
            (1 - propensity) * predictions["q0"]
            + propensity * predictions["q1"]
            + target
            - predictions["qobs"]
        )
        np.testing.assert_allclose(updated.to_numpy(), expected)

    def test_classification_metrics_are_finite(self) -> None:
        metrics = _classification_metrics(
            np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9])
        )
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertLess(metrics["logloss"], 0.5)

    def test_contrast_formula_uses_paired_influence(self) -> None:
        estimates = pd.DataFrame(
            [
                {"estimator": estimator, "delta": delta, "estimate": value}
                for estimator in [
                    "incremental_ipw_ht",
                    "incremental_ipw_hajek",
                    "gcomp",
                    "sdr",
                ]
                for delta, value in [(0.5, 0.1), (2.0, 0.2)]
            ]
        )
        influences = {
            (estimator, delta): np.array([-0.1, 0.1])
            for estimator in [
                "incremental_ipw_ht",
                "incremental_ipw_hajek",
                "gcomp",
                "sdr",
            ]
            for delta in [0.5, 2.0]
        }
        rows = contrast_rows(
            "y", estimates, influences, np.array(["h1", "h2"]), [0.5, 1.0, 2.0]
        )
        risk_differences = [row for row in rows if row["scale"] == "risk_difference"]
        self.assertEqual(len(risk_differences), 4)
        self.assertTrue(all(abs(row["estimate"] - 0.1) < 1e-12 for row in risk_differences))

    def test_real_panel_and_fold_map_load_without_overlap(self) -> None:
        frame, entry, fold_map = load_analysis_data(self.config)
        self.assertEqual(len(frame), 128242)
        self.assertEqual(len(entry), 45282)
        self.assertEqual(fold_map["hospital_key"].nunique(), 122)
        self.assertEqual(entry.groupby("hospital_key")["fold_id"].nunique().max(), 1)
        self.assertEqual(entry.groupby("patient_key")["fold_id"].nunique().max(), 1)


if __name__ == "__main__":
    unittest.main()
