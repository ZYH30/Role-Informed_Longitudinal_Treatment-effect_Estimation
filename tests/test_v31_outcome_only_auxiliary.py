from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.estimation.v31_outcome_only_auxiliary import (
    ANCHOR,
    HISTORY,
    crossfit_selected_q_contrast_outcome_only_auxiliary,
    fit_factorized_outcome_only_auxiliary,
    fit_history_outcome_only_auxiliary,
)


CONFIG = {
    "outcome_logistic_c": 2.0,
    "outcome_max_iter": 2000,
    "outcome_tolerance": 1e-8,
    "quadrature_order": 4,
    "batch_size": 128,
}
POLICY = {
    "intercept": -0.2,
    "c": 0.2,
    "current_l": 0.35,
    "previous_a": 0.25,
    "lower_bound": 0.1,
    "upper_bound": 0.9,
}


def _expit(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(value, dtype=float)))


def _trajectory_data(n: int, seed: int, c_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = rng.normal(c_shift, 1.0, n)
    s = rng.normal(0.0, 1.0, n)
    l0 = 0.45 * c + rng.normal(0.0, 0.8, n)
    a0 = rng.binomial(1, _expit(-0.2 + 0.4 * c + 0.5 * l0))
    l1 = 0.55 * l0 + 0.35 * a0 + 0.2 * c + rng.normal(0.0, 0.75, n)
    a1 = rng.binomial(1, _expit(-0.15 + 0.35 * c + 0.5 * l1 + 0.2 * a0))
    l2 = 0.55 * l1 + 0.35 * a1 + 0.2 * c + rng.normal(0.0, 0.75, n)
    a2 = rng.binomial(1, _expit(-0.1 + 0.35 * c + 0.5 * l2 + 0.2 * a1))
    outcome_probability = _expit(
        -0.4
        + 0.25 * c
        + 0.2 * s
        + 0.35 * l2
        - 0.18 * (a0 + a1 + a2)
        + 0.1 * l0 * l1
    )
    y = rng.binomial(1, outcome_probability)
    return pd.DataFrame(
        {
            "C": c,
            "S": s,
            "L0": l0,
            "A0": a0,
            "L1": l1,
            "A1": a1,
            "L2": l2,
            "A2": a2,
            "Y": y,
        }
    )


def _folds(n: int, k: int = 3) -> np.ndarray:
    return np.arange(n, dtype=int) % int(k)


class TestV31OutcomeOnlyAuxiliary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.target = _trajectory_data(240, 31001)
        cls.source = _trajectory_data(180, 31002, c_shift=0.6)

    def _trajectory_perturbed_source(self) -> pd.DataFrame:
        source = self.source.copy()
        source["L1"] = 50.0 + 7.0 * source["L1"]
        source["L2"] = -40.0 - 9.0 * source["L2"]
        return source

    def _assert_target_only_provenance(
        self, first: object, second: object, diagnostic: dict[str, object]
    ) -> None:
        np.testing.assert_allclose(first.transition.coef_, second.transition.coef_)
        np.testing.assert_allclose(first.transition.intercept_, second.transition.intercept_)
        self.assertEqual(first.transition_sd, second.transition_sd)
        np.testing.assert_allclose(
            first.outcome_basis.raw_mean, second.outcome_basis.raw_mean
        )
        np.testing.assert_allclose(
            first.outcome_basis.generated_mean,
            second.outcome_basis.generated_mean,
        )
        np.testing.assert_array_equal(first.outcome_basis.keep, second.outcome_basis.keep)
        self.assertEqual(diagnostic["source_transition_rows"], 0)
        self.assertEqual(diagnostic["source_basis_rows"], 0)
        self.assertEqual(diagnostic["outcome_source_rows"], len(self.source))
        self.assertTrue(diagnostic["outcome_only_auxiliary_semantics"])

    def test_factorized_source_trajectory_cannot_change_transition_or_basis(self) -> None:
        first, diagnostic = fit_factorized_outcome_only_auxiliary(
            self.target, self.source, 1.0, CONFIG, 31003
        )
        second, _ = fit_factorized_outcome_only_auxiliary(
            self.target, self._trajectory_perturbed_source(), 1.0, CONFIG, 31003
        )
        self._assert_target_only_provenance(first, second, diagnostic)
        self.assertEqual(diagnostic["transition_target_rows"], 2 * len(self.target))

    def test_history_source_trajectory_cannot_change_transition_or_basis(self) -> None:
        first, diagnostic = fit_history_outcome_only_auxiliary(
            self.target, self.source, 1.0, CONFIG, 31004
        )
        second, _ = fit_history_outcome_only_auxiliary(
            self.target, self._trajectory_perturbed_source(), 1.0, CONFIG, 31004
        )
        self._assert_target_only_provenance(first, second, diagnostic)
        self.assertTrue(diagnostic["observed_history_retained"])

    def test_source_outcome_can_change_only_terminal_coefficients(self) -> None:
        source_flipped = self.source.copy()
        source_flipped["Y"] = 1 - source_flipped["Y"]
        first, _ = fit_factorized_outcome_only_auxiliary(
            self.target, self.source, 1.0, CONFIG, 31005
        )
        second, _ = fit_factorized_outcome_only_auxiliary(
            self.target, source_flipped, 1.0, CONFIG, 31005
        )
        np.testing.assert_allclose(first.transition.coef_, second.transition.coef_)
        np.testing.assert_allclose(
            first.outcome_basis.raw_mean, second.outcome_basis.raw_mean
        )
        self.assertGreater(
            float(np.max(np.abs(first.outcome.coef_ - second.outcome.coef_))),
            1e-6,
        )

    def test_zero_source_weight_equals_target_only(self) -> None:
        with_source, source_diagnostic = fit_factorized_outcome_only_auxiliary(
            self.target, self.source, 0.0, CONFIG, 31006
        )
        target_only, target_diagnostic = fit_factorized_outcome_only_auxiliary(
            self.target, None, 0.0, CONFIG, 31006
        )
        np.testing.assert_allclose(with_source.transition.coef_, target_only.transition.coef_)
        np.testing.assert_allclose(with_source.outcome.coef_, target_only.outcome.coef_)
        self.assertEqual(source_diagnostic["outcome_source_rows"], 0)
        self.assertEqual(target_diagnostic["outcome_source_rows"], 0)

    def test_crossfit_both_architectures_enforces_provenance(self) -> None:
        assignments = _folds(len(self.target))
        for architecture in (ANCHOR, HISTORY):
            with self.subTest(architecture=architecture):
                values, diagnostics = (
                    crossfit_selected_q_contrast_outcome_only_auxiliary(
                        self.target,
                        assignments,
                        self.source,
                        0.5,
                        architecture,
                        POLICY,
                        [0.5, 2.0],
                        CONFIG,
                        31007,
                    )
                )
                self.assertTrue(np.isfinite(values).all())
                self.assertEqual(len(diagnostics), 3)
                self.assertTrue(diagnostics["source_transition_rows"].eq(0).all())
                self.assertTrue(diagnostics["source_basis_rows"].eq(0).all())
                self.assertTrue(diagnostics["evaluation_outcome_columns_read"].eq(0).all())
                self.assertTrue(diagnostics["outcome_source_rows"].eq(len(self.source)).all())

    def test_invalid_architecture_and_weight_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            crossfit_selected_q_contrast_outcome_only_auxiliary(
                self.target,
                _folds(len(self.target)),
                self.source,
                1.0,
                "not_an_architecture",
                POLICY,
                [0.5, 2.0],
                CONFIG,
                31008,
            )
        with self.assertRaises(ValueError):
            fit_factorized_outcome_only_auxiliary(
                self.target, self.source, -0.01, CONFIG, 31009
            )


if __name__ == "__main__":
    unittest.main()
