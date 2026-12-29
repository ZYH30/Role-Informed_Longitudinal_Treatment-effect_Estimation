import unittest

import numpy as np

from scripts.audit_eicu_strict_iv_target_only import (
    cluster_se,
    incremental_ratio,
    summarize_weight,
)


class EicuStrictIvTargetOnlyAuditTests(unittest.TestCase):
    def test_delta_one_ratio_is_exactly_one(self) -> None:
        action = np.array([0, 1, 0, 1])
        propensity = np.array([0.01, 0.2, 0.8, 0.99])
        np.testing.assert_array_equal(
            incremental_ratio(action, propensity, 1.0), np.ones(4)
        )

    def test_weight_summary_identity(self) -> None:
        summary = summarize_weight(np.ones(100))
        self.assertEqual(summary["mean"], 1.0)
        self.assertEqual(summary["sd"], 0.0)
        self.assertEqual(summary["ess_fraction"], 1.0)
        self.assertEqual(summary["top_1pct_weight_share"], 0.01)

    def test_cluster_se_is_zero_for_constant_influence(self) -> None:
        self.assertEqual(
            cluster_se(np.ones(6), np.array(["a", "a", "b", "b", "c", "c"])),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
