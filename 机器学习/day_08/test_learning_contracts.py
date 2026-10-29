"""检查独立样本切分与自写统计工具的边界；不强制算法达到某个固定分数。"""
import unittest
import numpy as np
import pandas as pd

from _common import (
    bin_distribution, binary_metrics, choose_alert_threshold,
    finite_sample_radius, psi_against_training, three_way_split,
)


class LearningContractTests(unittest.TestCase):
    def test_train_validation_test_rows_are_disjoint(self):
        X = pd.DataFrame({"row_id": np.arange(150)})
        y = np.repeat([0, 1, 2], 50)
        split = three_way_split(X, y)
        ids = [set(part.row_id) for part in [split.X_train, split.X_valid, split.X_test]]
        self.assertEqual([len(part) for part in ids], [90, 30, 30])
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        for labels in [split.y_train, split.y_valid, split.y_test]:
            self.assertEqual(set(labels), {0, 1, 2})

    def test_finite_sample_radius_uses_correct_rank(self):
        # m=9，alpha=0.1：ceil((9+1)*0.9)=9，半径应为第 9 个残差。
        self.assertEqual(finite_sample_radius(np.arange(1, 10), np.zeros(9)), 9)
        self.assertEqual(finite_sample_radius(np.arange(1, 10), np.zeros(9), alpha=0.2), 8)

    def test_invalid_calibration_data_is_rejected(self):
        for y, prediction, alpha in [([1], [0], 0.1), ([1, 2], [0], 0.1),
                                      ([np.nan] * 10, [0] * 10, 0.1), ([1] * 10, [0] * 10, 1)]:
            with self.assertRaises(ValueError):
                finite_sample_radius(y, prediction, alpha)

    def test_threshold_has_an_always_negative_candidate(self):
        y, score = [0, 0, 1], [1.0, 1.0, 0.4]
        threshold, table = choose_alert_threshold(y, score, fn_cost=1, fp_cost=10)
        self.assertGreater(threshold, 1)
        self.assertEqual(binary_metrics(y, score, threshold, fn_cost=1, fp_cost=10)["cost"], table.cost.min())
        self.assertEqual(table.cost.min(), 1)

    def test_invalid_alert_inputs_are_rejected(self):
        for y, score in [([0, 1], [np.nan, 0.5]), ([0, 2], [0.2, 0.5]), ([0, 1], [0.1, 2.0]), ([], [])]:
            with self.assertRaises(ValueError):
                choose_alert_threshold(y, score)

    def test_psi_accounts_for_outside_values_and_missing(self):
        reference = np.linspace(0, 1, 100)
        self.assertAlmostEqual(psi_against_training(reference, reference), 0)
        self.assertTrue(np.isfinite(psi_against_training(reference, [-100, 100, np.nan])))
        distribution = bin_distribution([-100, 0.5, 100, np.nan], [0, 1])
        self.assertAlmostEqual(distribution.sum(), 1)
        self.assertTrue((distribution > 0).all())
        with self.assertRaises(ValueError):
            psi_against_training([np.nan], [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
