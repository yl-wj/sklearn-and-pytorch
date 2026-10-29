"""验证数据隔离、校准统计量、输入契约及保存后预测一致性；不比较固定分数。"""

import sys
import tempfile
from pathlib import Path
import unittest

# PyCharm/unittest 按模块加载测试时，搜索路径可能只有仓库根目录。
# 用文件自身定位同目录模块，同时兼容直接运行脚本。
_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LogisticRegression, Ridge

from common import (
    DEFAULT_DATA,
    FEATURES,
    FORBIDDEN,
    NUMERIC,
    binary_metrics,
    choose_threshold,
    conformal_radius,
    demand_bands,
    engineer_features,
    make_model,
    make_preprocessor,
    temporal_split,
    validate_inputs,
)
from monitor import (
    bin_distribution,
    build_reference,
    monitor_frame,
    population_stability_index,
)
from predict import predict_frame


class WorkflowTests(unittest.TestCase):
    """覆盖流程约束；各测试关注数据边界和接口行为，避免依赖某个模型得分。"""

    @classmethod
    def setUpClass(cls):
        # 所有用例共用一份原始数据和时间切分；需要修改数据的用例各自复制。
        cls.raw = pd.read_csv(DEFAULT_DATA)
        cls.dataset = temporal_split(cls.raw)

    def test_target_and_component_counts_never_enter_features(self):
        # 故意改坏目标、目标分量和行号，构造出的模型特征应完全相同。
        original = self.raw.iloc[:100].copy()
        changed = original.copy()
        changed[["cnt", "casual", "registered", "instant"]] = 999999

        assert_frame_equal(engineer_features(original), engineer_features(changed))
        self.assertFalse(set(FEATURES) & FORBIDDEN)

    def test_time_splits_are_disjoint_with_calendar_gaps(self):
        # 检查相邻数据段的真实时间间隔，并确认隔离行确实没有进入任何分区。
        parts = list(self.dataset.parts.values())
        for earlier, later in zip(parts, parts[1:]):
            self.assertGreaterEqual(
                later.raw.timestamp.min() - earlier.raw.timestamp.max(),
                pd.Timedelta(hours=24),
            )

        all_times = pd.concat([part.raw.timestamp for part in parts], ignore_index=True)
        self.assertFalse(all_times.duplicated().any())
        self.assertGreater(len(self.raw) - len(all_times), 0)

    def test_holdout_labels_cannot_change_training_cutoffs(self):
        # 大幅提高训练期之后的标签，需求档位界线仍应只反映训练集分布。
        changed = self.raw.copy()
        changed.loc[changed.dteday >= "2012-06-01", "cnt"] += 10000
        another = temporal_split(changed)

        self.assertEqual(another.low_cutoff, self.dataset.low_cutoff)
        self.assertEqual(another.high_cutoff, self.dataset.high_cutoff)

    def test_preprocessing_does_not_learn_validation_distribution(self):
        # 先保存训练得到的均值，再转换极端验证输入，确认 transform 不会重学参数。
        train = self.dataset.parts["train"].X.iloc[:300]
        transformer = make_preprocessor().fit(train)
        scaler = transformer.named_transformers_["numeric"].named_steps["scale"]
        original = scaler.mean_.copy()

        changed = self.dataset.parts["validation"].X.iloc[:20].copy()
        changed[NUMERIC] = changed[NUMERIC] * 1000
        transformer.transform(changed)

        np.testing.assert_array_equal(scaler.mean_, original)
        np.testing.assert_allclose(original, train[NUMERIC].mean().to_numpy())

    def test_cost_threshold_minimizes_only_passed_calibration_cost(self):
        # 用一个误报、漏报代价不对称的小例子，检查选出的阈值是否达到最低代价。
        truth = np.array([0, 0, 1, 1])
        score = np.array([0.1, 0.4, 0.3, 0.8])
        threshold, table = choose_threshold(truth, score)

        self.assertEqual(
            binary_metrics(truth, score, threshold)["cost"], table.cost.min()
        )
        self.assertLess(threshold, 0.5)

    def test_conformal_uses_finite_sample_order_statistic(self):
        # n=9、90% 名义覆盖：ceil((9+1)*0.9)=9，必须取第九个残差。
        radius = conformal_radius(np.arange(1, 10), np.zeros(9), alpha=0.1)
        self.assertEqual(radius, 9)

        # 样本量太少时应明确报错，而不是返回不符合有限样本要求的区间。
        with self.assertRaises(ValueError):
            conformal_radius([1], [0], alpha=0.1)

    def test_missing_weather_allowed_but_invalid_scale_rejected(self):
        # 天气 NaN 可以等待插补；摄氏温度、缺列和重复小时必须在入口被拒绝。
        missing = self.raw.iloc[:2].copy()
        missing.loc[missing.index[0], "temp"] = np.nan
        self.assertTrue(validate_inputs(missing).temp.isna().any())

        missing.loc[missing.index[0], "temp"] = 25
        with self.assertRaisesRegex(ValueError, "temp"):
            validate_inputs(missing)
        with self.assertRaisesRegex(ValueError, "hr"):
            validate_inputs(self.raw.iloc[:2].drop(columns="hr"))
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_inputs(pd.concat([self.raw.iloc[:1], self.raw.iloc[:1]]))

    def test_model_roundtrip_and_real_prediction_schema(self):
        # 小规模训练真实流水线，验证保存、重载前后输出一致，而非只测试模拟对象。
        part = self.dataset.parts["train"]
        indices = np.linspace(0, len(part.y) - 1, 400, dtype=int)
        X, y = part.X.iloc[indices], part.y.iloc[indices]
        regression = {"model": make_model(Ridge(alpha=10)).fit(X, y), "radius": 10.0}
        low, high = self.dataset.low_cutoff, self.dataset.high_cutoff
        classification = {
            "binary_model": make_model(LogisticRegression(max_iter=1000)).fit(
                X, (y >= high).astype(int)
            ),
            "multiclass_model": make_model(LogisticRegression(max_iter=1000)).fit(
                X, demand_bands(y, low, high)
            ),
            "threshold": 0.3,
            "low_cutoff": low,
            "high_cutoff": high,
        }

        raw = self.dataset.parts["test"].raw.iloc[:5]
        expected = predict_frame(raw, regression, classification, capacity=300)

        # 临时目录隔离测试产物，结束后自动清理，不覆盖项目已有模型。
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            joblib.dump((regression, classification), path)
            reloaded = joblib.load(path)
            actual = predict_frame(raw, *reloaded, capacity=300)

        assert_frame_equal(expected, actual)
        self.assertTrue(
            (actual.interval_lower <= actual.estimated_rentals_per_hour).all()
        )
        self.assertTrue(
            (actual.interval_upper >= actual.estimated_rentals_per_hour).all()
        )
        self.assertTrue((actual.estimated_service_gap_per_hour >= 0).all())

    def test_monitor_reference_is_fixed_and_accounts_for_outside_bins(self):
        # 参考来自训练期，监控测试期；超出边界和缺失值也应计入合法分布。
        reference = build_reference(self.dataset.parts["train"].X)
        frame = self.dataset.parts["test"].raw.iloc[:100]
        report, drift = monitor_frame(frame, reference)

        self.assertEqual(report["rows"], 100)
        self.assertTrue(np.isfinite(drift.psi).all())

        probability = bin_distribution([-100, 0.2, 100, np.nan], [0, 1])
        self.assertAlmostEqual(float(probability.sum()), 1.0)
        self.assertAlmostEqual(population_stability_index(probability, probability), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
