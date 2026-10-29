"""预测之后：独立校准的需求区间、代价阈值与固定训练分箱的 PSI。"""
from _common import (
    SEED, binary_metrics, choose_alert_threshold, finite_sample_radius, lesson_cli,
    make_energy_data, plt, psi_against_training, regression_metrics, save_csv, save_figure,
)
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def run(output):
    X, y = make_energy_data(n=2200)
    X_train, X_holdout, y_train, y_holdout = train_test_split(X, y, test_size=0.4, random_state=SEED)
    X_cal, X_test, y_cal, y_test = train_test_split(X_holdout, y_holdout, test_size=0.5, random_state=SEED)
    # 预先指定模型，不用校准集选模型，也不在校准后重新训练。
    model = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=15,
        learning_rate=0.08, l2_regularization=2, early_stopping=False, random_state=SEED)
    model.fit(X_train, y_train)
    radius = finite_sample_radius(y_cal, model.predict(X_cal), alpha=0.1)
    prediction = model.predict(X_test)
    lower, upper = np.maximum(0, prediction - radius), prediction + radius
    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))
    # 高能耗界线只来自训练标签；校准阈值与测试评估严格分开。
    high_cutoff = float(y_train.quantile(0.75))
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced"))
    classifier.fit(X_train, (y_train >= high_cutoff).astype(int))
    positive = list(classifier.classes_).index(1)
    cal_score = classifier.predict_proba(X_cal)[:, positive]
    threshold, threshold_table = choose_alert_threshold((y_cal >= high_cutoff).astype(int), cal_score)
    test_score = classifier.predict_proba(X_test)[:, positive]
    policies = [{"policy": name, **binary_metrics((y_test >= high_cutoff).astype(int), test_score, value)}
                for name, value in [("default_0.5", 0.5), ("calibration_cost", threshold)]]
    # 只改变“新批次输入”模拟分布漂移；不把旧标签冒充这些新条件对应的真实能耗。
    shifted = X_test.copy()
    shifted["outdoor_temp"] += 8
    drift = pd.DataFrame([{"feature": name,
        "test_psi": psi_against_training(X_train[name], X_test[name]),
        "shifted_input_psi": psi_against_training(X_train[name], shifted[name])} for name in X.columns])
    save_csv(threshold_table, output / "calibration_thresholds.csv")
    save_csv(pd.DataFrame(policies), output / "alert_test_policies.csv")
    save_csv(drift, output / "input_drift.csv")
    save_csv(pd.DataFrame({"actual_kwh": y_test, "prediction_kwh": prediction,
                           "lower": lower, "upper": upper, "high_score": test_score}), output / "test_predictions.csv")
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(y_test), size=40, replace=False)
    indices = indices[np.argsort(prediction[indices])]
    observed = y_test.to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    rank = np.arange(len(indices))
    axes[0].fill_between(rank, lower[indices], upper[indices], alpha=0.2, color="#2563eb", label="名义 90% 区间")
    axes[0].plot(rank, prediction[indices], color="#2563eb", label="点估计")
    axes[0].scatter(rank, observed[indices], color="#dc2626", s=13, label="模拟真值")
    axes[0].set(title=f"随机 40 个测试点｜整体覆盖率 {coverage:.1%}",
                xlabel="按估算值排序（非时间曲线）", ylabel="模拟日能耗 kWh")
    axes[0].legend(fontsize=8)
    axes[1].bar(["默认 0.5", f"校准阈值 {threshold:.2f}"], [row["cost"] for row in policies], color=["#64748b", "#0d9488"])
    axes[1].set(title="测试期代价：5×漏报 + 1×误报", ylabel="教学代价单位（非货币）")
    positions = np.arange(len(drift))
    axes[2].barh(positions - 0.17, drift.test_psi, height=0.32, label="原测试输入")
    axes[2].barh(positions + 0.17, drift.shifted_input_psi, height=0.32, label="温度 +8 的模拟新输入")
    axes[2].set_yticks(positions, drift.feature)
    axes[2].axvline(0.2, color="gray", linestyle="--")
    axes[2].set(title="冻结训练参考分箱的 PSI", xlabel="PSI（0.2 仅作复核示例）")
    axes[2].legend(fontsize=8)
    save_figure(fig, output / "interval_threshold_monitoring.png")
    return {"lesson": "预测区间、代价阈值与漂移监控", "data": "独立生成的模拟建筑能耗数据",
            "regression_test": regression_metrics(y_test, prediction),
            "nominal_coverage": 0.9, "test_coverage": coverage, "interval_radius": radius,
            "calibration_rows": len(y_cal), "high_energy_cutoff": high_cutoff,
            "alert_threshold": threshold, "test_policies": policies,
            "note": "分割保形预测需要适当可交换性；时序漂移下不承诺名义覆盖率。阈值选择不是概率校准，PSI 门槛不是普适定律。"}


if __name__ == "__main__":
    lesson_cli(run, "10_uncertainty_and_monitoring", "独立校准、预测区间、高能耗告警与输入漂移")
