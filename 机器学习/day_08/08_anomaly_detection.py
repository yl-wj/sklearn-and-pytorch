"""IsolationForest：模拟温度、振动、电流的无监督异常复核与有标签模拟评估。"""
from _common import SEED, lesson_cli, plt, save_csv, save_figure
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline


def make_sensor_rows(rng, normal_count, anomaly_count):
    means, scales = np.array([50.0, 2.0, 12.0]), np.array([5.0, 0.3, 1.2])
    normal = rng.normal(means, scales, size=(normal_count, 3))
    abnormal = rng.normal(means, scales, size=(anomaly_count, 3))
    # 每个异常样本只扰动一种传感量，部分会与正常尾部重叠，保留误报/漏报的可能。
    chosen_sensor = rng.integers(0, 3, anomaly_count)
    abnormal[np.arange(anomaly_count), chosen_sensor] += rng.uniform(2, 4, anomaly_count) * scales[chosen_sensor]
    features = pd.DataFrame(np.vstack([normal, abnormal]), columns=["temperature", "vibration", "current"])
    labels = np.r_[np.zeros(normal_count, dtype=int), np.ones(anomaly_count, dtype=int)]
    return features, labels


def run(output):
    rng = np.random.default_rng(SEED)
    X_train, _ = make_sensor_rows(rng, normal_count=1600, anomaly_count=32)
    X_test, truth = make_sensor_rows(rng, normal_count=350, anomaly_count=50)
    model = make_pipeline(SimpleImputer(strategy="median"), IsolationForest(
        n_estimators=180, contamination=0.02, random_state=SEED, n_jobs=1))
    model.fit(X_train)  # 没有把模拟异常标签 y 交给训练器。
    flag = model.predict(X_test) == -1
    # sklearn 的 decision_function 越低越异常；取负后越大越异常，可计算排序指标。
    score = -model.decision_function(X_test)
    review = X_test.assign(injected_anomaly=truth, flag_for_review=flag, anomaly_score=score)
    save_csv(review.sort_values("anomaly_score", ascending=False), output / "sensor_review.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for value, label, color in [(0, "模拟正常", "#2563eb"), (1, "已知注入异常", "#dc2626")]:
        mask = truth == value
        axes[0].scatter(X_test.loc[mask, "temperature"], X_test.loc[mask, "vibration"],
                        color=color, label=label, s=15, alpha=0.6)
        axes[1].hist(score[mask], bins=25, color=color, label=label, alpha=0.5)
    axes[0].scatter(X_test.loc[flag, "temperature"], X_test.loc[flag, "vibration"],
                    facecolors="none", edgecolors="black", s=65, linewidths=0.8, label="模型标记")
    axes[0].set(title="二维投影；模型实际使用三种传感量", xlabel="模拟温度", ylabel="模拟振动")
    axes[0].legend(fontsize=8)
    axes[1].axvline(0, color="black", linestyle="--", label="训练期确定的阈值")
    axes[1].set(title="取负后的分数越大越异常", xlabel="负 decision_function", ylabel="样本数")
    axes[1].legend(fontsize=8)
    save_figure(fig, output / "anomaly_detection.png")
    return {"lesson": "异常检测", "data": "模拟传感数据，评估标签来自已知注入机制",
            "training_rows": len(X_train), "test_rows": len(X_test),
            "flagged_fraction": float(flag.mean()),
            "test": {"precision": float(precision_score(truth, flag, zero_division=0)),
                     "recall": float(recall_score(truth, flag, zero_division=0)),
                     "f1": float(f1_score(truth, flag, zero_division=0)),
                     "roc_auc": float(roc_auc_score(truth, score)),
                     "average_precision": float(average_precision_score(truth, score))},
            "note": "训练 contamination=2% 不保证新数据也标记 2%。真实工厂没有确认标签时，只能先生成复核名单。"}


if __name__ == "__main__":
    lesson_cli(run, "08_anomaly_detection", "IsolationForest：传感异常、分数方向与复核名单")
