"""模型评价：整条流水线进入 CV、置换重要性、模型保存和时间验证边界。"""
from _common import (
    SEED, classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split,
)
import joblib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def run(output):
    wine = load_wine(as_frame=True)
    split = three_way_split(wine.data, wine.target)
    pipeline = Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf"))])
    # 每个折都重新拟合 scaler。不能先缩放整个数据集再执行 CV。
    search = GridSearchCV(pipeline, {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED),
        scoring="f1_macro", return_train_score=True, n_jobs=1, error_score="raise")
    search.fit(split.X_train, split.y_train)
    model = search.best_estimator_
    cv_results = pd.DataFrame(search.cv_results_)
    save_csv(cv_results[["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]],
             output / "cv_results.csv")
    importance = permutation_importance(model, split.X_valid, split.y_valid,
        scoring="f1_macro", n_repeats=8, random_state=SEED, n_jobs=1)
    features = pd.DataFrame({"feature": wine.feature_names, "f1_decrease": importance.importances_mean,
                             "std": importance.importances_std}).sort_values("f1_decrease")
    save_csv(features, output / "validation_importance.csv")
    prediction = model.predict(split.X_test)
    joblib.dump({"pipeline": model, "feature_names": wine.feature_names}, output / "wine_pipeline.joblib", compress=3)
    restored = joblib.load(output / "wine_pipeline.joblib")["pipeline"]
    np.testing.assert_array_equal(prediction, restored.predict(split.X_test))
    # 另用完整小时索引演示时序边界，非真实业务记录；此处不训练或声称预测成绩。
    timestamps = pd.date_range("2025-01-01", periods=60 * 24, freq="h")
    time_cv = TimeSeriesSplit(n_splits=3, gap=24, test_size=7 * 24)
    folds = []
    for number, (train_indices, valid_indices) in enumerate(time_cv.split(timestamps), start=1):
        folds.append({"fold": number, "train_start": timestamps[train_indices[0]],
                      "train_end": timestamps[train_indices[-1]], "valid_start": timestamps[valid_indices[0]],
                      "valid_end": timestamps[valid_indices[-1]], "gap_rows": 24})
    save_csv(pd.DataFrame(folds), output / "time_cv_boundaries.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[0].barh(features.feature, features.f1_decrease, xerr=features["std"], color="#2563eb")
    axes[0].set(title="已冻结 SVM 的验证集置换重要性", xlabel="打乱后宏 F1 下降量")
    for index, fold in enumerate(folds):
        for start, end, color, label in [
            (fold["train_start"], fold["train_end"], "#2563eb", "训练窗口"),
            (fold["valid_start"], fold["valid_end"], "#f59e0b", "未来验证周"),
        ]:
            axes[1].barh(index, (end - start).total_seconds() / 86400 + 1 / 24,
                          left=mdates.date2num(start), color=color, height=0.6,
                          label=label if index == 0 else None)
    axes[1].set_yticks(range(3), ["折 1", "折 2", "折 3"])
    axes[1].xaxis_date()
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[1].set(title="时间数据：扩展训练窗口与 24 行间隔", xlabel="示意日期")
    axes[1].legend(loc="upper left", fontsize=9)
    save_figure(fig, output / "evaluation_and_time_cv.png")
    return {"lesson": "模型评价与防泄漏", "best_params": search.best_params_,
            "train_cv_macro_f1": float(search.best_score_),
            "validation": classification_metrics(split.y_valid, model.predict(split.X_valid)),
            "test": classification_metrics(split.y_test, prediction), "saved_pipeline_roundtrip": True,
            "note": "Wine 使用独立样本的分层 CV；图右仅演示时序切分。时序业务应使用过去预测未来。"}


if __name__ == "__main__":
    lesson_cli(run, "09_model_evaluation", "CV、防泄漏、置换重要性、持久化与时间边界")
