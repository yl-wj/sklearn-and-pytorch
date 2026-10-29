"""第 4 章：高峰二分类、业务代价阈值、Softmax/OvR/感知机多分类。"""

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from common import (
    FN_COST,
    FP_COST,
    SEED,
    Context,
    binary_metrics,
    choose_threshold,
    demand_bands,
    make_model,
    plt,
    save_csv,
    save_figure,
    save_json,
    stage_cli,
)


def positive_probability(model, X):
    """提取标签 1 对应的分数列，供验证、阈值选择和新输入预警复用。"""
    # 显式查找正类列，不能把“第二列一定是业务正类”当成通用规律。
    positive_column = list(model.classes_).index(1)
    return model.predict_proba(X)[:, positive_column]


def run(context: Context) -> dict:
    """训练高峰预警和三档需求模型，分别完成验证选型与冻结后的测试。"""
    # 1. 高峰标签使用训练期 75% 分位数；其他时间段复用同一条业务界线。
    data = context.dataset
    train, validation, calibration, test = [
        data.parts[n] for n in ["train", "validation", "calibration", "test"]
    ]
    binary_y = {
        name: (part.y >= data.high_cutoff).astype(int)
        for name, part in data.parts.items()
    }

    trees = 50 if context.quick else 120

    # 2. 比较类别先验基线与多种分类器。所有候选方案都能输出正类分数。
    # 类别权重用于缓解样本不平衡；它与后面按业务代价选择动作阈值是不同步骤。
    models = {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic": make_model(
            LogisticRegression(max_iter=1500, class_weight="balanced", C=1.0)
        ),
        "KNN": make_model(
            KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=1),
            scaling="minmax",
        ),
        "SGD_LogLoss": make_model(
            SGDClassifier(
                loss="log_loss", alpha=0.001, max_iter=2000, tol=1e-4, random_state=SEED
            )
        ),
        "DecisionTree": make_model(
            DecisionTreeClassifier(max_depth=9, min_samples_leaf=15, random_state=SEED)
        ),
        "RandomForest": make_model(
            RandomForestClassifier(
                n_estimators=trees,
                min_samples_leaf=3,
                max_features=0.8,
                n_jobs=1,
                random_state=SEED,
            )
        ),
        "HistGradientBoosting": make_model(
            HistGradientBoostingClassifier(
                max_iter=90 if context.quick else 180,
                max_leaf_nodes=15,
                learning_rate=0.08,
                l2_regularization=2,
                early_stopping=False,
                random_state=SEED,
            )
        ),
    }

    rows, fitted = [], {}
    for name, model in models.items():
        print(f"  高峰二分类：{name}", flush=True)
        model.fit(train.X, binary_y["train"])
        fitted[name] = model

        # 此处默认阈值为 0.5；选型依据 AP，它评价的是整条分数排序。
        rows.append(
            {
                "model": name,
                **binary_metrics(
                    binary_y["validation"], positive_probability(model, validation.X)
                ),
            }
        )

    # AP 越高越好，同分时按模型名称排序；不根据测试成绩反过来选模型。
    comparison = (
        pd.DataFrame(rows)
        .sort_values(["average_precision", "model"], ascending=[False, True])
        .reset_index(drop=True)
    )
    save_csv(comparison, context.output / "binary_validation.csv")
    winner_name = str(comparison.iloc[0]["model"])
    winner = fitted[winner_name]

    # 3. 固定模型后，再用独立校准集选择触发预警的分数阈值。
    # 模型选择依据验证集 AP；动作阈值另用校准集最小化 5*FN + 1*FP。
    threshold, threshold_table = choose_threshold(
        binary_y["calibration"], positive_probability(winner, calibration.X)
    )
    save_csv(threshold_table, context.output / "alert_threshold_calibration.csv")

    # 4. 在同一测试集上比较默认策略与已冻结的校准策略，只评估，不再调阈值。
    probability = positive_probability(winner, test.X)
    default_metrics = binary_metrics(binary_y["test"], probability, 0.5)
    optimized_metrics = binary_metrics(binary_y["test"], probability, threshold)
    save_csv(
        pd.DataFrame(
            [
                {"policy": "default_0.5", **default_metrics},
                {"policy": "calibration_cost_threshold", **optimized_metrics},
            ]
        ),
        context.output / "binary_test.csv",
    )

    save_csv(
        pd.DataFrame(
            {
                "timestamp": test.raw.timestamp,
                "actual_high": binary_y["test"],
                "high_score": probability,
                "alert": (probability >= threshold).astype(int),
            }
        ),
        context.output / "binary_predictions.csv",
    )

    # 5. 另一条任务是三档需求分类：0=低需求，1=常规需求，2=高需求。
    # 多分类界线也固定在训练分位数，不能每个时间段重新计算“高峰”的定义。
    band_y = {
        name: demand_bands(part.y, data.low_cutoff, data.high_cutoff)
        for name, part in data.parts.items()
    }

    # Softmax 联合建模各类；OvR 分别训练“某一类对其他类”；感知机作为线性对照。
    multi_models = {
        "Softmax": make_model(LogisticRegression(solver="lbfgs", max_iter=2000, C=1.0)),
        "OvR": make_model(
            OneVsRestClassifier(LogisticRegression(max_iter=1500), n_jobs=1)
        ),
        "Perceptron": make_model(
            Perceptron(
                penalty="l2", alpha=0.0001, max_iter=2000, tol=1e-4, random_state=SEED
            )
        ),
    }

    multi_rows = []
    for name, model in multi_models.items():
        print(f"  需求多分类：{name}", flush=True)
        model.fit(train.X, band_y["train"])
        predicted = model.predict(validation.X)

        # 宏 F1 对每一类等权平均，避免多数类掩盖低需求或高需求的识别问题。
        multi_rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(band_y["validation"], predicted),
                "macro_f1": f1_score(
                    band_y["validation"], predicted, average="macro", zero_division=0
                ),
            }
        )

    multi_table = (
        pd.DataFrame(multi_rows)
        .sort_values(["macro_f1", "model"], ascending=[False, True])
        .reset_index(drop=True)
    )
    save_csv(multi_table, context.output / "multiclass_validation.csv")
    multi_name = str(multi_table.iloc[0]["model"])
    multi_winner = multi_models[multi_name]

    # 三分类模型同样先冻结，再在测试集生成逐类精确率、召回率和 F1。
    multi_prediction = multi_winner.predict(test.X)
    multi_report = classification_report(
        band_y["test"],
        multi_prediction,
        labels=[0, 1, 2],
        target_names=["低需求", "常规需求", "高需求"],
        output_dict=True,
        zero_division=0,
    )

    # 6. 保存业务界线、动作阈值与结果，预测时沿用训练阶段的完整定义。
    metadata = {
        "binary_winner": winner_name,
        "selected_by": "highest validation average precision",
        "high_demand_cutoff": data.high_cutoff,
        "low_demand_cutoff": data.low_cutoff,
        "alert_threshold": threshold,
        "false_negative_cost": FN_COST,
        "false_positive_cost": FP_COST,
        "test_prevalence": float(binary_y["test"].mean()),
        "test_default": default_metrics,
        "test_selected_threshold": optimized_metrics,
        "multiclass_winner": multi_name,
        "multiclass_test": multi_report,
        "note": "阈值校准不是概率校准；high_score 是模型分数，不是经过验证的精确发生概率。",
    }
    save_json(metadata, context.output / "classification_summary.json")

    joblib.dump(
        {
            "binary_model": winner,
            "multiclass_model": multi_winner,
            "threshold": threshold,
            "low_cutoff": data.low_cutoff,
            "high_cutoff": data.high_cutoff,
            "metadata": metadata,
        },
        context.models / "classification.joblib",
        compress=3,
    )

    # 7. 混淆矩阵展示固定阈值的结果，ROC 和 PR 曲线展示改变阈值时的权衡。
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    ConfusionMatrixDisplay.from_predictions(
        binary_y["test"],
        probability >= threshold,
        labels=[0, 1],
        display_labels=["常规", "高峰"],
        cmap="Blues",
        colorbar=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set(
        title=f"高峰预警｜阈值 {threshold:.2f}", xlabel="预测", ylabel="真实"
    )

    fpr, tpr, _ = roc_curve(binary_y["test"], probability)
    axes[0, 1].plot(fpr, tpr, label=f"AUC={optimized_metrics['roc_auc']:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0, 1].set(title="测试集 ROC", xlabel="误报率 FPR", ylabel="检出率 TPR")
    axes[0, 1].legend()

    # PR 图中的水平线是测试期正类比例，可作为分数排序的参考水平。
    precision, recall, _ = precision_recall_curve(binary_y["test"], probability)
    axes[1, 0].plot(
        recall, precision, label=f"AP={optimized_metrics['average_precision']:.3f}"
    )
    axes[1, 0].axhline(
        binary_y["test"].mean(), color="gray", linestyle="--", label="测试期正类比例"
    )
    axes[1, 0].set(title="高峰漏报与误报的权衡", xlabel="召回率", ylabel="精确率")
    axes[1, 0].legend()

    ConfusionMatrixDisplay.from_predictions(
        band_y["test"],
        multi_prediction,
        labels=[0, 1, 2],
        display_labels=["低", "常规", "高"],
        cmap="Greens",
        colorbar=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set(title=f"三档需求｜{multi_name}", xlabel="预测", ylabel="真实")

    save_figure(fig, context.figures / "04_classification.png")

    return metadata


if __name__ == "__main__":
    stage_cli(run, "高峰预警与需求档位分类")
