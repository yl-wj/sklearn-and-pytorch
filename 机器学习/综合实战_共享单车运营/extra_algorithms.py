"""第 6 章：常见新算法的小实验，沿用真实数据和时间边界，不参与最终模型选择。"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (
    SEED,
    WEATHER,
    Context,
    demand_bands,
    make_model,
    plt,
    save_csv,
    save_figure,
    save_json,
    stage_cli,
)


def run(context: Context) -> dict:
    """分别演示分类、神经网络、异常检测和密度聚类，并保存验证期结果。"""
    data = context.dataset
    train, validation = data.parts["train"], data.parts["validation"]

    # 1. 均匀抽取训练期样本，让小实验覆盖训练时间范围。
    # 核 SVM 的计算开销随样本量增长较快；只限制该教学小实验，保留完整验证集。
    sample_count = min(len(train.y), 1800 if context.quick else 4000)
    indices = np.linspace(0, len(train.y) - 1, sample_count, dtype=int)
    x_sample, y_sample = train.X.iloc[indices], train.y.iloc[indices]
    y_binary = (y_sample >= data.high_cutoff).astype(int)
    y_validation = (validation.y >= data.high_cutoff).astype(int)

    # 2. 对比核 SVM 与高斯朴素贝叶斯，均使用主项目固定的高峰标签定义。
    rows = []
    for name, estimator in [
        ("RBF_SVM", SVC(C=3, kernel="rbf", class_weight="balanced", random_state=SEED)),
        ("GaussianNB", GaussianNB(var_smoothing=1e-7)),
    ]:
        print(f"  补充算法：{name}", flush=True)
        model = make_model(estimator)
        model.fit(x_sample, y_binary)

        # SVM 使用到决策边界的有符号分数，NB 使用正类概率列。
        # ROC-AUC 和 AP 评价排序，因此不要求二者输出具有相同的数值尺度。
        score = (
            model.decision_function(validation.X)
            if name == "RBF_SVM"
            else model.predict_proba(validation.X)[:, 1]
        )
        rows.append(
            {
                "model": name,
                "training_rows": sample_count,
                "validation_accuracy": accuracy_score(
                    y_validation, model.predict(validation.X)
                ),
                "validation_roc_auc": roc_auc_score(y_validation, score),
                "validation_average_precision": average_precision_score(
                    y_validation, score
                ),
            }
        )

    save_csv(pd.DataFrame(rows), context.output / "extra_binary_validation.csv")

    # 3. 多层感知机学习三档需求；(32, 16) 分别是两个隐藏层的神经元数量。
    print("  补充算法：MLP 多层感知机", flush=True)
    # 禁用内部随机验证式早停：只在训练集迭代，外部时间验证集只做演示评估。
    neural = make_model(
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.01,
            learning_rate_init=0.003,
            max_iter=400,
            early_stopping=False,
            random_state=SEED,
        )
    )
    neural.fit(x_sample, demand_bands(y_sample, data.low_cutoff, data.high_cutoff))
    neural_prediction = neural.predict(validation.X)

    # 取出流水线中的估计器，读取实际迭代次数和训练损失轨迹。
    neural_model = neural.named_steps["model"]
    neural_result = {
        "training_rows": sample_count,
        "iterations": neural_model.n_iter_,
        "reached_iteration_limit": bool(neural_model.n_iter_ >= neural_model.max_iter),
        "validation_macro_f1": f1_score(
            demand_bands(validation.y, data.low_cutoff, data.high_cutoff),
            neural_prediction,
            average="macro",
            zero_division=0,
        ),
    }

    # 4. 用训练期天气建立异常检测器，验证期只打分并列出待复核记录。
    print("  补充算法：IsolationForest、DBSCAN", flush=True)

    # contamination=0.02 用来设置训练分数的异常判定门槛，不代表真实异常占比。
    anomaly = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(
            n_estimators=60 if context.quick else 120,
            contamination=0.02,
            random_state=SEED,
            n_jobs=1,
        ),
    )

    # 只看天气输入特征，不把租赁量或标签当作“异常检测的答案”。
    anomaly.fit(train.X[WEATHER])
    review = validation.raw[["timestamp"] + WEATHER].copy()

    # 原方法的 decision_function 越小越异常；取负后便于按“异常程度”降序查看。
    review["anomaly_score"] = -anomaly.decision_function(validation.X[WEATHER])
    review["flag_for_review"] = anomaly.predict(validation.X[WEATHER]) == -1
    save_csv(
        review.sort_values("anomaly_score", ascending=False),
        context.output / "weather_anomaly_review.csv",
    )

    anomaly_result = {
        "validation_flagged": int(review.flag_for_review.sum()),
        "validation_flagged_fraction": float(review.flag_for_review.mean()),
        "note": "没有人工异常标签，无法报告检测准确率；罕见天气不等于错误，不自动删除。",
    }

    # 5. 在天气二维投影中演示 DBSCAN：按局部密度分簇，无须预先指定簇数。
    density_preprocess = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=2)
    )
    points = density_preprocess.fit_transform(train.X.iloc[indices][WEATHER])

    # 此例明确在天气的 PCA 二维空间演示密度聚类；eps 的单位属于这个空间。
    density = DBSCAN(eps=0.25, min_samples=15, n_jobs=1).fit_predict(points)

    # -1 表示噪声点，不计入有效簇数；它与 IsolationForest 的标记来自不同规则。
    clusters = len(set(density) - {-1})
    density_result = {
        "sample_rows": len(points),
        "eps": 0.25,
        "min_samples": 15,
        "clusters": clusters,
        "noise_fraction": float(np.mean(density == -1)),
        "pca_explained_variance": float(
            density_preprocess.named_steps["pca"].explained_variance_ratio_.sum()
        ),
    }

    save_csv(
        pd.DataFrame(
            {
                "timestamp": train.raw.timestamp.iloc[indices].to_numpy(),
                "pc1": points[:, 0],
                "pc2": points[:, 1],
                "cluster": density,
            }
        ),
        context.output / "weather_density_clusters.csv",
    )

    # 6. 左图查看 MLP 是否仍在降低损失，右图查看密度簇和灰色噪声点。
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    axes[0].plot(
        np.arange(1, len(neural_model.loss_curve_) + 1),
        neural_model.loss_curve_,
        color="#2563eb",
    )
    axes[0].set(title="多层感知机训练损失", xlabel="迭代轮数", ylabel="交叉熵 + 正则项")

    for label in sorted(set(density)):
        mask = density == label
        axes[1].scatter(
            points[mask, 0],
            points[mask, 1],
            s=8,
            alpha=0.5,
            label="噪声 -1" if label == -1 else f"簇 {label}",
            **({"color": "#94a3b8"} if label == -1 else {}),
        )

    axes[1].set(
        title="DBSCAN：密度不足的点标为 -1", xlabel="天气 PC1", ylabel="天气 PC2"
    )
    if clusters <= 8:
        axes[1].legend(fontsize=8)

    save_figure(fig, context.figures / "06_extra_algorithms.png")

    result = {
        "binary_validation": rows,
        "neural_network": neural_result,
        "anomaly_detection": anomaly_result,
        "density_clustering": density_result,
        "scope": "补充实验只查看验证集，不读取测试集，不修改主项目已经冻结的模型。",
    }
    save_json(result, context.output / "extra_algorithms_summary.json")

    return result


if __name__ == "__main__":
    stage_cli(run, "SVM、朴素贝叶斯、多层感知机、异常检测与密度聚类")
