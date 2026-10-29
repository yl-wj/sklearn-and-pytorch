"""SVM：模拟双月数据上比较线性边界、RBF 核与过强的局部拟合。"""
from _common import (
    SEED, classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split,
)
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


def run(output):
    X, y = make_moons(n_samples=800, noise=0.22, random_state=SEED)
    split = three_way_split(X, y)
    models = {
        "LinearSVC": make_pipeline(StandardScaler(), LinearSVC(C=1, dual="auto", random_state=SEED)),
        "RBF_SVC": make_pipeline(StandardScaler(), SVC(C=3, gamma="scale", kernel="rbf")),
        "RBF_high_complexity": make_pipeline(StandardScaler(), SVC(C=100, gamma=10, kernel="rbf")),
    }
    rows = []
    for name, model in models.items():
        # 缩放器在各训练模型内部拟合，验证/测试样本不参与均值与标准差计算。
        model.fit(split.X_train, split.y_train)
        rows.append({"model": name, "train_accuracy": model.score(split.X_train, split.y_train),
                     **{f"valid_{key}": value for key, value in classification_metrics(
                         split.y_valid, model.predict(split.X_valid)).items()}})
    table = pd.DataFrame(rows).sort_values("valid_macro_f1", ascending=False, kind="stable")
    selected = str(table.iloc[0].model)
    winner = models[selected]
    prediction = winner.predict(split.X_test)
    # 图中也只画验证集点，以免通过查看所有候选的测试图继续挑模型。
    minimum = split.X_train.min(axis=0) - 0.6
    maximum = split.X_train.max(axis=0) + 0.6
    xx, yy = np.meshgrid(np.linspace(minimum[0], maximum[0], 180),
                         np.linspace(minimum[1], maximum[1], 140))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, (name, model) in zip(axes, models.items()):
        boundary = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, boundary, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.2)
        margin = model.decision_function(grid).reshape(xx.shape)
        ax.contour(xx, yy, margin, levels=[-1, 0, 1], colors=["gray", "black", "gray"],
                   linestyles=["--", "-", "--"], linewidths=0.8)
        ax.scatter(split.X_valid[:, 0], split.X_valid[:, 1], c=split.y_valid,
                    cmap="coolwarm", s=18, edgecolors="white", linewidths=0.4)
        score = table.set_index("model").loc[name, "valid_macro_f1"]
        ax.set(title=f"{name}\n验证宏 F1={score:.3f}", xlabel="模拟特征 1", ylabel="模拟特征 2")
    save_csv(table, output / "model_validation.csv")
    save_csv(pd.DataFrame({"actual": split.y_test, "predicted": prediction,
                           "decision_score": winner.decision_function(split.X_test)}),
             output / "test_predictions.csv")
    save_figure(fig, output / "svm_boundaries.png")
    return {"lesson": "SVM", "data": "make_moons 控制生成的双月样本",
            "selected_by_validation": selected, "test": classification_metrics(split.y_test, prediction),
            "note": "decision_function 是决策分数，不是概率；RBF 核在原输入空间显示的 ±1 等值线不是欧氏距离。"}


if __name__ == "__main__":
    lesson_cli(run, "04_svm", "SVM：线性、核函数、C/gamma 与决策边界")
