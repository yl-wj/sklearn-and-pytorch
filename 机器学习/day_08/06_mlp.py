"""MLP：自带的 8×8 手写数字数据上比较线性感知机与带非线性隐层的网络。"""
from _common import (
    SEED, classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split,
)
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler


def run(output):
    digits = load_digits()
    split = three_way_split(digits.data, digits.target)
    models = {
        "Perceptron": make_pipeline(MinMaxScaler(), Perceptron(
            max_iter=2000, tol=1e-4, random_state=SEED)),
        "MLP": make_pipeline(MinMaxScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=0.001, learning_rate_init=0.002, max_iter=400,
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=25, random_state=SEED)),
    }
    rows = []
    for name, model in models.items():
        model.fit(split.X_train, split.y_train)
        rows.append({"model": name, "train_accuracy": model.score(split.X_train, split.y_train),
                     **{f"valid_{key}": value for key, value in classification_metrics(
                         split.y_valid, model.predict(split.X_valid)).items()}})
    table = pd.DataFrame(rows).sort_values("valid_macro_f1", ascending=False, kind="stable")
    selected = str(table.iloc[0].model)
    prediction = models[selected].predict(split.X_test)
    mlp = models["MLP"].named_steps["mlpclassifier"]
    save_csv(table, output / "model_validation.csv")
    save_csv(pd.DataFrame({"actual": split.y_test, "predicted": prediction}), output / "test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(np.arange(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, color="#2563eb")
    axes[0].set(title="MLP 训练损失", xlabel="轮数", ylabel="交叉熵与正则化损失")
    axes[1].plot(np.arange(1, len(mlp.validation_scores_) + 1), mlp.validation_scores_, color="#0d9488")
    axes[1].set(title="仅从训练部分划出的内部早停集", xlabel="轮数", ylabel="内部验证准确率", ylim=(0, 1.05))
    save_figure(fig, output / "mlp_training.png")
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), constrained_layout=True)
    indices = np.random.default_rng(SEED).choice(len(prediction), size=12, replace=False)
    for ax, index in zip(axes.flat, indices):
        correct = prediction[index] == split.y_test[index]
        ax.imshow(split.X_test[index].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
        ax.set_title(f"真实 {split.y_test[index]} / 预测 {prediction[index]}",
                     color="#15803d" if correct else "#dc2626", fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{selected} 的固定随机测试样例（8×8，非原课 28×28 数据）", fontsize=14)
    save_figure(fig, output / "digit_predictions.png")
    return {"lesson": "MLP", "data": "sklearn 自带 Digits，1797 个 8×8 数字样本",
            "selected_by_validation": selected, "test": classification_metrics(split.y_test, prediction),
            "mlp_epochs": mlp.n_iter_, "mlp_parameter_shapes": [weights.shape for weights in mlp.coefs_],
            "note": "内部早停数据仅来自训练部分，外部验证用于比较模型。该随机早停适用于本例独立样本，不用于小时序列。"}


if __name__ == "__main__":
    lesson_cli(run, "06_mlp", "多层感知机：隐层、反向传播、早停与离线手写数字识别")
