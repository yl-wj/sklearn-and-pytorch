"""第 2 章：在真实需求数据上手写 BGD、SGD、Mini-batch，并与最小二乘比较。

阅读顺序：先看 fit_gradient 理解一次参数更新，再看 run 串联整个实验。
本章只使用数值特征训练简单线性模型，重点观察批次大小对收敛过程的影响。
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    NUMERIC,
    SEED,
    Context,
    plt,
    regression_metrics,
    save_csv,
    save_figure,
    stage_cli,
)


def fit_gradient(X, y, batch_size: int, learning_rate: float, epochs: int = 120):
    """用梯度下降拟合线性模型，返回参数和每轮结束后的训练损失。

    参数说明：
        X：形状为 (n, p) 的训练矩阵；第一列必须是全 1，承载偏置项。
        y：形状为 (n,) 的目标向量，与 X 的样本顺序一致。
        batch_size：每次更新使用的样本数；n 对应 BGD，1 对应 SGD，
            介于两者之间的小批次对应 Mini-batch。
        learning_rate：初始学习率，控制每次沿负梯度方向移动的步长。
        epochs：完整遍历训练集的轮数，一轮中可能包含多次参数更新。

    损失采用半均方误差 L(w) = ||Xw - y||² / (2n)。
    对 w 求导后为 X.T @ (Xw - y) / n；前面的 1/2 正好抵消平方项的 2。
    history 记录的是整份训练集的损失，便于公平比较不同批次大小。
    """
    # 固定随机种子，让相同输入下的样本打乱顺序和训练结果可以复现。
    rng = np.random.default_rng(SEED)

    # 每个特征对应一个权重，第一项是偏置；这里统一从零开始学习。
    weights = np.zeros(X.shape[1])
    history = []

    for epoch in range(epochs):
        # 每轮重新打乱行号，避免 SGD 总按同一时间顺序更新。
        order = rng.permutation(len(y))

        # 随训练轮数逐渐减小步长，降低接近最优点时的更新幅度。
        rate = learning_rate / (1 + epoch * 0.02)

        for start in range(0, len(y), batch_size):
            # 根据打乱后的行号取出当前批次，特征和标签必须同步索引。
            indices = order[start : start + batch_size]
            xb, yb = X[indices], y[indices]

            # xb @ weights 得到预测，减去 yb 得到残差。
            # xb.T 将各样本残差汇总到对应特征，得到与 weights 同形状的梯度。
            # 最后一批可能不足 batch_size，因此除以本批实际样本数。
            gradient = xb.T @ (xb @ weights - yb) / len(indices)
            weights -= rate * gradient

        # 只在整轮结束时计算全训练集损失；不同算法的曲线横轴均为 epoch。
        history.append(float(np.mean((X @ weights - y) ** 2) / 2))

    return weights, history


def run(context: Context) -> dict:
    """准备教学样本，对比三种梯度下降和最小二乘，保存验证指标与图表。"""
    # 1. 取出已经按时间划分的数据；本章不使用校准集和测试集挑选参数。
    train, validation = [
        context.dataset.parts[name] for name in ["train", "validation"]
    ]

    # 手写 SGD 有逐样本 Python 循环；仅该教学子实验均匀抽取训练行，主项目仍用全量数据。
    count = min(len(train.y), 1000 if context.quick else 2500)
    indices = np.linspace(0, len(train.y) - 1, count, dtype=int)

    # 2. 只在训练子样本上学习插补值和标准化参数，验证集沿用这些参数。
    # 数值尺度接近后，同一个学习率更容易同时适用于各列特征。
    transformer = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x_train = transformer.fit_transform(train.X.iloc[indices][NUMERIC])
    x_validation = transformer.transform(validation.X[NUMERIC])

    # 在最左侧加入全 1 列，把偏置 b 一并写入 X @ weights，无须单独更新 b。
    x_train = np.column_stack([np.ones(count), x_train])
    x_validation = np.column_stack([np.ones(len(validation.y)), x_validation])

    # 目标租赁量也做标准化；reshape 将一维标签变成 sklearn 要求的二维列，
    # ravel 再恢复成形状为 (n,) 的向量，供手写矩阵运算使用。
    y_scaler = StandardScaler()
    y_train = y_scaler.fit_transform(
        train.y.iloc[indices].to_numpy().reshape(-1, 1)
    ).ravel()

    # 3. 在相同数据和轮数下对比更新方式。各方法使用适合自身批次大小的学习率。
    # results 保存验证指标，trajectories 保存训练曲线，coefficients 保存最终参数。
    results, trajectories, coefficients = [], {}, {}

    for name, batch, rate in [
        ("BGD", count, 0.15),
        ("SGD", 1, 0.005),
        ("Mini-batch", 64, 0.04),
    ]:
        weights, loss = fit_gradient(
            x_train, y_train, batch, rate, epochs=70 if context.quick else 160
        )

        # 先还原为“租赁次数/小时”，再将不符合业务含义的负预测截为 0。
        prediction = np.maximum(
            0,
            y_scaler.inverse_transform((x_validation @ weights).reshape(-1, 1)).ravel(),
        )
        results.append(
            {
                "method": name,
                **regression_metrics(validation.y, prediction),
                "final_half_mse": loss[-1],
            }
        )
        trajectories[name] = loss
        coefficients[name] = weights

    # 4. 用同一训练矩阵求最小二乘解，作为该线性模型训练损失的参照。
    # lstsq 使用稳定的最小二乘求解，不显式求 (X.T X) 的逆。
    weights, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
    prediction = np.maximum(
        0, y_scaler.inverse_transform((x_validation @ weights).reshape(-1, 1)).ravel()
    )

    exact_loss = float(np.mean((x_train @ weights - y_train) ** 2) / 2)
    results.append(
        {
            "method": "Least squares",
            **regression_metrics(validation.y, prediction),
            "final_half_mse": exact_loss,
        }
    )
    coefficients["Least squares"] = weights

    # 5. 分别保存验证表现和模型参数。系数仍处于特征、目标均标准化后的空间，
    # 不能直接解释为原始单位下“温度每变化 1 度，租赁量变化多少”。
    save_csv(pd.DataFrame(results), context.output / "gradient_descent_validation.csv")
    save_csv(
        pd.DataFrame(coefficients, index=["bias"] + NUMERIC)
        .rename_axis("coefficient")
        .reset_index(),
        context.output / "gradient_descent_coefficients.csv",
    )

    # 6. 左图看训练损失如何收敛，右图看未参与拟合的验证集误差。
    # 两者单位不同：左图是标准化空间的半均方误差，右图是实际租赁次数的 MAE。
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)

    for name, loss in trajectories.items():
        axes[0].plot(np.arange(1, len(loss) + 1), loss, label=name)

    axes[0].axhline(exact_loss, color="black", linestyle="--", label="最小二乘损失")
    axes[0].set(
        title="不同更新批次如何逼近同一损失",
        xlabel="遍历训练样本的轮数",
        ylabel="标准化空间的半均方误差",
    )
    axes[0].legend()

    table = pd.DataFrame(results)
    axes[1].bar(
        table.method, table.mae, color=["#2563eb", "#0d9488", "#f59e0b", "#64748b"]
    )
    axes[1].set(title="简单线性子模型的验证误差", ylabel="MAE（租赁次数/小时）")

    save_figure(fig, context.figures / "02_gradient_descent.png")

    return {"training_subsample": count, "validation_results": results}


if __name__ == "__main__":
    # 直接运行时解析命令行并准备数据；被 run_all.py 导入时只提供函数。
    stage_cli(run, "手写梯度下降与最小二乘对照")
