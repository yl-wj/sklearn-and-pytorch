# -*- coding: utf-8 -*-
"""线性神经网络的 AI 工程应用：预测大语言模型的推理耗时。

场景：给智能客服、代码助手等应用估计等待时间，辅助安排推理任务。
在模型、硬件和解码设置固定的条件下，用三个特征预测整批任务的完成耗时：
    1. 每条请求的输入 token 数；
    2. 每条请求的目标输出 token 数；
    3. 批量大小，也就是这一批同时处理的请求数量。
token 是模型处理文本的基本单位，不等同于汉字数或单词数。

这里假设同一批请求长度相同，并且按指定的目标 token 数生成文本。
因此三个输入在执行前就已知；若文本会提前结束，需另行估计输出长度。

网络结构：三个输入 -> 一个线性输出神经元，没有隐藏层，激活函数为恒等函数。
    预测耗时 = w1 * 输入长度 + w2 * 目标输出长度 + w3 * 批量大小 + b
它与多变量线性回归具有相同的模型形式；本例用 NumPy 手写梯度下降来训练。

数据由程序按人为设置的线性关系生成，仅供教学，不是真实模型的测速记录。
真实耗时可能呈非线性，实际使用时应采集固定环境下的日志并重新训练、评估。

依赖：numpy、pandas、matplotlib。
直接运行可查看图表；添加 --no-show 可仅保存图表，不弹出窗口。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURES = ["input_tokens", "target_output_tokens", "batch_size"]


def make_demo_data(n_samples=600, seed=42):
    """生成可复现的模拟日志，耗时单位为秒。"""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        "input_tokens": rng.integers(128, 4097, n_samples),
        "target_output_tokens": rng.integers(32, 513, n_samples),
        "batch_size": rng.integers(1, 9, n_samples),
    })

    # 以下系数是教学假设，不代表任何真实大模型或显卡的性能。
    # 加入有界噪声来模拟耗时波动；在本例范围内耗时始终大于零。
    noise = rng.uniform(-0.6, 0.6, n_samples)
    data["latency_seconds"] = (
        0.8
        + 0.0005 * data["input_tokens"]
        + 0.025 * data["target_output_tokens"]
        + 0.18 * data["batch_size"]
        + noise
    )
    return data


def train_linear_neuron(X, y, learning_rate=0.05, epochs=800):
    """训练一个线性神经元；X 为标准化后的特征，y 为以秒计的耗时。"""
    weights = np.zeros(X.shape[1])
    bias = 0.0
    loss_history = []

    for _ in range(epochs):
        # 前向计算：矩阵乘法一次得到所有训练样本的预测值。
        predictions = X @ weights + bias
        errors = predictions - y

        # MSE = mean((预测值 - 真实值) ** 2)，求它对权重和偏置的梯度。
        grad_weights = 2.0 / len(X) * X.T @ errors
        grad_bias = 2.0 * errors.mean()

        # 沿损失下降的方向更新参数；这里没有调用现成回归模型。
        weights -= learning_rate * grad_weights
        bias -= learning_rate * grad_bias

        # 记录更新后的损失，使最后一个损失与返回的参数一致。
        loss_history.append(np.mean((X @ weights + bias - y) ** 2))

    return weights, bias, np.array(loss_history)


def plot_results(loss_history, y_test, y_pred, examples):
    """展示学习过程、测试误差和三个新任务的预测结果。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("线性神经网络：大模型推理耗时预测（教学模拟数据）", fontsize=16)

    ax = axes[0, 0]
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, color="#2563eb")
    ax.set(title="梯度下降的训练过程", xlabel="训练轮数", ylabel="训练集 MSE（秒²）")
    ax.set_yscale("log")

    ax = axes[0, 1]
    ax.scatter(y_test, y_pred, alpha=0.65, color="#0891b2", label="测试样本")
    lower = min(y_test.min(), y_pred.min())
    upper = max(y_test.max(), y_pred.max())
    ax.plot([lower, upper], [lower, upper], "--", color="#ef4444", label="理想预测")
    ax.set(title="预测值越接近虚线越准确", xlabel="模拟实测耗时（秒）", ylabel="预测耗时（秒）")
    ax.legend()

    ax = axes[1, 0]
    ax.scatter(y_pred, y_pred - y_test, alpha=0.65, color="#7c3aed")
    ax.axhline(0, linestyle="--", color="#ef4444")
    ax.set(title="残差分布：观察是否存在系统性偏差", xlabel="预测耗时（秒）", ylabel="预测值 - 模拟实测值（秒）")

    ax = axes[1, 1]
    bars = ax.bar(examples.index, examples["predicted_seconds"], color=["#0891b2", "#2563eb", "#7c3aed"])
    ax.bar_label(bars, fmt="%.2f 秒", padding=4)
    ax.set(title="三个新任务的耗时估计", ylabel="预测耗时（秒）")
    ax.set_ylim(0, examples["predicted_seconds"].max() * 1.2)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
    return fig


def main(show_plot=True):
    data = make_demo_data()
    print("大模型推理耗时预测：以下数据和结果均为教学模拟。")
    print("\n模拟日志的前五行：")
    print(data.head().to_string(index=False))

    # 先随机划分 80% 训练集、20% 测试集，测试集不参与参数更新。
    indices = np.random.default_rng(7).permutation(len(data))
    split = int(len(data) * 0.8)
    train_data = data.iloc[indices[:split]]
    test_data = data.iloc[indices[split:]]
    X_train = train_data[FEATURES].to_numpy(dtype=float)
    X_test = test_data[FEATURES].to_numpy(dtype=float)
    y_train = train_data["latency_seconds"].to_numpy()
    y_test = test_data["latency_seconds"].to_numpy()
    print(f"\n训练集：{len(train_data)} 条；测试集：{len(test_data)} 条。")

    # 输入长度和批量大小的量纲差别很大，标准化有助于梯度下降稳定收敛。
    # 均值和标准差只从训练集计算，防止测试集信息泄漏。
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    x_std = np.where(x_std == 0, 1.0, x_std)
    X_train_scaled = (X_train - x_mean) / x_std
    X_test_scaled = (X_test - x_mean) / x_std

    weights, bias, loss_history = train_linear_neuron(X_train_scaled, y_train)
    y_pred = X_test_scaled @ weights + bias

    # 回到原始单位，才能解释每个输入对应的权重。
    original_weights = weights / x_std
    original_bias = bias - x_mean @ original_weights
    print("\n学到的线性神经元（耗时单位为秒）：")
    print(
        f"耗时 = {original_bias:.4f}"
        f" + {original_weights[0]:.6f} × 输入 token 数"
        f" + {original_weights[1]:.6f} × 目标输出 token 数"
        f" + {original_weights[2]:.4f} × 批量大小"
    )
    print(f"其他输入不变时，输入增加 1000 token，预测耗时增加 {original_weights[0] * 1000:.3f} 秒。")
    print(f"其他输入不变时，目标输出增加 100 token，预测耗时增加 {original_weights[1] * 100:.3f} 秒。")

    # 与“所有任务一律预测为训练集平均耗时”的简单基线比较。
    errors = y_pred - y_test
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    r2 = 1.0 - np.sum(errors ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    baseline_mae = np.mean(np.abs(y_train.mean() - y_test))
    print("\n未参与训练的测试集评估：")
    print(f"MAE（平均绝对误差，越小越好）：{mae:.4f} 秒")
    print(f"RMSE（均方根误差，越小越好）：{rmse:.4f} 秒")
    print(f"R²（决定系数，越接近 1 越好）：{r2:.4f}")
    print(f"平均值基线的 MAE：{baseline_mae:.4f} 秒")
    print(f"训练 MSE：{loss_history[0]:.4f} -> {loss_history[-1]:.4f} 秒²")

    # 新任务也必须使用训练集的标准化参数，不能重新计算均值、标准差。
    examples = pd.DataFrame(
        [[256, 64, 1], [1024, 256, 2], [4096, 512, 4]],
        columns=FEATURES,
        index=["简短问答", "代码解释", "长文摘要"],
    )
    examples_scaled = (examples[FEATURES].to_numpy(dtype=float) - x_mean) / x_std
    examples["predicted_seconds"] = examples_scaled @ weights + bias
    print("\n新任务预测（特征范围与模拟训练数据一致）：")
    print(examples.round(3).to_string())
    print("注：这里是整批任务的耗时估计；上述数值不代表真实大模型的性能。")

    fig = plot_results(loss_history, y_test, y_pred, examples)
    output_path = Path(__file__).resolve().with_name("大模型推理耗时预测.png")
    fig.savefig(output_path, dpi=150)
    print(f"\n图表已保存：{output_path}")
    if show_plot:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用线性神经元预测大模型推理耗时（教学模拟）。")
    parser.add_argument("--no-show", action="store_true", help="仅保存图表，不弹出绘图窗口")
    args = parser.parse_args()
    main(show_plot=not args.no_show)
