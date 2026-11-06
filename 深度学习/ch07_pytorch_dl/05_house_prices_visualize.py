"""运行原房价预测脚本并绘图，05_house_prices.py 保持不变。

在 PyCharm 中直接运行本文件即可；只保存图片时可加参数 --no-show。
"""

import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import runpy
import sys
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent


class TrainingLog(io.StringIO):
    """保留终端输出，同时收集每轮打印的测试损失。"""

    def __init__(self):
        super().__init__()
        self.terminal = sys.stdout

    def write(self, text):
        self.terminal.write(text)
        return super().write(text)

    def flush(self):
        self.terminal.flush()
        super().flush()


def run_training():
    original_read_csv = pd.read_csv

    def read_csv_with_fallback(path, *args, **kwargs):
        # 原脚本的绝对路径不存在时，仅在本次运行中使用项目自带的数据。
        local_data = SCRIPT_DIR.parent / "data" / "house_prices.csv"
        if (isinstance(path, (str, Path))
                and Path(path).name == "house_prices.csv"
                and not Path(path).is_file()
                and local_data.is_file()):
            print(f"使用项目数据：{local_data}")
            path = local_data
        return original_read_csv(path, *args, **kwargs)

    log = TrainingLog()
    with redirect_stdout(log), patch.object(pd, "read_csv", read_csv_with_fallback):
        result = runpy.run_path(
            str(SCRIPT_DIR / "05_house_prices.py"), run_name="__main__"
        )

    # 原脚本的 test_loss_list 每轮都会清空，因此从日志还原完整历史。
    test_losses = [
        float(value)
        for value in re.findall(r"Epoch \d+, test_loss: (\S+)", log.getvalue())
    ]
    if len(test_losses) != len(result["loss_list"]):
        raise ValueError("训练与测试损失的轮数不一致，请检查原脚本的日志格式。")
    return result, test_losses


def plot_results(result, test_losses):
    # 使用最终一轮的模型，保持测试集原有顺序，并关闭 Dropout。
    model = result["model"]
    device = result["device"]
    predictions, targets = [], []
    model.eval()
    with torch.no_grad():
        for features, labels in result["test_loader"]:
            predictions.append(model(features.to(device)).reshape(-1).cpu().numpy())
            targets.append(labels.reshape(-1).cpu().numpy())

    y_pred = np.concatenate(predictions).astype(np.float64)
    y_true = np.concatenate(targets).astype(np.float64)
    errors = y_pred - y_true
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    r2 = 1 - np.sum(errors ** 2) / np.sum((y_true - y_true.mean()) ** 2)

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#475569",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "#f4f7fb",
    })
    blue, orange, teal = "#2563eb", "#ea580c", "#0f9388"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="#f4f7fb")
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.09, top=0.82,
                        hspace=0.43, wspace=0.27)
    fig.suptitle("房价预测 · 训练过程与测试集表现", fontsize=21,
                 fontweight="bold", color="#0f172a", y=0.97)
    fig.text(0.5, 0.91,
             f"测试样本 {len(y_true)}   |   MAE {mae:,.0f}   |   "
             f"RMSE {rmse:,.0f}   |   R² {r2:.3f}",
             ha="center", fontsize=12, color="#334155")
    fig.text(0.5, 0.87,
             f"最终模型：{result['epochs']} 轮训练   ·   "
             f"batch size = {result['batch_size']}   ·   "
             f"learning rate = {result['lr']}   ·   {device}",
             ha="center", fontsize=10, color="#64748b")

    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(alpha=0.3, color="#cbd5e1", linestyle="--")
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")

    # 1. 完整的训练 / 测试损失，数值与原脚本逐轮输出一致。
    ax = axes[0, 0]
    epochs = np.arange(1, len(result["loss_list"]) + 1)
    ax.plot(epochs, result["loss_list"], color=blue, linewidth=2,
            label=f"训练损失（末轮 {result['loss_list'][-1]:.4f}）")
    ax.plot(epochs, test_losses, color=orange, linewidth=2,
            label=f"测试损失（末轮 {test_losses[-1]:.4f}）")
    if np.all(np.asarray(result["loss_list"] + test_losses) > 0):
        ax.set_yscale("log")
    ax.set_title("01  训练与测试损失")
    ax.set_xlabel("训练轮次（Epoch）")
    ax.set_ylabel("批次加权 Log-RMSE（对数刻度）")
    ax.legend(frameon=False, fontsize=9)

    # 2. 点越接近虚线，预测越准确。房价除以一万只是为了方便读图。
    ax = axes[0, 1]
    ax.scatter(y_true / 10000, y_pred / 10000, s=23,
               color=blue, alpha=0.55, edgecolors="none", label="测试样本")
    low = min(y_true.min(), y_pred.min()) / 10000
    high = max(y_true.max(), y_pred.max()) / 10000
    margin = max((high - low) * 0.05, 0.1)
    limits = (low - margin, high + margin)
    ax.plot(limits, limits, "--", color=orange, linewidth=1.6,
            label="理想预测：预测值 = 真实值")
    ax.set(xlim=limits, ylim=limits, xlabel="真实房价（万）", ylabel="预测房价（万）")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("02  真实房价与预测房价")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # 3. 展示全部测试样本；排序后更容易观察不同价位的预测偏差。
    ax = axes[1, 0]
    order = np.argsort(y_true)
    sample_index = np.arange(1, len(y_true) + 1)
    ax.plot(sample_index, y_true[order] / 10000, color=orange,
            linewidth=2, label="真实房价")
    ax.scatter(sample_index, y_pred[order] / 10000, color=blue,
               s=13, alpha=0.65, label="预测房价")
    ax.set_title("03  全部测试样本的预测对比")
    ax.set_xlabel("测试样本（按真实房价从低到高排列）")
    ax.set_ylabel("房价（万）")
    ax.legend(frameon=False, fontsize=9)

    # 4. 误差大于零表示高估，小于零表示低估。
    ax = axes[1, 1]
    ax.hist(errors / 10000, bins=30, color=teal, alpha=0.8,
            edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=orange, linestyle="--", linewidth=1.8, label="零误差")
    ax.axvline(errors.mean() / 10000, color=blue, linestyle=":", linewidth=1.8,
               label=f"平均误差 {errors.mean() / 10000:.2f} 万")
    ax.set_title("04  测试集预测误差分布")
    ax.set_xlabel("预测值 − 真实值（万；负值低估，正值高估）")
    ax.set_ylabel("样本数量")
    ax.legend(frameon=False, fontsize=9)

    fig.text(0.5, 0.025,
             "损失曲线沿用原脚本的批次加权结果；MAE、RMSE、R² 根据最终模型在完整测试集上的原始房价计算。",
             ha="center", fontsize=9, color="#64748b")
    output = SCRIPT_DIR / "house_prices_visualization.png"
    fig.savefig(output, dpi=180)
    print(f"\n可视化图片已保存：{output}")
    print(f"测试集：MAE={mae:,.2f}，RMSE={rmse:,.2f}，R2={r2:.4f}")
    return fig


def main():
    parser = argparse.ArgumentParser(description="保留原代码，绘制房价预测可视化")
    parser.add_argument("--no-show", action="store_true", help="只保存图片，不弹出窗口")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    result, test_losses = run_training()
    fig = plot_results(result, test_losses)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
