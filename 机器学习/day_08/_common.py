"""day_08 的公共工具：固定实验边界、保存结果；算法本身在各课脚本中。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
SEED = 42


def configure():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [name for name in
        ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"] if name in installed] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def _serialize(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(f"无法保存 {type(value).__name__}")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_serialize,
                               allow_nan=False) + "\n", encoding="utf-8")


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@dataclass
class Split:
    X_train: object
    X_valid: object
    X_test: object
    y_train: object
    y_valid: object
    y_test: object


def three_way_split(X, y, classification=True):
    """独立样本的 60/20/20 切分；不适用于小时需求等时序数据。"""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y if classification else None)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED,
        stratify=y_dev if classification else None)
    return Split(X_train, X_valid, X_test, y_train, y_valid, y_test)


def classification_metrics(y, prediction):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0))}


def regression_metrics(y, prediction):
    return {"mae": float(mean_absolute_error(y, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": float(r2_score(y, prediction))}


def binary_metrics(y, score, threshold=0.5, fn_cost=5.0, fp_cost=1.0):
    predicted = np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {"threshold": float(threshold), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, score)) if both else None,
            "average_precision": float(average_precision_score(y, score)) if both else None,
            "cost": float(fn_cost * fn + fp_cost * fp)}


ENERGY_FEATURES = ["floor_area", "outdoor_temp", "occupants", "operating_hours", "building_age"]


def make_energy_data(n=1800, seed=SEED):
    """可控模拟的建筑日能耗，不是采集数据或真实物理定律。"""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"floor_area": rng.uniform(50, 250, n),
                      "outdoor_temp": rng.uniform(-5, 40, n),
                      "occupants": rng.integers(0, 31, n),
                      "operating_hours": rng.uniform(0, 24, n),
                      "building_age": rng.uniform(0, 40, n)})
    y = (25 + 0.5 * X.floor_area + 2.4 * X.occupants + 5 * X.operating_hours
         + 0.5 * np.maximum(X.outdoor_temp - 24, 0) ** 2
         + 0.3 * np.maximum(18 - X.outdoor_temp, 0) ** 2
         + 0.025 * X.floor_area * X.operating_hours
         + 0.7 * X.building_age + rng.normal(0, 12, n))
    return X, np.maximum(y, 0).rename("energy_kwh")


def finite_sample_radius(y, prediction, alpha=0.1):
    """校准集残差的第 ceil((m+1)*(1-alpha)) 个顺序统计量。"""
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or prediction.shape != y.shape or not 0 < alpha < 1:
        raise ValueError("需要等长一维标签/预测，以及 0<alpha<1。")
    residual = np.abs(y - prediction)
    if not np.isfinite(residual).all():
        raise ValueError("残差必须为有限值。")
    rank = math.ceil((len(residual) + 1) * (1 - alpha))
    if not 1 <= rank <= len(residual):
        raise ValueError("校准样本不足以计算指定覆盖率的有限区间。")
    return float(np.partition(residual, rank - 1)[rank - 1])


def choose_alert_threshold(y, score, fn_cost=5.0, fp_cost=1.0):
    """只传入校准标签/分数；不得用最终测试标签调用来挑阈值。"""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if y.ndim != 1 or score.shape != y.shape or len(y) == 0:
        raise ValueError("标签和分数必须是非空、等长的一维数据。")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all() or not ((0 <= score) & (score <= 1)).all():
        raise ValueError("标签须为 0/1，分数须在 [0,1]。")
    if not np.isfinite([fn_cost, fp_cost]).all() or fn_cost <= 0 or fp_cost <= 0:
        raise ValueError("漏报和误报代价必须为正的有限数。")
    # >1 的末尾候选表示永不告警，即使有预测分数恰为 1 也能覆盖该策略。
    thresholds = np.append(np.linspace(0, 1, 101), np.nextafter(1.0, np.inf))
    rows = pd.DataFrame([binary_metrics(y, score, t, fn_cost, fp_cost) for t in thresholds])
    best = rows.sort_values(["cost", "fp", "threshold"], ascending=[True, True, False]).iloc[0]
    return float(best.threshold), rows


def bin_distribution(values, interior_edges):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    counts = np.histogram(finite, bins=[-np.inf, *interior_edges, np.inf])[0].astype(float)
    counts = np.append(counts, len(values) - len(finite)) + 1e-6
    return counts / counts.sum()


def psi_against_training(train, current):
    train = np.asarray(train, dtype=float)
    finite = train[np.isfinite(train)]
    if len(finite) == 0:
        raise ValueError("训练参考列至少需要一个有限数值。")
    edges = np.unique(np.quantile(finite, np.arange(0.1, 1, 0.1)))
    p, q = bin_distribution(train, edges), bin_distribution(current, edges)
    return float(np.sum((q - p) * np.log(q / p)))


def lesson_cli(run, slug, description):
    configure()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / slug)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = run(output)
    save_json(result, output / "metrics.json")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_serialize))
    print(f"图表、数据和指标保存在：{output}")
