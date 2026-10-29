"""第 7 章：冻结训练参考分布，监控新批次输入漂移与延迟到达的实际误差。"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from common import (
    CATEGORICAL,
    NUMERIC,
    ROOT,
    configure_output,
    engineer_features,
    predict_demand,
    regression_metrics,
    save_csv,
    save_json,
    validate_inputs,
)


def bin_distribution(values, interior_edges) -> np.ndarray:
    """使用固定分箱边界统计占比，额外保留两端区间和缺失值箱。"""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]

    # 正负无穷作为外边界，保证超出训练值域的新数值也计入分布。
    counts = np.histogram(finite, bins=[-np.inf, *interior_edges, np.inf])[0]

    # 缺失作为独立一箱；加小量是为避免 log(0)，不是填补输入特征。
    counts = np.append(counts, len(values) - len(finite)).astype(float) + 1e-6
    return counts / counts.sum()


def population_stability_index(reference, current) -> float:
    """计算 PSI：分箱占比变化越大，数值越高；两组占比应已做正数平滑。"""
    reference, current = np.asarray(reference), np.asarray(current)
    return float(np.sum((current - reference) * np.log(current / reference)))


def build_reference(train_features: pd.DataFrame) -> dict:
    """从训练特征生成固定参考：数值分箱及其占比、已见类别集合。"""
    numeric = {}
    for name in NUMERIC:
        observed = train_features[name].dropna()

        # 按十分位数切分，unique 合并重复边界，兼容大量取值相同的特征。
        edges = np.unique(np.quantile(observed, np.arange(0.1, 1.0, 0.1))).tolist()
        numeric[name] = {
            "interior_edges": edges,
            "distribution": bin_distribution(train_features[name], edges).tolist(),
        }

    return {
        "numeric": numeric,
        "categories": {
            name: sorted(train_features[name].dropna().unique().tolist())
            for name in CATEGORICAL
        },
        "rows": len(train_features),
        "note": "PSI>0.2 只是演示复核门槛；季节变化也会造成漂移，不能据此自动判定模型失效。",
    }


def monitor_frame(raw: pd.DataFrame, reference: dict) -> tuple[dict, pd.DataFrame]:
    """将当前批次与冻结参考比较，返回整体摘要和逐个数值特征的漂移表。"""
    # 有 cnt 时顺便校验实际标签，无标签时也能完成输入分布监控。
    checked = validate_inputs(raw, require_target="cnt" in raw.columns)
    features = engineer_features(checked)

    # 复用训练期边界，不能对当前批次重新分箱，否则两份占比无法逐箱比较。
    rows = []
    for name, info in reference["numeric"].items():
        current = bin_distribution(features[name], info["interior_edges"])
        psi = population_stability_index(info["distribution"], current)
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "review_flag": psi > 0.2,
                "missing_fraction": float(features[name].isna().mean()),
            }
        )

    # 类别列报告未见类别的比例，数值列另报缺失比例，便于定位输入变化来源。
    unknown = {
        name: float((~features[name].isin(known)).mean())
        for name, known in reference["categories"].items()
    }

    report = {
        "rows": len(features),
        "unknown_category_fractions": unknown,
        "numeric_review_flags": sum(int(row["review_flag"]) for row in rows),
        "interpretation": reference["note"],
        "small_batch_note": "小批次 PSI 不稳定，正式监控需固定窗口、季节基线及足够样本。",
    }

    return report, pd.DataFrame(rows)


def main():
    """读取参考分布并监控输入；实际租赁量到达后，再附加回归误差。"""
    configure_output()

    parser = argparse.ArgumentParser(description="批量输入漂移与有标签时的误差监控")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "outputs" / "models")
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "outputs" / "monitor_reference.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "monitoring"
    )
    args = parser.parse_args()

    if not args.reference.is_file():
        parser.error("找不到训练参考分布，请先完整运行 run_all.py。")

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    raw = pd.read_csv(args.input)
    report, table = monitor_frame(raw, reference)

    # 只有实际 cnt 已到达时才能计算误差；这里仅评价，不更新模型或参考分布。
    if "cnt" in raw.columns:
        import joblib

        reg = joblib.load(args.models_dir / "regression.joblib")
        predicted = predict_demand(reg["model"], engineer_features(raw))
        report["observed_regression_metrics"] = regression_metrics(
            raw["cnt"], predicted
        )

    save_csv(table, args.output_dir / "feature_drift.csv")
    save_json(report, args.output_dir / "monitor_report.json")

    print(table.to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
