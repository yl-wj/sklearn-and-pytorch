"""读取已经训练好的两条完整流水线，对新小时条件生成运营预警建议。"""

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from common import ROOT, configure_output, engineer_features, save_csv, validate_inputs
from classification import positive_probability


def predict_frame(
    raw, regression_bundle, classification_bundle, capacity=None
) -> pd.DataFrame:
    """将原始小时条件转成需求估算、预测区间和预警建议。

    两个 bundle 分别由回归与分类章节保存，包含完整流水线和校准参数。
    capacity 可选，单位为“可保障的租赁次数/小时”，用于估算服务缺口。
    """
    # 1. 检查日期、编码和天气尺度，再按训练时相同的规则构造特征。
    checked = validate_inputs(raw)
    features = engineer_features(checked)

    # 2. 回归给出租赁量，独立校准得到的 radius 决定预测区间半径。
    prediction = np.maximum(0, regression_bundle["model"].predict(features))
    radius = regression_bundle["radius"]

    # 3. 二分类分数与保存的动作阈值比较，三分类模型独立给出需求档位。
    probability = positive_probability(classification_bundle["binary_model"], features)
    alert = probability >= classification_bundle["threshold"]
    bands = classification_bundle["multiclass_model"].predict(features)
    labels = np.array(["低需求", "常规需求", "高需求"])

    # 4. 将区间向外取整，避免因显示精度而缩窄区间。
    # 回归和二分类可能给出不同的高峰判断，保留分歧标记以便人工复核。
    result = pd.DataFrame(
        {
            "timestamp": checked.timestamp,
            "estimated_rentals_per_hour": np.round(prediction, 2),
            "interval_lower": np.floor(np.maximum(0, prediction - radius)).astype(int),
            "interval_upper": np.ceil(prediction + radius).astype(int),
            "high_demand_score": np.round(probability, 4),
            "high_demand_alert": alert,
            "demand_band": labels[bands],
            "model_disagreement": alert
            != (prediction >= classification_bundle["high_cutoff"]),
            "suggestion": np.where(
                alert, "优先核查高峰时段服务保障", "按常规计划，持续观察"
            ),
        }
    )

    # 5. 提供计划服务能力时，再计算非负缺口；这里的差额仍是租赁次数。
    if capacity is not None:
        if not np.isfinite(capacity) or capacity < 0:
            raise ValueError("服务能力必须为非负有限数，单位是可保障的租赁次数/小时。")

        result["planned_service_capacity_per_hour"] = capacity
        result["estimated_service_gap_per_hour"] = np.maximum(
            0, np.ceil(prediction - capacity)
        ).astype(int)

    return result


def main():
    """读取输入 CSV 和已训练模型，批量预测后保存结果。"""
    configure_output()

    parser = argparse.ArgumentParser(description="新小时条件下的需求估算与高峰预警")
    parser.add_argument(
        "--input", type=Path, default=ROOT / "examples" / "new_hours.csv"
    )
    parser.add_argument("--models-dir", type=Path, default=ROOT / "outputs" / "models")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "new_hour_predictions.csv"
    )
    parser.add_argument(
        "--capacity",
        type=float,
        help="示例服务能力（租赁次数/小时），不是站点库存或要调运的车辆数",
    )
    args = parser.parse_args()

    # 先检查两份模型是否齐全，让缺失文件时的报错明确指出下一步操作。
    for name in ["regression.joblib", "classification.joblib"]:
        if not (args.models_dir / name).is_file():
            parser.error(
                f"缺少 {args.models_dir / name}；请先运行 run_all.py，或指定已有 --models-dir。"
            )

    regression_bundle = joblib.load(args.models_dir / "regression.joblib")
    classification_bundle = joblib.load(args.models_dir / "classification.joblib")

    result = predict_frame(
        pd.read_csv(args.input), regression_bundle, classification_bundle, args.capacity
    )
    save_csv(result, args.output)

    print(result.to_string(index=False))
    print(f"预测结果：{args.output.resolve()}")


if __name__ == "__main__":
    main()
