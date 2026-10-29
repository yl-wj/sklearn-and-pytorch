"""第 1 章：数据质量、训练集探索、相关分析和低方差筛选。"""

import pandas as pd

from common import (
    NUMERIC,
    Context,
    make_preprocessor,
    plt,
    save_csv,
    save_figure,
    save_json,
    stage_cli,
)


def run(context: Context) -> dict:
    """报告完整数据的结构质量，只用训练数据探索分布与特征关系。"""
    data = context.dataset
    train = data.parts["train"]
    raw = data.raw

    # 1. 质量报告统计缺失、重复和未记录小时；未记录不等于零租赁量。
    # gap_rows_excluded 是切分边界的主动隔离行，与源数据缺少小时不同。
    quality = {
        "rows": len(raw),
        "columns": raw.columns.tolist(),
        "missing_by_column": raw.isna().sum().astype(int).to_dict(),
        "duplicate_hours": int(raw.timestamp.duplicated().sum()),
        "unrecorded_hours": int(
            len(pd.date_range(raw.timestamp.min(), raw.timestamp.max(), freq="h"))
            - len(raw)
        ),
        "gap_rows_excluded": len(raw)
        - sum(len(part.y) for part in data.parts.values()),
        "note": "未记录小时不填成零；天气缺失由各流水线仅用训练数据插补。",
    }
    save_json(quality, context.output / "data_quality.json")

    # 2. 导出每段数据的时间范围和用途，便于检查后续实验有无越界使用。
    splits = pd.DataFrame(
        [
            {
                "partition": name,
                "rows": len(part.y),
                "start": part.raw.timestamp.min(),
                "end": part.raw.timestamp.max(),
                "purpose": purpose,
            }
            for (name, part), purpose in zip(
                data.parts.items(),
                [
                    "fit preprocessing and model; expanding-window CV",
                    "select model family and hyperparameters",
                    "calibrate interval and alert threshold; no refitting",
                    "final evaluation only",
                ],
            )
        ]
    )
    save_csv(splits, context.output / "time_splits.csv")

    # 3. Pearson 观察线性关系，Spearman 观察秩的单调关系，均只使用训练标签。
    # ddof=0 用总体方差口径，便于与后续预处理后检查常量列的方式对照。
    correlations = pd.DataFrame(
        {
            "feature": NUMERIC,
            "pearson": [
                train.X[name].corr(train.y, method="pearson") for name in NUMERIC
            ],
            "spearman": [
                train.X[name].corr(train.y, method="spearman") for name in NUMERIC
            ],
            "variance_ddof0": [train.X[name].var(ddof=0) for name in NUMERIC],
        }
    )
    save_csv(correlations, context.output / "train_correlations.csv")

    # 不根据相关系数直接删除 hour：周期/非线性关系不一定有较高线性相关系数。
    transformed = make_preprocessor().fit_transform(train.X)
    constants = int((transformed.var(axis=0) == 0).sum())

    # 4. 分别展示长期变化、不同工作日类型的小时曲线、需求分布和相关系数。
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    daily = train.raw.set_index("timestamp")["cnt"].resample("D").mean()
    axes[0, 0].plot(daily.index, daily, color="#2563eb", linewidth=1)
    axes[0, 0].set(title="训练期每日平均小时需求", ylabel="租赁次数/小时")

    hourly = pd.DataFrame(
        {"hour": train.X.hour, "workingday": train.X.workingday, "cnt": train.y}
    )
    for kind, label in [(0, "非工作日"), (1, "工作日")]:
        profile = hourly.loc[hourly.workingday == kind].groupby("hour").cnt.mean()
        axes[0, 1].plot(profile.index, profile, marker="o", markersize=3, label=label)

    axes[0, 1].set(
        title="同一小时在不同日型下差异明显", xlabel="小时", ylabel="平均租赁次数"
    )
    axes[0, 1].legend()

    axes[1, 0].hist(train.y, bins=40, color="#0d9488", edgecolor="white")
    axes[1, 0].axvline(
        data.high_cutoff,
        color="#dc2626",
        linestyle="--",
        label=f"高峰界线 {data.high_cutoff:g}",
    )
    axes[1, 0].set(title="训练集需求分布", xlabel="租赁次数/小时", ylabel="小时数")
    axes[1, 0].legend()

    correlations.set_index("feature")[["pearson", "spearman"]].plot.barh(
        ax=axes[1, 1], color=["#2563eb", "#f59e0b"]
    )
    axes[1, 1].set(title="相关分析只使用训练集", xlabel="与需求的相关系数", ylabel="")

    save_figure(fig, context.figures / "01_data_exploration.png")

    result = {
        "training_rows": len(train.y),
        "encoded_columns": transformed.shape[1],
        "constant_encoded_columns": constants,
        "high_demand_cutoff": data.high_cutoff,
    }
    save_json(result, context.output / "feature_summary.json")

    return result


if __name__ == "__main__":
    stage_cli(run, "数据探索与特征工程")
