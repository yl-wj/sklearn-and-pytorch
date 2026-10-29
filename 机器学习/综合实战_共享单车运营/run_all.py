"""统一入口：从原始数据到模型、图表、运营建议和可追溯报告。"""

from datetime import datetime, timezone
import hashlib
import platform
from time import perf_counter

from common import ROOT, SEED, make_context, parser_for, save_csv, save_json
import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

import classification
import explore
import extra_algorithms
import gradient_descent
from monitor import build_reference, monitor_frame
from predict import predict_frame
import regression
import segmentation


def write_report(context, results, elapsed: float) -> None:
    """将各章实际返回的结果汇总成 Markdown 报告，链接对应图表和明细。"""
    reg, clf, clusters = [
        results[key] for key in ["regression", "classification", "segmentation"]
    ]

    # 以日历均值基线计算误差改善比例，比只对照全局均值更贴近业务场景。
    baseline = next(
        item for item in reg["test_baselines"] if item["model"] == "CalendarMean"
    )
    improvement = 1 - reg["test"]["mae"] / baseline["mae"]
    binary = clf["test_selected_threshold"]

    # 先拼接模型比较表的行，再插入报告模板；所有数字都来自本次运行结果。
    rows = "\n".join(
        f"| {item['model']} | {item['mae']:.2f} | {item['rmse']:.2f} | {item['r2']:.3f} |"
        for item in reg["test_baselines"]
    )

    text = f"""# 本次运行结果

运行模式：{'快速教学模式' if context.quick else '完整模式'}。数据共 {len(context.dataset.raw):,} 行；耗时 {elapsed:.1f} 秒。
随机种子为 {SEED}，数据、代码哈希和包版本见 [run_metadata.json](run_metadata.json)。

## 小时需求估算

模型由验证集 MAE 选择：**{reg['winner']}**。以下测试集始终不参与选择。

| 模型 | MAE（次/小时） | RMSE | R² |
| --- | ---: | ---: | ---: |
{rows}

相对同类工作日同一小时的历史均值基线，MAE 降低 **{improvement:.1%}**。
这是历史数据上的误差比较，不能换算成已经实现的经营收益。

名义 {(reg['nominal_coverage']):.0%} 预测区间的测试实际覆盖率为 **{reg['test_coverage']:.1%}**，
平均区间宽度为 {reg['mean_interval_width']:.1f} 次/小时。
这是未来单个小时需求的预测区间，不是平均需求的置信区间。
时间漂移破坏可交换性时，不能承诺达到名义覆盖率。

![需求估算与模型解释](figures/03_regression.png)

## 高峰预警与三档需求

高峰是 cnt ≥ {clf['high_demand_cutoff']:g}，低需求是 cnt < {clf['low_demand_cutoff']:g}，界线只由训练集确定。
二分类模型：{clf['binary_winner']}，验证集按 AP 选择；校准集按 `5×漏报+1×误报` 选择阈值 **{clf['alert_threshold']:.2f}**。

| 测试策略 | 漏报 FN | 误报 FP | 召回率 | F1 | 教学代价总和 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认阈值 0.50 | {clf['test_default']['fn']} | {clf['test_default']['fp']} | {clf['test_default']['recall']:.3f} | {clf['test_default']['f1']:.3f} | {clf['test_default']['cost']:.0f} |
| 校准集选择阈值 | {binary['fn']} | {binary['fp']} | {binary['recall']:.3f} | {binary['f1']:.3f} | {binary['cost']:.0f} |

测试 ROC-AUC={binary['roc_auc']:.3f}，AP={binary['average_precision']:.3f}。
代价 5:1 是明确的教学假设，实际应由业务确定；校准最优不保证未来最优。
三档模型由验证集宏 F1 选择：{clf['multiclass_winner']}，测试宏 F1={clf['multiclass_test']['macro avg']['f1-score']:.3f}。

![分类与预警](figures/04_classification.png)

## 运营日型与补充算法

训练期按轮廓系数选择 K={clusters['selected_k']}，轮廓系数={clusters['silhouette']:.3f}。
PCA 二维保留方差比例={clusters['pca_two_components_explained']:.1%}。
具体峰时和复盘建议见 [cluster_operations_notes.csv](cluster_operations_notes.csv)。
整天实际曲线仅用于事后复盘，不能直接用于预测尚未发生的一天。

![运营日型](figures/05_day_segmentation.png)

SVM、朴素贝叶斯、多层感知机、IsolationForest、DBSCAN 的验证结果见
[extra_algorithms_summary.json](extra_algorithms_summary.json) 和 [补充算法图](figures/06_extra_algorithms.png)。
这些扩展只用训练与验证数据，不再利用测试集挑选算法。

## 预测和监控

新小时输入示例的结果见 [new_hour_predictions.csv](new_hour_predictions.csv)。
示例服务能力为 300 次/小时，服务缺口表示“租赁服务次数”的差值，不能作为要调运的自行车数量。
回归和分类是独立模型，发生分歧的小时会标记 `model_disagreement`，供人工复核。
输入漂移见 [feature_drift_test.csv](feature_drift_test.csv)，训练参考分布不随测试数据更新。

## 适用范围

这是全系统 2011～2012 年历史条件需求建模。回测天气为实际观测值；提前运营估算应输入当时可获得的天气预报，
并重新验证预报误差的影响。数据没有站点库存、归还流、路网和车辆行程，不能给出站点调运路线或最优库存。
租赁次数还可能受当时可用车辆约束，不等于所有未受约束的潜在需求。
用于当前城市时需要重新收集数据、训练和验证。

数据来源：[UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)，
Hadi Fanaee-T，DOI: 10.24432/C5W894，CC BY 4.0。原始数据与来源校验记录在项目 data 目录。
"""

    (context.output / "本次运行报告.md").write_text(text, encoding="utf-8")


def main():
    """按章节运行实验，再演示预测和监控，最后写入报告与复现信息。"""
    # 1. 各章共享同一份数据切分、快速模式设置和输出位置。
    args = parser_for("共享单车运营：从数据、训练、校准、测试到预测监控").parse_args()
    context = make_context(args)

    started = perf_counter()
    results = {}

    # 状态文件记录已完成的阶段；中途失败时保留进度和错误，方便定位。
    status_path = context.output / "run_status.json"
    save_json({"status": "running", "completed_stages": []}, status_path)

    # 2. 按阅读顺序执行各章；回归和分类会保存后续预测所需的模型。
    stages = [
        ("exploration", explore.run),
        ("gradient_descent", gradient_descent.run),
        ("regression", regression.run),
        ("classification", classification.run),
        ("segmentation", segmentation.run),
        ("extra_algorithms", extra_algorithms.run),
    ]

    try:
        for number, (name, run) in enumerate(stages, start=1):
            print(f"\n[{number}/{len(stages) + 1}] {name}", flush=True)
            results[name] = run(context)
            save_json(
                {"status": "running", "completed_stages": list(results)}, status_path
            )

        # 3. 只用训练特征建立监控参考，后面的测试批次不更新分箱或占比。
        print("\n[7/7] 新小时预测与输入漂移监控", flush=True)
        reference = build_reference(context.dataset.parts["train"].X)
        save_json(reference, context.output / "monitor_reference.json")

        # 从磁盘重载完整流水线，用示例输入验证训练产物可以直接用于预测。
        reg_bundle = joblib.load(context.models / "regression.joblib")
        clf_bundle = joblib.load(context.models / "classification.joblib")
        new_inputs = pd.read_csv(ROOT / "examples" / "new_hours.csv")
        predictions = predict_frame(new_inputs, reg_bundle, clf_bundle, capacity=300)
        save_csv(predictions, context.output / "new_hour_predictions.csv")

        # 使用保留的测试期输入演示漂移监控，并导出带实际标签的 CLI 示例文件。
        test_raw = context.dataset.parts["test"].raw
        report, drift = monitor_frame(test_raw, reference)
        save_json(report, context.output / "monitoring_test.json")
        save_csv(drift, context.output / "feature_drift_test.csv")
        save_csv(
            test_raw.drop(columns=["timestamp"]),
            context.output / "test_hours_with_actuals.csv",
        )
        results["monitoring"] = report

        # 4. 记录环境版本和数据、源码哈希，方便确认不同运行是否使用相同输入。
        input_path = args.data_path.resolve()
        save_json(
            {
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "seed": SEED,
                "quick": context.quick,
                "python": platform.python_version(),
                "versions": {
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__,
                    "matplotlib": matplotlib.__version__,
                    "joblib": joblib.__version__,
                },
                "input_file": input_path,
                "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "source_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(ROOT.glob("*.py"))
                },
            },
            context.output / "run_metadata.json",
        )

        # 5. 全部阶段成功后写摘要和报告，再把状态标记为 complete。
        elapsed = perf_counter() - started
        save_json(results, context.output / "summary.json")
        write_report(context, results, elapsed)
        save_json(
            {
                "status": "complete",
                "completed_stages": list(results),
                "elapsed_seconds": elapsed,
            },
            status_path,
        )

    except Exception as exc:
        # 保存错误后继续抛出，让终端保留完整调用栈，避免失败被当成正常结束。
        save_json(
            {
                "status": "failed",
                "completed_stages": list(results),
                "error": f"{type(exc).__name__}: {exc}",
            },
            status_path,
        )
        raise

    print(f"\n全部完成，耗时 {elapsed:.1f} 秒。")
    print(f"阅读报告：{context.output / '本次运行报告.md'}")


if __name__ == "__main__":
    main()
