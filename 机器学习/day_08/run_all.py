"""统一运行 day_08；默认十课，也可用 --lessons 1 4 8 选择章节。"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import os
import platform
from pathlib import Path
import sys
from time import perf_counter

from _common import ROOT, SEED, configure, save_json
import matplotlib
import numpy as np
import pandas as pd
import sklearn

LESSONS = [
    ("01_decision_tree", "决策树"), ("02_random_forest", "随机森林"),
    ("03_boosting", "Boosting"), ("04_svm", "SVM"),
    ("05_naive_bayes", "朴素贝叶斯"), ("06_mlp", "多层感知机"),
    ("07_dbscan", "DBSCAN"), ("08_anomaly_detection", "异常检测"),
    ("09_model_evaluation", "评价、解释与防泄漏"),
    ("10_uncertainty_and_monitoring", "区间、阈值与监控"),
]


def compact_metrics(result):
    values = result.get("test", result.get("regression_test", {}))
    if "macro_f1" in values:
        return f"测试 Accuracy={values['accuracy']:.3f}，宏 F1={values['macro_f1']:.3f}"
    if "mae" in values:
        return f"测试 MAE={values['mae']:.2f}，R²={values['r2']:.3f}"
    if "f1" in values:
        return f"模拟异常测试 Precision={values['precision']:.3f}，Recall={values['recall']:.3f}"
    return f"簇数={result.get('clusters')}，噪声比例={result.get('noise_fraction', 0):.1%}"


def main():
    configure()
    parser = argparse.ArgumentParser(description="day_08：常见新算法的独立课程与代码")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--lessons", type=int, nargs="+", choices=range(1, 11), default=list(range(1, 11)))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = list(dict.fromkeys(args.lessons))
    results = {}
    started = perf_counter()
    save_json({"status": "running", "requested_lessons": selected, "completed": []}, output / "run_status.json")
    try:
        for number in selected:
            slug, title = LESSONS[number - 1]
            print(f"[{number:02d}/10] {title}", flush=True)
            spec = importlib.util.spec_from_file_location(f"day08_{slug}", ROOT / f"{slug}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            folder = output / slug
            folder.mkdir(exist_ok=True)
            result = module.run(folder)
            save_json(result, folder / "metrics.json")
            results[slug] = result
            print(f"  {compact_metrics(result)}", flush=True)
            save_json({"status": "running", "requested_lessons": selected,
                       "completed": list(results)}, output / "run_status.json")
    except Exception as exc:
        save_json({"status": "failed", "requested_lessons": selected, "completed": list(results),
                   "error": f"{type(exc).__name__}: {exc}"}, output / "run_status.json")
        raise
    elapsed = perf_counter() - started
    save_json(results, output / "summary.json")
    save_json({"finished_at_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(ROOT.glob("*.py"))},
        "data": "Wine/Digits 为 sklearn 自带数据；其余数值案例为模拟，短信为手工编写，无联网下载。",
    }, output / "run_metadata.json")
    lines = ["# day_08 本次运行结果", "", f"已完成 {len(results)} 课，耗时 {elapsed:.1f} 秒。",
             "", "各课使用不同数据，评分只在本课内部比较；不能拿不同任务的准确率给算法排总名次。",
             "Wine/Digits 为自带真实小型数据，双月、能耗、传感量为模拟，短信为手工格式演示。",
             "", "| 课程 | 本次结果 | 详细指标 |", "| --- | --- | --- |"]
    for slug, result in results.items():
        lines.append(f"| {result['lesson']} | {compact_metrics(result)} | [metrics.json]({slug}/metrics.json) |")
    for slug, result in results.items():
        lines.extend(["", f"## {result['lesson']}", "", result.get("note", "参数选择见各课讲解与验证 CSV。"), ""])
        for figure in sorted((output / slug).glob("*.png")):
            lines.extend([f"![{figure.stem}]({slug}/{figure.name})", ""])
    lines.extend(["", "运行环境、随机种子和源码哈希见 [run_metadata.json](run_metadata.json)。",
                  "各课算法原理与练习从 [day_08 README](../README.md) 进入。"])
    # 自定义输出位置可能不在 day_08 下，使用正确相对路径。
    try:
        relative_readme = Path(os.path.relpath(ROOT / "README.md", output)).as_posix()
    except ValueError:  # Windows 两个盘符之间不能计算相对路径。
        relative_readme = (ROOT / "README.md").as_posix()
    lines[-1] = f"各课算法原理与练习从 [day_08 README]({relative_readme}) 进入。"
    (output / "运行结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"status": "complete", "requested_lessons": selected,
               "completed": list(results), "elapsed_seconds": elapsed}, output / "run_status.json")
    print(f"\n全部完成：{output / '运行结果.md'}")

if __name__ == "__main__":
    main()
