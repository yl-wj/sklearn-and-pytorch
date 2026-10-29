"""各章节共用的数据契约、特征工程、流水线和评价工具。

数据从原始 CSV 依次经过 validate_inputs、engineer_features 和 temporal_split。
训练脚本用 make_model 组装预处理与模型，预测脚本复用相同的特征构造规则。
校准函数只负责计算区间半径或预警阈值，不重新拟合已经选定的模型。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen
import zipfile

# 在导入数值库之前限制线程；网格搜索也统一 n_jobs=1，兼容 Windows 中文路径。
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")  # 所有图片保存到文件，不弹窗、不阻塞后续章节。
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)

# 默认路径以当前文件为基准，从 PyCharm 或仓库根目录启动都能找到数据。
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "hour.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
SEED = 42
ALPHA = 0.10  # 预测区间的名义未覆盖比例，对应 90% 的名义覆盖率。
FN_COST = 5.0  # 教学用代价单位，不代表真实金额或已实现的经营收益。
FP_COST = 1.0

# 原始输入只包含预测时可提供的日期、小时和天气，不包含实际租赁量。
RAW_INPUTS = [
    "dteday",
    "hr",
    "holiday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]
WEATHER = ["temp", "atemp", "hum", "windspeed"]

# 连续特征与类别特征分开预处理；hour 等编码不能简单当成连续大小关系。
NUMERIC = WEATHER + ["year_index", "hour_sin", "hour_cos"]
CATEGORICAL = ["hour", "month", "weekday", "holiday", "workingday", "weathersit"]
FEATURES = NUMERIC + CATEGORICAL

# cnt 是标签，casual + registered 可直接还原标签，instant 是原始行编号。
FORBIDDEN = {"cnt", "casual", "registered", "instant"}


def configure_output() -> None:
    """统一终端编码和图表样式，优先使用本机已安装的中文字体。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    installed = {font.name for font in font_manager.fontManager.ttflist}
    choices = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]
    plt.rcParams["font.sans-serif"] = [
        name for name in choices if name in installed
    ] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def _json_value(value):
    """把 JSON 默认不支持的 NumPy 数值、数组和路径转成基础类型。"""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(f"无法序列化：{type(value).__name__}")


def save_json(value, path: Path) -> None:
    """保存可直接阅读的中文 JSON；拒绝 NaN，避免写出无效数值结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2, default=_json_value, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    """保存不含行索引的 CSV，使用带 BOM 的 UTF-8 方便 Excel 识别中文。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, path: Path) -> None:
    """将图表写入文件并关闭，避免连续运行多个章节时积累绘图对象。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ensure_data(path: Path = DEFAULT_DATA, offline: bool = False) -> Path:
    """优先读取随项目缓存的原始 CSV；缺失时从 UCI 下载，不生成替代假数据。"""
    path = Path(path).resolve()

    # 自定义路径缺失时直接报错，避免误把下载的数据写到用户指定的其他位置。
    if path.is_file():
        return path
    if offline or path != DEFAULT_DATA.resolve():
        raise FileNotFoundError(
            f"找不到数据：{path}。请运行 prepare_data.py，或通过 --data-path 指定 hour.csv。"
        )

    print("正在从 UCI 下载原始数据……", flush=True)
    request = Request(
        DATA_URL, headers={"User-Agent": "Python bike-sharing-learning/1.0"}
    )

    try:
        with urlopen(request, timeout=45) as response:
            archive_bytes = response.read()

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            names = archive.namelist()
            member = next(
                name for name in names if Path(name).name.lower() == "hour.csv"
            )
            csv_bytes = archive.read(member)
            readmes = [
                name for name in names if Path(name).name.lower() == "readme.txt"
            ]
            original_readme = archive.read(readmes[0]) if readmes else None
    except Exception as exc:
        raise RuntimeError(
            f"UCI 下载失败：{exc}。可手动下载 ZIP，把 hour.csv 放到 {path.parent}。"
        ) from exc

    # ZIP 中只取指定成员的字节，不解压外部提供的路径。
    path.parent.mkdir(parents=True, exist_ok=True)

    # 先检查必要列，再通过临时文件替换，避免下载或检查失败时留下正式缓存。
    pd.read_csv(io.BytesIO(csv_bytes), nrows=2)[RAW_INPUTS + ["cnt"]]
    temporary = path.with_suffix(".csv.part")
    temporary.write_bytes(csv_bytes)
    temporary.replace(path)

    if original_readme is not None:
        (path.parent / "Readme_original.txt").write_bytes(original_readme)

    # 同时记录 CSV 与压缩包哈希，方便后续核对数据来源和原始字节是否变化。
    save_json(
        {
            "dataset": "Bike Sharing, UCI dataset 275",
            "author": "Hadi Fanaee-T",
            "doi": "10.24432/C5W894",
            "license": "CC BY 4.0",
            "source_page": SOURCE_URL,
            "download_url": DATA_URL,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "modification": "hour.csv 保留下载原始字节；特征在运行时另行构造。",
        },
        path.parent / "source.json",
    )

    return path


def validate_inputs(raw: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """检查输入并返回副本，附加由日期和小时组合出的 timestamp 列。

    训练或带标签评估时设置 require_target=True，额外检查 cnt。
    天气缺失可交给流水线插补；无效日期、非法编码和错误尺度直接报错。
    """
    # 先检查表结构，后续校验就可以明确引用列名，而不必处处处理缺列情况。
    required = RAW_INPUTS + (["cnt"] if require_target else [])
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(
            f"缺少必要列：{', '.join(missing)}。输入示例见 examples/new_hours.csv。"
        )
    if raw.empty:
        raise ValueError("输入没有数据行。")

    frame = raw.copy()

    # 日期只接受本地日历日期；小时由 hr 单独提供，避免重复表达时间。
    dates = pd.to_datetime(frame["dteday"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("dteday 必须是有效的 YYYY-MM-DD 日期。")
    if dates.dt.tz is not None:
        raise ValueError("dteday 使用数据源本地日期，不接受带时区的时间。")

    # errors='raise' 会暴露无法转成数字的内容；天气 NaN 暂时保留以便插补。
    for name in (
        ["hr", "holiday", "weathersit"] + WEATHER + (["cnt"] if require_target else [])
    ):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        observed = frame[name].dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"{name} 含有无穷大等非法值。")

    # 离散编码必须完整且属于允许集合，不能像连续天气特征一样接受缺失。
    for name, allowed in {
        "hr": range(24),
        "holiday": [0, 1],
        "weathersit": [1, 2, 3, 4],
    }.items():
        if not frame[name].isin(allowed).all():
            raise ValueError(f"{name} 存在缺失或非法编码。")

    for name in WEATHER:
        values = frame[name].dropna()
        if not values.between(0, 1).all():
            raise ValueError(
                f"{name} 应沿用 hour.csv 的 0～1 归一化尺度；不能直接填摄氏温度或百分数。"
            )

    if require_target:
        if (
            frame["cnt"].isna().any()
            or not frame["cnt"].ge(0).all()
            or not frame["cnt"].mod(1).eq(0).all()
        ):
            raise ValueError("cnt 必须是非负整数，训练和评估标签不能缺失。")

    # 一行代表全系统的一个小时；同一时间出现多行会破坏切分和日曲线透视。
    frame["dteday"] = dates.dt.strftime("%Y-%m-%d")
    frame["timestamp"] = dates + pd.to_timedelta(frame["hr"], unit="h")
    if frame["timestamp"].duplicated().any():
        raise ValueError(
            "检测到重复小时；本项目每行表示全系统一个小时，不能混入站点级重复记录。"
        )

    return frame


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """只构造预测时可获取的条件特征；即使传入真实租赁量，也不会进入 X。"""
    frame = validate_inputs(raw)
    ts = frame["timestamp"].dt

    # 保留天气原尺度，插补和缩放留给只在训练集上拟合的预处理流水线。
    result = frame[WEATHER].astype(float).copy()
    result["year_index"] = ts.year - 2011

    # 正弦、余弦共同表达小时周期，让 23 点与 0 点在特征空间中相邻。
    result["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)

    # 日历特征统一从日期推导，避免训练 CSV 与新输入提供不同口径的 weekday。
    result["hour"] = ts.hour
    result["month"] = ts.month
    result["weekday"] = ts.dayofweek  # 周一=0，与原始 weekday 的编码区分。
    result["holiday"] = frame["holiday"].astype(int)
    result["workingday"] = ((ts.dayofweek < 5) & (frame["holiday"] == 0)).astype(int)
    result["weathersit"] = frame["weathersit"].astype(int)

    # 显式选择并排列特征，防止原表中的目标或额外列混入模型输入。
    return result[FEATURES]


@dataclass
class Partition:
    """一个时间段的数据：raw 用于追溯，X 用于建模，y 是实际小时租赁量。"""

    raw: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series


@dataclass
class Dataset:
    """完整数据及四段切分；需求档位界线只由训练集的标签分位数确定。"""

    raw: pd.DataFrame
    parts: dict[str, Partition]
    low_cutoff: float
    high_cutoff: float


def temporal_split(raw: pd.DataFrame) -> Dataset:
    """固定四段和三段 24 小时间隔，不按目标值筛选或随机拆分未来记录。"""
    # 先按时间排序，再依次分为训练集、验证集、校准集、测试集。
    frame = (
        validate_inputs(raw, require_target=True)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    first = pd.Timestamp("2012-06-01")
    second = pd.Timestamp("2012-08-01")
    third = pd.Timestamp("2012-10-01")
    gap = pd.Timedelta(hours=24)
    ts = frame["timestamp"]

    # 每个新阶段开始前留出 24 小时空档，降低相邻小时跨边界造成的依赖。
    masks = {
        "train": ts < first - gap,
        "validation": (ts >= first) & (ts < second - gap),
        "calibration": (ts >= second) & (ts < third - gap),
        "test": ts >= third,
    }

    parts = {}
    for name, mask in masks.items():
        subset = frame.loc[mask].reset_index(drop=True)
        if len(subset) < 100:
            raise ValueError(
                f"{name} 只有 {len(subset)} 行。本教学项目要求完整的 2011～2012 年 hour.csv。"
            )
        parts[name] = Partition(subset, engineer_features(subset), subset["cnt"].copy())

    # 后续各段沿用训练期界线，不能用未来需求重新定义“低需求”和“高峰”。
    y_train = parts["train"].y
    return Dataset(
        frame, parts, float(y_train.quantile(0.33)), float(y_train.quantile(0.75))
    )


def make_preprocessor(
    scaling: str = "standard", polynomial: bool = False
) -> ColumnTransformer:
    """按列类型组装预处理；返回未拟合的转换器，由训练或交叉验证负责 fit。"""
    # 数值列先补中位数，可选生成二次项，再缩放到适合模型的尺度。
    scaler = StandardScaler() if scaling == "standard" else MinMaxScaler()
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if polynomial:
        numeric_steps.append(
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
        )
    numeric_steps.append(("scale", scaler))

    # 类别列先补众数再独热编码；预测中未见过的类别不会导致转换失败。
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # 只保留明确列出的特征，输出稠密矩阵以兼容本项目中的不同估计器。
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC),
            ("categorical", categorical, CATEGORICAL),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def make_model(
    estimator, scaling: str = "standard", polynomial: bool = False
) -> Pipeline:
    """把预处理、常量列筛除和估计器绑定，保证训练与预测复用整条流水线。"""
    # 交叉验证会在每个训练折内重新 fit 整条流水线，避免提前学习验证折分布。
    return Pipeline(
        [
            ("preprocess", make_preprocessor(scaling, polynomial)),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("model", estimator),
        ]
    )


class CalendarBaseline(RegressorMixin, BaseEstimator):
    """强于全局均值的业务基线：训练集同一工作日类型、同一小时的历史平均量。"""

    def fit(self, X, y):
        """学习 (hour, workingday) 分组均值，以及未见组合的全局回退值。"""
        frame = X[["hour", "workingday"]].copy()
        frame["target"] = np.asarray(y)
        self.means_ = frame.groupby(["hour", "workingday"])["target"].mean().to_dict()
        self.global_mean_ = float(np.mean(y))

        # 遵循 sklearn 的拟合属性约定，便于放入统一的模型比较流程。
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        """逐行查找历史均值；训练时未出现的组合使用全局均值。"""
        return np.array(
            [
                self.means_.get(tuple(row), self.global_mean_)
                for row in X[["hour", "workingday"]].to_numpy()
            ]
        )


def predict_demand(model, X) -> np.ndarray:
    """统一回归输出为非负数组，评价时与最终预测接口采用同样的截断规则。"""
    return np.maximum(0.0, np.asarray(model.predict(X), dtype=float))


def regression_metrics(y, prediction) -> dict:
    """计算原始租赁量单位下的 MAE、RMSE，以及无量纲的 R²。"""
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
    }


def binary_metrics(y, probabilities, threshold: float = 0.5) -> dict:
    """按给定阈值计算分类指标和教学代价，同时保留不依赖阈值的排序指标。"""
    predicted = np.asarray(probabilities) >= threshold

    # 固定标签顺序后，即使某一类未出现，也可得到完整的四格混淆矩阵。
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2

    # FN 是漏报高峰，FP 是误报高峰；本例假设漏报代价是误报的 5 倍。
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)) if has_both else None,
        "average_precision": (
            float(average_precision_score(y, probabilities)) if has_both else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost": float(FN_COST * fn + FP_COST * fp),
        "cost_per_hour": float((FN_COST * fn + FP_COST * fp) / len(y)),
    }


def choose_threshold(y, probabilities) -> tuple[float, pd.DataFrame]:
    """仅在校准集选择动作阈值，测试集只用于最后计算代价。"""
    table = pd.DataFrame(
        [binary_metrics(y, probabilities, t) for t in np.linspace(0.0, 1.0, 101)]
    )

    # 先选总代价最低者；并列时依次偏向误报少、阈值高的方案，保证选择可复现。
    selected = table.sort_values(
        ["cost", "fp", "threshold"], ascending=[True, True, False]
    ).iloc[0]
    return float(selected["threshold"]), table


def conformal_radius(y, prediction, alpha: float = ALPHA) -> float:
    """分割保形预测的有限样本顺序统计量；时序漂移下覆盖率需实测。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 0 和 1 之间。")

    # 用独立校准集的绝对残差估计区间半径，不能用训练误差替代。
    residuals = np.abs(np.asarray(y, dtype=float) - np.asarray(prediction, dtype=float))
    if residuals.ndim != 1 or not np.isfinite(residuals).all():
        raise ValueError("校准残差必须是有限的一维数值。")

    # 第 ceil((n+1)*(1-alpha)) 小的残差包含有限样本修正，不能直接取普通分位数。
    rank = math.ceil((len(residuals) + 1) * (1 - alpha))
    if rank > len(residuals) or rank < 1:
        raise ValueError("校准样本不足，无法计算指定覆盖率的有限区间。")

    # partition 只定位所需顺序统计量，无须对全部残差完整排序。
    return float(np.partition(residuals, rank - 1)[rank - 1])


def demand_bands(y, low: float, high: float) -> np.ndarray:
    """按固定界线编码：0 为 y < low，1 为 low <= y < high，2 为 y >= high。"""
    return np.digitize(np.asarray(y), [low, high]).astype(int)


@dataclass
class Context:
    """单次运行共享的数据、输出目录和模式，供各章节接收同一组上下文。"""

    dataset: Dataset
    output: Path
    quick: bool = False

    @property
    def figures(self) -> Path:
        return self.output / "figures"

    @property
    def models(self) -> Path:
        return self.output / "models"


def parser_for(description: str) -> argparse.ArgumentParser:
    """生成训练章节共用的命令行参数，保证单章与总入口的使用方式一致。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-path", type=Path, default=DEFAULT_DATA, help="完整 UCI hour.csv 路径"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="结果目录，默认脚本旁 outputs；快速模式用 outputs_quick",
    )
    parser.add_argument(
        "--offline", action="store_true", help="只读取本地数据，不联网下载"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="缩小搜索和迭代规模；保留完整数据与四段时间切分",
    )
    return parser


def make_context(args) -> Context:
    """根据命令行参数准备数据切分和输出目录，供后续章节直接使用。"""
    configure_output()
    path = ensure_data(args.data_path, args.offline)
    dataset = temporal_split(pd.read_csv(path))

    # 快速模式单独保存结果，便于与完整模式的模型、图表和报告分别查看。
    output = (
        args.output_dir or ROOT / ("outputs_quick" if args.quick else "outputs")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    return Context(dataset, output, args.quick)


def stage_cli(run, description: str) -> None:
    """单章脚本的统一入口：解析参数、执行 run，再打印可序列化的摘要。"""
    args = parser_for(description).parse_args()
    context = make_context(args)

    result = run(context)

    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_value))
    print(f"结果保存在：{context.output}")
