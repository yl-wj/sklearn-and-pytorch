"""第 3 章：需求回归、时序网格搜索、独立校准区间和模型解释。"""

from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import (
    ALPHA,
    SEED,
    CalendarBaseline,
    Context,
    conformal_radius,
    make_model,
    make_preprocessor,
    plt,
    predict_demand,
    regression_metrics,
    save_csv,
    save_figure,
    save_json,
    stage_cli,
)


def clipped_mae(y, prediction):
    """先把负预测截为 0，再算 MAE，使网格搜索与最终需求预测口径一致。"""
    return mean_absolute_error(y, np.maximum(prediction, 0))


def run(context: Context) -> dict:
    """比较回归方案，冻结验证集赢家，再校准区间并完成一次最终测试。"""
    # 1. 明确四段数据的职责：训练参数、验证选型、校准区间、测试评估。
    parts = context.dataset.parts
    train, validation, calibration, test = [
        parts[n] for n in ["train", "validation", "calibration", "test"]
    ]

    # 快速模式只减小模型和搜索规模，四段数据与时间边界保持一致。
    trees = 50 if context.quick else 120
    iterations = 90 if context.quick else 180

    # 2. 同时准备简单基线、线性方法、邻域方法和树模型，验证复杂模型是否有增益。
    # make_model 将预处理和估计器绑定；两个均值基线直接使用原始特征。
    models = {
        "GlobalMean": DummyRegressor(strategy="mean"),
        "CalendarMean": CalendarBaseline(),
        "Linear": make_model(LinearRegression()),
        "Ridge_CV": make_model(Ridge()),
        "Lasso": make_model(Lasso(alpha=0.08, max_iter=20000, tol=1e-3)),
        "Polynomial_Ridge": make_model(Ridge(alpha=25), polynomial=True),
        # SGD 对目标尺度也敏感；包装器在训练时缩放 y，预测时自动还原单位。
        "SGD": TransformedTargetRegressor(
            regressor=make_model(
                SGDRegressor(
                    max_iter=3000,
                    tol=1e-5,
                    random_state=SEED,
                    eta0=0.01,
                    learning_rate="invscaling",
                )
            ),
            transformer=StandardScaler(),
        ),
        "KNN": make_model(
            KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=1),
            scaling="minmax",
        ),
        # PCA 保留累计 95% 的方差，降维后再交给 Ridge 回归。
        "PCA_Ridge": make_pipeline(
            make_preprocessor(),
            VarianceThreshold(),
            PCA(n_components=0.95, svd_solver="full"),
            Ridge(alpha=10),
        ),
        "DecisionTree": make_model(
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=SEED)
        ),
        "RandomForest": make_model(
            RandomForestRegressor(
                n_estimators=trees,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=1,
                random_state=SEED,
            )
        ),
        # 关闭内部随机验证式早停，参数选择交给外部的时间序列交叉验证。
        "HistGradientBoosting_CV": make_model(
            HistGradientBoostingRegressor(
                max_iter=iterations,
                learning_rate=0.08,
                early_stopping=False,
                random_state=SEED,
            )
        ),
    }

    # 3. 只在训练期内部做扩展窗口交叉验证，训练折始终早于验证折。
    # gap 按行计数；原始小时序列有少量断档，因此 24 行至少隔开 24 小时。
    cv = TimeSeriesSplit(n_splits=2 if context.quick else 3, gap=24)
    grids = {
        "Ridge_CV": {
            "model__alpha": [1.0, 30.0] if context.quick else [0.1, 10.0, 100.0]
        },
        "HistGradientBoosting_CV": {
            "model__max_leaf_nodes": [15, 31],
            "model__l2_regularization": [1.0] if context.quick else [1.0, 10.0],
        },
    }

    fitted, rows, searches = {}, [], {}

    # sklearn 搜索器默认“越大越好”，因此用负 MAE 作为分数。
    scorer = make_scorer(clipped_mae, greater_is_better=False)

    for name, model in models.items():
        print(f"  回归：{name}", flush=True)
        started = perf_counter()

        if name in grids:
            # model__ 前缀指向流水线中的 model 步骤，而非预处理器参数。
            search = GridSearchCV(
                model,
                grids[name],
                cv=cv,
                scoring=scorer,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(train.X, train.y)

            # refit=True 已将最佳参数方案在整个训练集上重新拟合。
            model = search.best_estimator_
            searches[name] = {
                "params": search.best_params_,
                "cv_mae": -float(search.best_score_),
            }
            cv_table = pd.DataFrame(search.cv_results_)
            save_csv(
                cv_table[
                    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
                ],
                context.output / f"regression_cv_{name}.csv",
            )
        else:
            model.fit(train.X, train.y)

        # 独立验证集用于比较模型族，训练 MAE 则帮助识别过拟合迹象。
        fitted[name] = model
        val_prediction = predict_demand(model, validation.X)
        rows.append(
            {
                "model": name,
                **regression_metrics(validation.y, val_prediction),
                "train_mae": clipped_mae(train.y, predict_demand(model, train.X)),
                "fit_seconds": perf_counter() - started,
            }
        )

    # 4. 按验证 MAE 选择唯一赢家；同分时按名称排序，使结果顺序稳定。
    comparison = pd.DataFrame(rows).sort_values(["mae", "model"]).reset_index(drop=True)
    save_csv(comparison, context.output / "regression_validation.csv")
    winner_name = str(comparison.iloc[0]["model"])
    winner = fitted[winner_name]

    # 从此冻结模型。校准集不用于重训，测试集不用于改模型、调参数或设区间。
    cal_prediction = predict_demand(winner, calibration.X)
    radius = conformal_radius(calibration.y, cal_prediction, ALPHA)

    # 5. 评估最终模型；区间以点预测为中心，下界限制为非负租赁量。
    prediction = predict_demand(winner, test.X)
    lower, upper = np.maximum(0, prediction - radius), prediction + radius

    # dict.fromkeys 去重，防止赢家恰好是某个基线时重复列出同一模型。
    evaluation = []
    for name in dict.fromkeys(["GlobalMean", "CalendarMean", winner_name]):
        evaluation.append(
            {
                "model": name,
                **regression_metrics(test.y, predict_demand(fitted[name], test.X)),
            }
        )
    save_csv(pd.DataFrame(evaluation), context.output / "regression_test.csv")

    predictions = pd.DataFrame(
        {
            "timestamp": test.raw.timestamp,
            "actual": test.y,
            "predicted": prediction,
            "lower": lower,
            "upper": upper,
            "absolute_error": np.abs(test.y - prediction),
        }
    )
    save_csv(predictions, context.output / "regression_predictions.csv")

    # 名义覆盖率是目标，测试覆盖率才是当前时间段实测的覆盖表现。
    metadata = {
        "winner": winner_name,
        "selected_by": "lowest validation MAE",
        "searches": searches,
        "test": regression_metrics(test.y, prediction),
        "test_baselines": evaluation,
        "nominal_coverage": 1 - ALPHA,
        "interval_radius": radius,
        "calibration_rows": len(calibration.y),
        "test_coverage": float(np.mean((test.y >= lower) & (test.y <= upper))),
        "mean_interval_width": float(np.mean(upper - lower)),
        "caveat": "时间序列不保证可交换性；90% 是名义覆盖率，应查看实际测试覆盖率。",
    }
    save_json(metadata, context.output / "regression_summary.json")

    # 保存完整流水线与区间半径，预测脚本无须重新学习预处理或校准参数。
    joblib.dump(
        {"model": winner, "metadata": metadata, "alpha": ALPHA, "radius": radius},
        context.models / "regression.joblib",
        compress=3,
    )

    # 6. 在验证集上逐列打乱原始特征，观察 MAE 增加多少来解释模型依赖。
    # 相关特征可能互相替代，因此单列重要性不等同于因果影响。
    importance = permutation_importance(
        winner,
        validation.X,
        validation.y,
        scoring=scorer,
        n_repeats=2 if context.quick else 4,
        random_state=SEED,
        n_jobs=1,
    )
    importance_table = pd.DataFrame(
        {
            "feature": validation.X.columns,
            "mae_increase": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mae_increase")
    save_csv(importance_table, context.output / "permutation_importance.csv")

    # 7. 汇总模型比较、区间预测、预测偏差和特征重要性。
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    axes[0, 0].barh(
        comparison.model.iloc[::-1], comparison.mae.iloc[::-1], color="#2563eb"
    )
    axes[0, 0].set(title="只在验证集选择回归模型", xlabel="MAE（越小越好）")

    # 仅展示测试期开头 168 条小时记录，避免整段曲线过于密集。
    week = predictions.iloc[:168]
    axes[0, 1].plot(week.timestamp, week.actual, linewidth=1, label="真实")
    axes[0, 1].plot(week.timestamp, week.predicted, linewidth=1, label="估算")
    axes[0, 1].fill_between(
        week.timestamp, week.lower, week.upper, alpha=0.15, label="名义 90% 区间"
    )
    axes[0, 1].set(
        title=f"冻结模型：{winner_name}｜测试期开头一周", ylabel="租赁次数/小时"
    )
    axes[0, 1].tick_params(axis="x", rotation=25)
    axes[0, 1].legend()

    # 虚线 y=x 表示预测完全准确，偏离虚线的距离反映误差大小。
    axes[1, 0].scatter(test.y, prediction, s=8, alpha=0.25, color="#0d9488")
    limit = max(float(test.y.max()), float(prediction.max()))
    axes[1, 0].plot([0, limit], [0, limit], "k--", linewidth=1)
    axes[1, 0].set(
        title="测试集：真实值与估算值", xlabel="真实租赁次数", ylabel="估算租赁次数"
    )

    axes[1, 1].barh(
        importance_table.feature, importance_table.mae_increase, color="#f59e0b"
    )
    axes[1, 1].set(
        title="验证集置换重要性（相关特征可能分摊重要性）",
        xlabel="打乱该特征后 MAE 增加量",
    )

    save_figure(fig, context.figures / "03_regression.png")

    return metadata


if __name__ == "__main__":
    stage_cli(run, "小时租赁需求回归与区间估计")
