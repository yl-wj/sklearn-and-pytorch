"""Boosting：在明确标注的模拟建筑能耗数据上比较 AdaBoost、GBDT 与直方图提升。"""
from _common import (
    SEED, lesson_cli, make_energy_data, plt, regression_metrics, save_csv, save_figure, three_way_split,
)
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def run(output):
    X, y = make_energy_data()
    split = three_way_split(X, y, classification=False)
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "SingleTree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=SEED),
        "AdaBoost": AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3),
                                     n_estimators=120, learning_rate=0.08, random_state=SEED),
        "GBDT": GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                           learning_rate=0.07, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15,
            learning_rate=0.08, l2_regularization=2, early_stopping=False, random_state=SEED),
    }
    rows = []
    for name, model in models.items():
        model.fit(split.X_train, split.y_train)
        rows.append({"model": name, "train_mae": regression_metrics(
            split.y_train, model.predict(split.X_train))["mae"],
            **{f"valid_{key}": value for key, value in regression_metrics(
                split.y_valid, model.predict(split.X_valid)).items()}})
    table = pd.DataFrame(rows).sort_values(["valid_mae", "model"])
    selected = str(table.iloc[0].model)
    winner = models[selected]
    prediction = winner.predict(split.X_test)
    # GBDT 每增加一棵树的训练/验证损失，展示轮数与泛化之间的关系。
    stage_rows = []
    for stage, (train_pred, valid_pred) in enumerate(zip(
        models["GBDT"].staged_predict(split.X_train), models["GBDT"].staged_predict(split.X_valid)), start=1):
        stage_rows.append({"round": stage, "train_mae": regression_metrics(split.y_train, train_pred)["mae"],
                           "valid_mae": regression_metrics(split.y_valid, valid_pred)["mae"]})
    stages = pd.DataFrame(stage_rows)
    save_csv(table, output / "model_validation.csv")
    save_csv(stages, output / "gbdt_staged_validation.csv")
    save_csv(pd.DataFrame({"actual_kwh": split.y_test, "predicted_kwh": prediction}), output / "test_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    axes[0].barh(table.model.iloc[::-1], table.valid_mae.iloc[::-1], color="#2563eb")
    axes[0].set(title="模拟建筑日能耗：验证误差", xlabel="MAE（示例 kWh/日）")
    axes[1].plot(stages["round"], stages.train_mae, label="训练")
    axes[1].plot(stages["round"], stages.valid_mae, label="验证")
    axes[1].set(title="GBDT 逐轮修正损失", xlabel="树的数量", ylabel="MAE")
    axes[1].legend()
    axes[2].scatter(split.y_test, prediction, s=13, alpha=0.5, color="#0d9488")
    limit = max(float(np.max(split.y_test)), float(np.max(prediction)))
    axes[2].plot([0, limit], [0, limit], "k--", linewidth=1)
    axes[2].set(title=f"冻结 {selected} 后的测试表现", xlabel="真实模拟能耗", ylabel="估算能耗")
    save_figure(fig, output / "boosting.png")
    return {"lesson": "Boosting", "data": "可控生成的建筑日能耗，非真实采集数据",
            "selected_by_validation": selected, "test": regression_metrics(split.y_test, prediction),
            "note": "本例样本独立，采用随机切分。真实小时序列需按时间验证，不能照搬该切分。"}


if __name__ == "__main__":
    lesson_cli(run, "03_boosting", "Boosting：AdaBoost、GBDT、HistGradientBoosting 的回归对照")
