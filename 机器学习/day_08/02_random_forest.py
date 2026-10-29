"""随机森林：同一 Wine 任务比较单树与森林，并在验证集做置换重要性。"""
from _common import (
    SEED, classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split,
)
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier


def run(output):
    wine = load_wine(as_frame=True)
    split = three_way_split(wine.data, wine.target)
    models = {"SingleTree": DecisionTreeClassifier(random_state=SEED),
              "RandomForest": RandomForestClassifier(n_estimators=160, max_features="sqrt",
                  min_samples_leaf=2, bootstrap=True, oob_score=True, random_state=SEED, n_jobs=1)}
    rows = []
    for name, model in models.items():
        model.fit(split.X_train, split.y_train)
        rows.append({"model": name, "train_accuracy": model.score(split.X_train, split.y_train),
                     **{f"valid_{key}": value for key, value in classification_metrics(
                         split.y_valid, model.predict(split.X_valid)).items()}})
    table = pd.DataFrame(rows).sort_values("valid_macro_f1", ascending=False, kind="stable")
    selected = str(table.iloc[0].model)
    winner = models[selected]
    prediction = winner.predict(split.X_test)
    forest = models["RandomForest"]
    # 解释森林时只打乱验证集，不基于测试集重要性重新筛选特征。
    importance = permutation_importance(forest, split.X_valid, split.y_valid,
        scoring="f1_macro", n_repeats=8, random_state=SEED, n_jobs=1)
    features = pd.DataFrame({"feature": wine.feature_names,
                            "permutation_f1_decrease": importance.importances_mean,
                            "std": importance.importances_std,
                            "impurity_importance": forest.feature_importances_}).sort_values("permutation_f1_decrease")
    save_csv(table, output / "model_validation.csv")
    save_csv(features, output / "forest_importance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    axes[0].bar(table.model, table.valid_macro_f1, color=["#2563eb", "#0d9488"])
    axes[0].set(title="相同数据切分下的验证宏 F1", ylabel="宏 F1", ylim=(0, 1.05))
    axes[1].barh(features.feature, features.permutation_f1_decrease,
                  xerr=features["std"], color="#f59e0b")
    axes[1].set(title="森林的验证集置换重要性", xlabel="打乱一列后宏 F1 下降量")
    ConfusionMatrixDisplay.from_predictions(split.y_test, prediction, labels=[0, 1, 2],
        display_labels=wine.target_names, cmap="Blues", colorbar=False, ax=axes[2])
    axes[2].set(title=f"验证集选出的 {selected}：测试结果", xlabel="预测", ylabel="真实")
    save_figure(fig, output / "random_forest.png")
    return {"lesson": "随机森林", "selected_by_validation": selected,
            "test": classification_metrics(split.y_test, prediction),
            "forest_oob_accuracy": float(forest.oob_score_),
            "note": "OOB 只利用各棵树没抽到的训练样本；最终测试集仍单独保留。置换重要性不代表因果影响。"}


if __name__ == "__main__":
    lesson_cli(run, "02_random_forest", "随机森林：单树对照、袋外分数与特征重要性")
