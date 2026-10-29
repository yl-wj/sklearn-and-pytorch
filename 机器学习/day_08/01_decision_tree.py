"""决策树：用葡萄酒化学指标识别品种；只在验证集比较深度，测试集最后评价。"""
from _common import (
    SEED, classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split,
)
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.tree import DecisionTreeClassifier, plot_tree


def run(output):
    # 自带的真实小型数据；178 条样本、13 项化学指标、3 类品种，无需联网。
    wine = load_wine(as_frame=True)
    split = three_way_split(wine.data, wine.target)
    depths = [1, 2, 3, 4, 6, None]
    models, rows = {}, []
    for depth in depths:
        name = "unlimited" if depth is None else str(depth)
        # criterion='gini': Gini=1-sum(p_k²)。训练切分尽量降低叶节点不纯度。
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=2, random_state=SEED)
        model.fit(split.X_train, split.y_train)
        models[name] = model
        rows.append({"max_depth": name,
                     "train_accuracy": model.score(split.X_train, split.y_train),
                     "valid_accuracy": model.score(split.X_valid, split.y_valid),
                     "valid_macro_f1": classification_metrics(split.y_valid, model.predict(split.X_valid))["macro_f1"],
                     "leaves": model.get_n_leaves()})
    table = pd.DataFrame(rows)
    # 相同分数时优先较少叶子。没有用测试集挑深度。
    choice = table.sort_values(["valid_macro_f1", "leaves"], ascending=[False, True]).iloc[0]
    winner = models[choice.max_depth]
    prediction = winner.predict(split.X_test)
    save_csv(table, output / "depth_validation.csv")
    save_csv(pd.DataFrame({"actual": split.y_test, "predicted": prediction}), output / "test_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    positions = np.arange(len(table))
    axes[0].plot(positions, table.train_accuracy, "o-", label="训练准确率")
    axes[0].plot(positions, table.valid_accuracy, "o-", label="验证准确率")
    axes[0].set_xticks(positions, table.max_depth)
    axes[0].set(title="树变深后，训练与验证表现是否同步？", xlabel="最大深度", ylabel="准确率", ylim=(0.3, 1.05))
    axes[0].legend()
    plot_tree(winner, feature_names=wine.feature_names, class_names=wine.target_names,
              max_depth=2, filled=True, rounded=True, fontsize=7, ax=axes[1])
    axes[1].set_title("选中树的前三层规则（更深分支省略）")
    ConfusionMatrixDisplay.from_predictions(split.y_test, prediction, labels=[0, 1, 2],
        display_labels=wine.target_names, cmap="Blues", colorbar=False, ax=axes[2])
    axes[2].set(title="最终测试集", xlabel="预测品种", ylabel="真实品种")
    save_figure(fig, output / "decision_tree.png")
    return {"lesson": "决策树", "data": "sklearn 自带 Wine，真实小型分类数据",
            "selected_max_depth": choice.max_depth, "test": classification_metrics(split.y_test, prediction),
            "report": classification_report(split.y_test, prediction, target_names=wine.target_names,
                                              output_dict=True, zero_division=0)}


if __name__ == "__main__":
    lesson_cli(run, "01_decision_tree", "决策树：品种识别、树深对照与规则可视化")
