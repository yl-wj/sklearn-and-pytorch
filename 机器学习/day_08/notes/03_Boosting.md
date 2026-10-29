# 03 Boosting：逐轮修正模型的不足

完整案例：[03_boosting.py](../03_boosting.py)。输入面积、室外温度、人数、运营时长和楼龄，估算建筑日能耗。数据由明确的非线性公式加噪声生成，**不是实测建筑数据或能耗标准**。

## 与随机森林怎样联系

随机森林主要把不同树的判断平均；Boosting 按轮次增加弱模型，每一轮根据当前整体模型的不足调整后续学习。[官方 Boosting 说明](https://scikit-learn.org/stable/modules/ensemble.html)

| 本课模型 | 如何改进下一轮 | 主要认识 |
| --- | --- | --- |
| AdaBoostRegressor | 根据当前预测错误调整样本权重，并组合后续弱学习器 | 错误较大的样本会更受关注 |
| GradientBoostingRegressor | 拟合当前损失对模型输出的负梯度方向 | 平方损失下可理解为逐轮修正残差 |
| HistGradientBoostingRegressor | 使用直方图分箱等实现提升树训练 | 不直接把所有连续值都逐个作为候选切分 |

不要把所有 Boosting 的更新都概括为“给错分类的样本加权”；那是对 AdaBoost 思路的一种介绍，不是所有提升方法的共同具体实现。

## 本课实际步骤

`make_energy_data` 保留了温度的冷/热非线性及面积×运营时长交互。Ridge 是线性基线，单树是对照，再比较三个提升模型。

所有模型只用训练部分拟合，验证 MAE 选择最终方案。GBDT 的 `staged_predict` 逐轮输出估算值，因此可以保存 `gbdt_staged_validation.csv`，观察树数量增加时训练与验证误差如何变化。测试集只评价选中模型。

## 三组关键参数

- `learning_rate` 与 `n_estimators/max_iter`：每轮改多少、共改多少轮，需要配合考虑。
- `max_depth/max_leaf_nodes`：限制每个弱学习器的复杂度，不是越大越好。
- `min_samples_leaf/l2_regularization`：控制过细规则和复杂度；具体可用参数随类而不同。

本例关闭 HGB 内部早停，用事先规定的轮数及外部验证比较。独立模拟样本使用随机切分；真实共享单车小时数据需要时间验证。

## 练习与下一步

把 GBDT 学习率改小，并相应增加轮数，比较逐轮曲线。关注验证 MAE，不靠更低训练误差判断成功。

XGBoost、LightGBM、CatBoost 是常见表格建模工具；本课先用已安装的 sklearn 内置实现理解提升思路。综合项目的 `HistGradientBoosting_CV` 展示进一步的时序搜索和真实历史数据应用。
