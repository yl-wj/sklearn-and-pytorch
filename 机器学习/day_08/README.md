# day_08：常见机器学习算法与实务补课

承接 day_07 的 K-Means，本目录把新增算法拆成可以逐课阅读、独立运行的课程。每课都有中文讲解、完整 `.py` 代码、图表与 CSV/JSON 实验结果，**不需要先训练综合项目，不需要联网下载数据**。

建议先学第 01～03 课的表格模型，再学第 04～08 课，最后用第 09～10 课把评价、解释和使用流程补完整。

## 课程目录

| 课次 | 讲解 | 完整代码 | 案例与主要输出 |
| --- | --- | --- | --- |
| 01 | [决策树](notes/01_决策树.md) | [01_decision_tree.py](01_decision_tree.py) | Wine 品种识别、树深对照、规则图与混淆矩阵 |
| 02 | [随机森林](notes/02_随机森林.md) | [02_random_forest.py](02_random_forest.py) | 单树/森林比较、袋外分数、两种特征重要性 |
| 03 | [Boosting](notes/03_Boosting.md) | [03_boosting.py](03_boosting.py) | 模拟建筑能耗、AdaBoost/GBDT/直方图提升、逐轮误差 |
| 04 | [SVM](notes/04_SVM.md) | [04_svm.py](04_svm.py) | 模拟双月分类、线性/RBF 边界、C/gamma 的影响 |
| 05 | [朴素贝叶斯](notes/05_朴素贝叶斯.md) | [05_naive_bayes.py](05_naive_bayes.py) | GaussianNB 数值分类、MultinomialNB 中文短信流程 |
| 06 | [多层感知机 MLP](notes/06_MLP.md) | [06_mlp.py](06_mlp.py) | 自带手写数字、感知机/MLP 比较、损失曲线与早停 |
| 07 | [DBSCAN](notes/07_DBSCAN.md) | [07_dbscan.py](07_dbscan.py) | 双月密度聚类、K-Means 对照、eps/噪声比例 |
| 08 | [异常检测](notes/08_异常检测.md) | [08_anomaly_detection.py](08_anomaly_detection.py) | 模拟温度/振动/电流、IsolationForest 复核与模拟标签评估 |
| 09 | [模型评价与防泄漏](notes/09_模型评价与防泄漏.md) | [09_model_evaluation.py](09_model_evaluation.py) | Pipeline+CV、置换重要性、保存/加载、时间窗口图 |
| 10 | [预测区间、阈值与监控](notes/10_预测区间阈值与监控.md) | [10_uncertainty_and_monitoring.py](10_uncertainty_and_monitoring.py) | 独立校准、预测区间、代价告警、固定分箱 PSI |

## 怎么运行

在仓库根目录 `D:\Python-Project\numpy-pandas` 的 PowerShell 中，使用项目的 `numpy-pandas` 环境：

```powershell
conda activate numpy-pandas
python .\机器学习\day_08\run_all.py
```

也可以直接使用本机解释器：

```powershell
& 'D:\conda\envs\numpy-pandas\python.exe' .\机器学习\day_08\run_all.py
```

单独学习某课，可以直接在 PyCharm 运行对应 `.py`，或执行：

```powershell
python .\机器学习\day_08\04_svm.py
```

选择几课运行，并把结果放到单独目录：

```powershell
python .\机器学习\day_08\run_all.py --lessons 1 4 8 --output-dir .\机器学习\day_08\results_selected
```

检查切分、校准顺序统计量、阈值和漂移分箱：

```powershell
python .\机器学习\day_08\test_learning_contracts.py
```

所有结果默认写入本目录 `results/课次英文名/`，与启动工作目录无关。图表自动保存，不弹窗阻塞；在 PyCharm 或图片查看器打开 PNG 即可。每个脚本也支持 `--output-dir`。

新环境使用 Python 3.10 或以上，在该环境安装 `requirements.txt`。当前实测包版本和源码哈希见 `results/run_metadata.json`，不需要额外安装 XGBoost、LightGBM 或深度学习框架。

## 数据分别是什么

| 数据 | 来源与用途 | 应该怎样理解结果 |
| --- | --- | --- |
| Wine | scikit-learn 自带真实小型分类数据，178 个样本、13 项指标、3 类品种 | 测试部分只有 36 行；单次满分也不足以给算法排普遍名次 |
| Digits | scikit-learn 自带 1,797 个 8×8 手写数字样本 | 与 day_06 外部 CSV 的 28×28 图片区分，接口可以完全离线学习 |
| 双月、建筑能耗、传感量 | 固定种子生成的模拟样本 | 用于观察边界、非线性、区间和异常；不是采集自工厂或建筑的实测成绩 |
| 中文短信 | 手工编写、已按空格分词的小演示集 | 展示词频流水线及预测，不把它当成真实短信泛化性能基准 |

独立监督样本通常按训练/验证/测试 60%/20%/20% 切分；只在训练/验证阶段选择模型。第 10 课使用训练/校准/测试，模型配置提前指定。时间型数据的切分另在第 09 课讲解，不把随机切分或随机早停直接搬到时间序列业务。

## 运行结果与实际项目衔接

完整运行后阅读 [本次运行结果](results/运行结果.md)。每课至少生成一张图，共 11 张；`metrics.json` 记录所选参数及最终分数，验证表与预测 CSV 支持进一步分析。分数只在相同任务、相同切分中比较。

学完后进入 [共享单车运营综合项目](../综合实战_共享单车运营/README.md)，看这些算法如何用于真实历史小时需求估算、高峰预警和运营复盘。原综合项目的讲解仍位于 [常见新内容与代码](../综合实战_共享单车运营/docs/03_常见新内容与代码.md)，两部分分别承担基础补课和项目应用。
