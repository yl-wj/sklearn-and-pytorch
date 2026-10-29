# 综合实战：共享单车小时需求估算与运营预警

运营人员需要回答三个问题：接下来某小时大概有多少次租赁？是否值得提前加强高峰保障？历史上有哪些不同的日需求模式？本项目把目录中分散的算法组合成一个可以从原始数据运行到运营建议的案例。

数据采用 [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) 的 `hour.csv`：Capital Bikeshare 在 2011～2012 年的 **17,379 条小时记录**，附带天气与日历条件。原始 CSV、原说明、来源和 SHA256 已缓存到 `data/`，可以离线运行。数据作者 Hadi Fanaee-T，数据 DOI 为 `10.24432/C5W894`，UCI 标注许可为 CC BY 4.0。

## 先运行

以下命令在仓库根目录 `D:\Python-Project\numpy-pandas` 的 PowerShell 中执行。本机项目已具备 `numpy-pandas` 环境：

```powershell
conda activate numpy-pandas
python .\机器学习\综合实战_共享单车运营\run_all.py --offline
```

也可以直接指定本机解释器，避免误用缺少 scikit-learn 的系统 Python：

```powershell
& 'D:\conda\envs\numpy-pandas\python.exe' .\机器学习\综合实战_共享单车运营\run_all.py --offline
```

新环境需要 Python 3.10 或以上，先安装依赖再运行：

```powershell
python -m pip install -r .\机器学习\综合实战_共享单车运营\requirements.txt
python .\机器学习\综合实战_共享单车运营\run_all.py --offline
```

如果希望先快速看全流程：

```powershell
python .\机器学习\综合实战_共享单车运营\run_all.py --quick --offline
```

快速模式缩小树数量、搜索范围和扩展算法实验规模，**不缩小主项目数据、不改变时间边界**。结果写入 `outputs_quick/`，完整模式写入 `outputs/`；两个目录各有自己的模型和报告。所有图表自动保存，脚本不会被图形窗口阻塞。

## 阅读顺序

1. [原课程与实战映射](docs/01_原课程与实战映射.md)：逐项说明 `day_01`～`day_07` 在项目中的用途。
2. [项目业务与完整流程](docs/02_项目业务与完整流程.md)：问题定义、数据字典、时间边界、评价方式和运营使用方法。
3. [常见新内容与代码](docs/03_常见新内容与代码.md)：原理、适用场景、关键参数、代码和容易犯的错误。
4. [实验与结果阅读指南](docs/04_实验与结果阅读指南.md)：应该打开哪些结果文件、怎样判断算法是否有价值。
5. 运行后看 [本次完整运行报告](outputs/本次运行报告.md)，或 [快速模式报告](outputs_quick/本次运行报告.md)。报告来自实际计算，不把某个算法预设成赢家。

## 代码结构

| 文件 | 负责什么 | 单独运行 |
| --- | --- | --- |
| `prepare_data.py` | 获取原始数据、检查 SHA256、显示时间边界 | `python prepare_data.py --offline` |
| `common.py` | 输入检查、特征构造、四段切分、流水线、度量和校准函数 | 供其他章节导入 |
| `explore.py` | 训练集分布、相关分析、低方差筛选 | `python explore.py --offline` |
| `gradient_descent.py` | 手写 BGD/SGD/Mini-batch 与最小二乘对照 | `python gradient_descent.py --offline` |
| `regression.py` | 12 种回归方案、时序网格搜索、区间、置换重要性 | `python regression.py --offline` |
| `classification.py` | 7 种二分类方案、3 种多分类、代价阈值 | `python classification.py --offline` |
| `segmentation.py` | PCA、选择 K、整日需求曲线聚类 | `python segmentation.py --offline` |
| `extra_algorithms.py` | SVM、朴素贝叶斯、MLP、IsolationForest、DBSCAN | `python extra_algorithms.py --offline` |
| `predict.py` | 加载完整流水线，对新小时输入进行批量估算和预警 | 见下面示例 |
| `monitor.py` | 冻结分布下的 PSI、缺失/未知类别、延迟标签误差 | 见下面示例 |
| `run_all.py` | 顺序执行各章，生成完整报告、元数据和示例结果 | `python run_all.py --offline` |
| `test_workflow.py` | 检查泄漏、时间边界、校准、输入和模型保存一致性 | `python test_workflow.py` |

“单独运行”列的命令需要先进入本项目目录：

```powershell
cd .\机器学习\综合实战_共享单车运营
```

训练章节均支持 `--quick`、`--offline`、`--data-path` 和 `--output-dir`。路径基于脚本目录解析默认值，可以从其他工作目录启动。`--data-path` 要求原始完整小时数据的结构和年份；不是任意 CSV 的通用自动建模工具。

## 用新输入生成运营建议

在本项目目录内、完成完整训练后执行：

```powershell
python predict.py --input examples/new_hours.csv --capacity 300
python monitor.py --input outputs/test_hours_with_actuals.csv
python test_workflow.py
```

第一条写入 `outputs/new_hour_predictions.csv`。其中 `--capacity 300` 是一个**示例的小时服务能力**，单位为“可保障的租赁次数/小时”。租赁次数包含同一辆车多次周转，服务差额不能当作要调运的自行车数量。第二条用测试批次演示监控，结果写入 `outputs/monitoring/`，不会更新模型或重新选择阈值。

`common` 对应本目录的 `common.py`。测试入口会根据自身文件位置补充模块搜索路径，也支持 PyCharm 的 unittest 加载方式。在仓库根目录还可以执行：

```powershell
python -m unittest 机器学习.综合实战_共享单车运营.test_workflow -v
```

快速模式训练后，预测和监控请显式使用相应目录：

```powershell
python predict.py --models-dir outputs_quick/models --output outputs_quick/new_predictions_cli.csv
python monitor.py --input outputs_quick/test_hours_with_actuals.csv --models-dir outputs_quick/models --reference outputs_quick/monitor_reference.json --output-dir outputs_quick/monitoring
```

## 这个案例可以解决到哪一步

可以用天气、日期和小时估算全系统小时租赁量，识别高峰，复盘日型，并检查新批次是否偏离训练数据。回测使用观测天气；实际提前估算需要接入当时可获得的天气预报，重新检验误差。输入示例沿用历史时期，仅演示接口格式。

数据没有站点库存、归还量、车辆周转和运输路线，不能输出站点调运优化方案。历史租赁量也可能受供给限制；不能等同全部潜在出行需求。用于今天的城市，需要重新采集数据和验证，不能直接沿用 2011～2012 年训练结果。

模型、评分、CSV、PNG、运行状态和包版本均保存在本项目下。使用 `joblib` 保存的是预处理与模型的整体；加载自己训练的文件，并保持训练和预测环境版本一致。实测环境记录在 `outputs/run_metadata.json`，便于复现。
