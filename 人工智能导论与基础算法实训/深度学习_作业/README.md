# PyTorch 深度学习作业

本目录的实验统一使用 PyTorch 和 torchvision，自动选择 CUDA GPU 或 CPU。
两份 Notebook 保留原文件名，正文和代码已改为 PyTorch，便于继续使用原来的链接。

## 环境准备

建议使用 Python 3.10 或以上。在本目录打开终端，使用运行实验的同一个 Python 环境安装依赖：

```powershell
python -m pip install -r requirements.txt
```

在 PyCharm/Jupyter 中选择该环境作为 Notebook 内核，再按顺序运行所有单元格。
首次运行需要联网下载数据；后续运行复用 `data/` 下的缓存。数据和模型目录已加入忽略规则。
Notebook 和手写数字实验的 DataLoader 默认使用 `num_workers=0`，适合 Windows。
猫狗脚本直接按批次索引缓存张量，避免逐图转换和 Windows 多进程加载的开销。

## 实验入口

| 文件 | 内容 | 默认训练轮数 | 模型保存位置 |
| --- | --- | --- | --- |
| `基于MindSpore的MNIST手写体识别实验.ipynb` | MNIST、LeNet-5、训练曲线、保存和加载、预测可视化 | 3 | `models/mnist_lenet5.pth` |
| `基于MindSpore的花卉识别实验 .ipynb` | 五类花卉、CNN、固定训练/测试划分、保存和加载、预测 | 10 | `models/flower_classification.pth` |
| `hand_write.py` | MNIST 多层感知器 | 1 | `models/hand_write.pth` |
| `cat_dog_classification.py` | 全量 CIFAR-10 轻量 CNN，含猫和狗等类别 | 30 | `models/cifar10_cnn.pth` |

`cat_dog_classification.py` 延续原实验的 CIFAR-10 十分类任务，类别包括飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船和卡车。
花卉实验可修改 `cfg.epoch_size` 增加训练轮数；默认 10 轮便于先检查完整流程。

## 运行脚本

```powershell
python hand_write.py --epochs 3
python hand_write.py --epochs 3 --infer-path data/infer_3.png
python cat_dog_classification.py
python cat_dog_classification.py --epochs 3 --infer-path data/dog.png
```

两个脚本均支持 `--data-dir`、`--model-path`、`--batch-size`、`--learning-rate` 和 `--no-download`，完整参数可通过 `--help` 查看。
脚本的默认数据和模型路径相对于脚本所在目录；Notebook 的相对路径基于内核当前工作目录。
自定义推理图片可通过 `--infer-path` 指定，预处理与对应训练数据保持一致。

## 手写数字实验的图片展示

直接运行 `python hand_write.py`，训练结束后默认展示三组图片，并保存到 `models/hand_write_figures/`：

- `training_samples.png`：最多 16 张训练图片及真实标签。
- `training_curves.png`：训练集和测试集的损失、准确率曲线；默认单轮训练也显示数据点。
- `predictions.png`：最多 16 张测试图片的真实标签、预测数字及置信度，绿色表示正确、红色表示错误。

使用 `--infer-path` 时，预测图片展示指定的自定义图片及其预测结果。
图片在训练结束后统一展示，关闭图片窗口后程序退出；PyCharm 也可以在绘图工具窗口中显示它们。
`--no-plot` 仅关闭窗口展示，仍保存全部 PNG，适合终端或无图形界面的环境。
可使用 `--figures-dir` 指定图片保存目录，原来的 `--plot` 参数仍可使用。

```powershell
python hand_write.py --epochs 3
python hand_write.py --no-download --no-plot
python hand_write.py --infer-path data/infer_3.png --figures-dir models/my_figures
```

## 猫狗脚本的全量快速训练

`cat_dog_classification.py` 默认使用全部 50,000 张训练图片和 10,000 张测试图片，保持 CIFAR-10 官方训练/测试划分。
每类分别有 5,000 张训练图片和 1,000 张测试图片；测试集仅用于评估。
默认训练 30 轮、批次大小为 512，随机种子为 42，不设置时间上限。每轮均处理全部图片，包括不足一批的最后一组。

主要优化：

- 图片以 `uint8` 缓存，完整数据约占 176.24 MiB。显存充足时自动缓存到 GPU，否则保留在 CPU 内存；按批次索引，不再逐张执行 PIL 转换或拼接。
- 使用 16/32/64 通道的三层 3×3 步长卷积，移除池化层及卷积偏置，参数由 40,310 减至 33,946。
- CUDA 自动启用混合精度、channels-last 和 cuDNN 算法寻优；支持 BF16 的 GPU 优先使用 BF16，否则使用 FP16 和梯度缩放。CPU 使用 FP32。
- 使用 AdamW、余弦学习率衰减、标签平滑，以及仅作用于训练集的逐图随机裁剪和水平翻转。训练、测试与自定义图片采用相同的 CIFAR-10 标准化。

首次仍需下载完整 CIFAR-10 数据包，默认使用带原始 MD5 校验的数据镜像；缓存完成后可使用 `--no-download`。
模型结构和标准化发生变化，旧版权重需重新训练。预测时使用脚本中的 `BatchImageTransform` 和新版模型。

```powershell
python cat_dog_classification.py --no-download
python cat_dog_classification.py --epochs 60 --batch-size 512
python cat_dog_classification.py --device cpu --cache-device cpu --num-threads 4
python cat_dog_classification.py --cache-device cpu --no-amp
python cat_dog_classification.py --epochs 100 --max-seconds 180
```

本机 PyCharm 项目环境为 `D:\conda\envs\numpy-pandas\python.exe`，已安装支持 CUDA 的 PyTorch。
若终端的 `python` 指向其他环境，可在本目录直接运行：

```powershell
& 'D:\conda\envs\numpy-pandas\python.exe' cat_dog_classification.py --no-download
```

`--max-seconds` 是可选的软时间预算，只在完整训练和测试结束后判断是否开始下一轮，因此至少完成一轮，实际耗时可能超过预算。
`--train-samples` 和 `--test-samples` 默认均为 `0`，表示全部数据；调试时仍可指定正数进行类别均衡抽样。
`--no-augment` 可关闭训练增强，`--no-amp` 可关闭混合精度，`--cache-device cpu` 可关闭显存缓存。

训练结束后保存以下文件；使用 `--model-path` 时，记录和曲线自动使用相同的文件名前缀：

- `models/cifar10_cnn.pth`：最后一轮的模型权重。
- `models/cifar10_cnn.json`：类别顺序、标准化参数、配置、各类样本数、每轮训练指标及全部图片路径。
- `models/cifar10_cnn_training.png`：训练与测试的损失、准确率曲线，同时在下面的图片目录保存一份。

本机 RTX 4070 Laptop 实测：原版全量训练及测试一轮约 2.13 秒；新版预热后约 0.5 秒/轮，首次运行另有 cuDNN 寻优开销。
一次完整 30 轮训练、测试、保存和示例预测耗时约 22.88 秒，最终完整测试集准确率为 74.29%；实际性能和精度随硬件、配置变化。
优化方式参考 [PyTorch 性能调优指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)和[混合精度训练指南](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)。

## 猫狗实验的图片展示

直接运行 `python cat_dog_classification.py`，训练结束后默认统一展示五组图片，并保存到 `models/cifar10_cnn_figures/`：

- `training_samples.png`：十个类别各最多两张训练图片，标注真实类别。
- `training_curves.png`：训练与测试的损失、准确率曲线，单轮训练也显示数据点。
- `predictions.png`：十个类别各最多两张测试图片，标注真实类别、预测类别和置信度；绿色表示正确，红色表示错误。
- `cat_dog_predictions.png`：猫和狗各最多八张测试图片，展示十分类模型对猫狗的识别结果。
- `confusion_matrix.png`：整个所选测试集的十分类混淆矩阵，默认覆盖全部 10,000 张；行是真实类别，列是预测类别，格内数字是图片数。

使用 `--infer-path` 时，`predictions.png` 展示自定义图片及其预测结果，猫狗样本图和混淆矩阵仍使用测试集。
图片直接使用原始 RGB 像素显示。模型重新加载保存的权重后生成预测图片和混淆矩阵。
关闭图片窗口后程序退出；PyCharm 也可以在绘图工具窗口中显示它们。
`--no-plot` 仅关闭窗口展示，仍保存全部 PNG；`--figures-dir` 可指定图片目录。
指定 `--model-path models/example.pth` 时，默认图片目录为 `models/example_figures/`。

```powershell
python cat_dog_classification.py --no-download --no-plot
python cat_dog_classification.py --infer-path data/dog.png
python cat_dog_classification.py --figures-dir models/my_cat_dog_figures
```

模型以 `state_dict` 保存，加载时使用 `map_location` 和 `weights_only=True`。
参考 [PyTorch 训练教程](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)、[MNIST 数据接口](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)和[模型保存与加载教程](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)。
