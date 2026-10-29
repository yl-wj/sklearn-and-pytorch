# Matplotlib 学习笔记

matplotlib 是 Python 最常用的数据可视化库。本目录下的 notebook 按主题组织，每一篇都包含**讲解**和**可以直接运行的代码演示**。

## 文件说明

| 文件 | 主要内容 |
| --- | --- |
| `01_快速入门.ipynb` | matplotlib 是什么、安装与导入、第一张图、Figure 与 Axes、两种绘图风格 |
| `02_常用图表类型.ipynb` | 折线图、散点图、柱状图/条形图、直方图、饼图、箱线图 |
| `03_图形美化与中文显示.ipynb` | 中文乱码与负号问题、颜色、线型、标记、标题、图例、刻度、注释、网格 |
| `04_子图与布局.ipynb` | 网格子图、共享坐标轴、subplot_mosaic、suptitle、twinx 双 y 轴 |
| `05_保存图片与全局配置.ipynb` | figsize/dpi、savefig 保存图片、rcParams 全局配置、样式表、综合练习 |

建议按 `01` → `05` 的顺序学习。

## 运行前准备

notebook 里的代码在 `Python 3 + matplotlib 3.9` 下验证过。运行前先确认当前解释器装了 matplotlib：

```bash
python -c "import matplotlib; print(matplotlib.__version__)"
```

没有安装的话，在"运行 notebook 的那个环境"里执行：

```bash
pip install matplotlib
# 或者
conda install matplotlib
```

> 小提示：如果图中中文显示成方块，在绘图代码开头加两行即可（详见 03）：
>
> ```python
> plt.rcParams['font.sans-serif'] = ['SimHei']
> plt.rcParams['axes.unicode_minus'] = False
> ```

## 常用 API 速查

| 需求 | 代码 |
| --- | --- |
| 创建画布和坐标系 | `fig, ax = plt.subplots()` |
| 折线图 / 散点图 | `ax.plot(x, y)` / `ax.scatter(x, y)` |
| 柱状图 / 条形图 | `ax.bar(x, height)` / `ax.barh(y, width)` |
| 直方图 / 饼图 / 箱线图 | `ax.hist(data)` / `ax.pie(data)` / `ax.boxplot(data)` |
| 标题、坐标轴标签 | `ax.set_title()` / `ax.set_xlabel()` / `ax.set_ylabel()` |
| 图例（先给 label=） | `ax.legend()` |
| 坐标范围 / 刻度 | `ax.set_xlim()` / `ax.set_xticks()` |
| 网格 / 注释 | `ax.grid(True)` / `ax.annotate()` |
| 多个子图 | `fig, axes = plt.subplots(2, 2)` |
| 保存图片 | `fig.savefig('a.png', dpi=150, bbox_inches='tight')` |

## 学习建议

1. 每个 notebook 从上往下依次运行，先读 markdown 讲解，再运行代码；
2. 把示例数据换成你自己的数据——改着玩是学得最快的方式；
3. 遇到不认识的参数：在 PyCharm 里选中函数按 `Ctrl+Q` 看文档，或在 cell 里执行 `help(plt.plot)`。
