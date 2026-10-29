# Seaborn 学习笔记

seaborn 是基于 matplotlib 的**统计绘图**库。如果 matplotlib 是"什么图都能画"的地基，seaborn 就是"统计图画得又快又好看"的精装修。本目录下的 notebook 按主题组织，每一篇都包含**讲解**和**可以直接运行的代码演示**。

## 文件说明

| 文件 | 主要内容 |
| --- | --- |
| `01_快速入门.ipynb` | seaborn 是什么、和 matplotlib 的关系、set_theme、数据传递方式、两类函数接口 |
| `02_关系图与分布图.ipynb` | scatterplot、lineplot、histplot、kdeplot、displot、jointplot |
| `03_类别图.ipynb` | countplot、barplot、boxplot、violinplot、stripplot/swarmplot、pointplot |
| `04_分组与多图网络.ipynb` | hue/style/size、col/row 分面、relplot/catplot、pairplot |
| `05_回归图与热力图.ipynb` | regplot、lmplot、heatmap 相关矩阵、调色板、与 matplotlib 混用 |

建议按 `01` → `05` 的顺序学习，最好先学过本仓库 `matplotlib/` 目录的基础内容。

## 运行前准备

notebook 里的代码在 `Python 3 + seaborn 0.13` 下验证过。运行前先确认当前解释器装了 seaborn：

```bash
python -c "import seaborn; print(seaborn.__version__)"
```

没有安装的话，在"运行 notebook 的那个环境"里执行：

```bash
pip install seaborn
# 或者
conda install seaborn
```

> 两个常见的注意点：
>
> 1. 中文显示：`sns.set_theme()` 会重置字体，中文字体要在它**之后**设置（详见 01）：
>    ```python
>    plt.rcParams['font.sans-serif'] = ['SimHei']
>    plt.rcParams['axes.unicode_minus'] = False
>    ```
> 2. 旧的教程里常见的 `sns.distplot()` 已经退役，现在用 `histplot` / `kdeplot` / `displot` 代替。

## 常用 API 速查

| 需求 | 函数 |
| --- | --- |
| 散点图 / 折线图 | `sns.scatterplot()` / `sns.lineplot()` |
| 直方图 / 密度曲线 | `sns.histplot()` / `sns.kdeplot()` |
| 分类计数 / 分类均值柱状图 | `sns.countplot()` / `sns.barplot()` |
| 箱线图 / 小提琴图 | `sns.boxplot()` / `sns.violinplot()` |
| 数据点 / 均值趋势 | `sns.stripplot()` / `sns.swarmplot()` / `sns.pointplot()` |
| 回归拟合 | `sns.regplot()` / `sns.lmplot()` |
| 相关矩阵热力图 | `sns.heatmap()` |
| 一键全部两两关系 | `sns.pairplot()` |
| 分面版本（figure-level） | `sns.relplot()` / `sns.catplot()` / `sns.displot()` |
| 按类别上色 | 所有函数加 `hue='列名'` |
| 按类别拆成多图 | figure-level 函数加 `col='列名'` / `row='列名'` |

## 学习建议

1. 每个 notebook 从上往下依次运行，先读 markdown 讲解，再运行代码；
2. 所有篇目用的是同一套自己造的"餐厅小费"数据，把数据换成你自己的就能直接套用；
3. seaborn 和 matplotlib 是同一套体系：seaborn 画完的图可以用 matplotlib 的方法继续加工（05 篇有演示）。
