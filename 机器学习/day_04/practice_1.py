r"""
# 案例介绍：银行贷款违约预测

## 一、案例摘要

| 项目 | 内容 |
| --- | --- |
| 任务类型 | 二分类 |
| 业务场景 | 根据客户特征预测其未来是否会违约 |
| 数据来源 | `make_classification` 生成的模拟数据 |
| 样本规模 | 2000 条样本，10 个特征 |
| 核心模型 | `StandardScaler` + `LogisticRegression` |
| 评价指标 | Accuracy、Precision、Recall、F1、Specificity、ROC-AUC |

本案例以银行贷款违约预测为业务背景，完整演示二分类模型从数据构造、
模型训练、预测到指标评价和结果可视化的过程。案例重点不是使用复杂模型，
而是说明：面对类别不平衡的数据，如何全面判断一个分类模型是否可靠。

数据使用 scikit-learn 的 `make_classification` 生成，并设置固定的随机种子，
因此不依赖外部数据集，结果也可以复现。

## 二、学习目标

完成本案例后，应能够：

1. 理解二分类问题中的正类、负类、预测概率和分类阈值；
2. 根据混淆矩阵计算 Accuracy、Precision、Recall、F1-score、
   Specificity 和 FPR；
3. 理解类别不平衡时为什么不能只看准确率；
4. 使用预测概率绘制 ROC 曲线，并用 AUC 衡量模型的整体区分能力；
5. 使用 Pipeline 将标准化与逻辑回归组合，避免数据泄漏；
6. 读懂 `classification_report` 和混淆矩阵，并结合业务目标解释结果。

## 三、业务背景与问题定义

假设银行训练了一个二分类模型，根据客户的收入、负债、信用记录等信息，
预测客户未来是否会违约：

- 正类（1）：客户会违约；
- 负类（0）：客户不会违约；
- 模型输出：客户属于违约类的概率，例如 0.85；
- 分类阈值：默认取 0.5，预测概率大于或等于 0.5 时判定为违约。

为了便于说明，假设测试集有 100 位客户，其中 20 位实际违约、80 位正常。
当阈值为 0.5 时，模型得到如下混淆矩阵：

|                  | 预测正常（0） | 预测违约（1） |
| ---------------- | ------------: | ------------: |
| 实际正常（0）    | TN = 70       | FP = 10       |
| 实际违约（1）    | FN = 5        | TP = 15       |

四个基础结果的含义如下：

- TP（True Positive，真正例）：正确识别出会违约的客户；
- TN（True Negative，真负例）：正确识别出不会违约的客户；
- FP（False Positive，假正例）：把正常客户误判为会违约；
- FN（False Negative，假负例）：把实际会违约的客户误判为正常。

银行的风险偏好会影响指标选择。如果更担心误伤正常客户，应关注
Precision 和 FP；如果更担心漏掉高风险客户，应关注 Recall 和 FN。

## 四、评价指标

### 1. 准确率 Accuracy

Accuracy 表示所有样本中预测正确的比例：

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
         = (15 + 70) / 100
         = 0.85
```

本案例中，100 位客户有 85 位被正确分类。但违约客户只占 20%，
如果模型把所有客户都预测为“正常”，准确率仍有 80%，召回率却为 0。
因此，类别不平衡时不能只看 Accuracy。

### 2. 精确率 Precision

Precision 表示模型判定为违约的客户中，实际违约的比例：

```text
Precision = TP / (TP + FP)
          = 15 / (15 + 10)
          = 0.60
```

模型判定 25 位客户会违约，其中 15 位确实违约。Precision 越高，
意味着银行因误判而拒绝正常客户的情况越少。

### 3. 召回率 Recall

Recall 表示所有实际违约客户中，模型成功识别出的比例：

```text
Recall = TP / (TP + FN)
       = 15 / (15 + 5)
       = 0.75
```

20 位实际违约客户中，模型找出了 15 位，漏掉了 5 位。Recall 越高，
意味着高风险客户被漏掉的情况越少。

### 4. F1-score

F1-score 是 Precision 和 Recall 的调和平均数：

```text
F1 = 2 * Precision * Recall / (Precision + Recall)
   = 2 * 0.60 * 0.75 / (0.60 + 0.75)
   ≈ 0.667
```

F1-score 为 66.7%，适合需要同时兼顾 Precision 和 Recall 的场景。
如果业务更偏向某一项指标，也可以进一步使用 \(F_\beta\) 或自定义代价函数。

### 5. 特异度 Specificity 与 FPR

Specificity 表示所有实际正常的客户中，被正确识别为正常的比例：

```text
Specificity = TN / (TN + FP)
            = 70 / (70 + 10)
            = 0.875
```

假正率 FPR 表示所有实际正常的客户中，被误判为违约的比例：

```text
FPR = FP / (FP + TN)
    = 1 - Specificity
    = 0.125
```

### 6. ROC 曲线与 AUC

前面的指标都是在固定阈值（这里是 0.5）下计算的。阈值改成 0.3 或 0.8
后，Precision、Recall 等指标都会变化。ROC 曲线则考察不同阈值下，
真正率 TPR 与假正率 FPR 的变化关系：

- 横轴：FPR，越低越好；
- 纵轴：TPR（等于 Recall），越高越好；
- 曲线越靠近左上角，通常说明模型的区分能力越强。

AUC 是 ROC 曲线下的面积，范围为 0～1，反映模型对正负样本的排序能力。
AUC 越大，通常说明模型越能把违约客户排在正常客户前面：

| AUC | 常见的经验性参考 |
| --- | --- |
| 0.5 | 接近随机排序，几乎没有区分能力 |
| 0.7～0.8 | 具有一定区分能力 |
| 0.8～0.9 | 区分能力较好 |
| 大于 0.9 | 区分能力很强 |

这些区间只是经验参考，并非所有任务都必须遵守的硬性标准。AUC 使用预测概率
或决策分数计算，不要传入已经按阈值离散化的预测类别。

## 五、数据与建模流程

1. **构造数据**：生成 2000 条样本、10 个特征，其中 6 个有效特征、
   2 个冗余特征，其余为噪声特征；正常客户约占 80%，违约客户约占 20%；
2. **划分数据**：按 75% / 25% 划分训练集和测试集，并使用 `stratify=y`
   保持两类的比例；
3. **训练模型**：用 Pipeline 串联 `StandardScaler` 和逻辑回归，
   保证标准化参数只在训练集上学习；
4. **生成预测**：`predict` 得到默认阈值 0.5 下的类别，
   `predict_proba` 得到每个样本属于违约类的概率；
5. **计算指标**：Accuracy、Precision、Recall、F1-score、AUC、
   Specificity、FPR，并输出分类报告；
6. **可视化**：绘制 ROC 曲线和带数值标注的混淆矩阵。

## 六、代码结构

| 代码段 | 主要任务 | 关键函数或对象 |
| --- | --- | --- |
| 1 | 构造模拟贷款数据 | `make_classification` |
| 2 | 划分数据并训练模型 | `train_test_split`、`make_pipeline`、`LogisticRegression` |
| 3 | 计算并打印分类指标 | `accuracy_score`、`precision_score`、`recall_score`、`f1_score`、`roc_auc_score` |
| 4 | 计算混淆矩阵、特异度和分类报告 | `confusion_matrix`、`classification_report` |
| 5 | 绘制 ROC 曲线 | `roc_curve`、`matplotlib.pyplot` |
| 6 | 绘制混淆矩阵热图 | `imshow`、`colorbar`、`text` |

## 七、结果解读

代码运行后会输出五类指标、混淆矩阵、分类报告，以及 ROC 曲线和混淆矩阵图。
阅读结果时可以按以下顺序分析：

1. 先看混淆矩阵，确认 TP、TN、FP、FN 分别有多少；
2. 用 Accuracy 判断整体正确率，但不要把它作为唯一依据；
3. 用 Precision 判断误报风险，用 Recall 判断漏报风险；
4. 用 F1-score 综合比较 Precision 和 Recall；
5. 用 ROC-AUC 判断模型在不同阈值下的整体区分能力；
6. 最后结合银行的业务成本，决定采用哪个分类阈值。

如果银行更害怕漏掉违约客户，可以降低阈值以提高 Recall，但通常会牺牲
Precision；如果更害怕误伤正常客户，可以提高阈值。阈值的选择本质上是一个
业务取舍问题，不存在对所有场景都最优的固定值。

## 八、注意事项

- 本案例使用的是模拟数据，不能直接据此得出真实信贷业务结论；
- 违约样本只占约 20%，属于类别不平衡场景，应同时关注 Precision、
  Recall、F1 和 AUC；
- `predict` 使用默认阈值 0.5，而 `predict_proba` 输出的是连续概率，
  ROC 和 AUC 需要使用后者；
- 标准化器必须只在训练集上拟合，Pipeline 可以帮助避免数据泄漏；
- `zero_division=0` 用于避免某一类没有预测样本时出现除零警告；
- 固定 `random_state` 可以保证当前环境下结果可复现，但不同库版本之间
  仍可能有细微差异。

## 九、可扩展练习

1. 遍历多个阈值，观察 Precision、Recall 和 F1 如何变化；
2. 绘制 Precision-Recall 曲线，比较其与 ROC 曲线的适用场景；
3. 在逻辑回归中设置 `class_weight="balanced"`，观察召回率的变化；
4. 使用交叉验证和网格搜索选择正则化参数；
5. 根据误报和漏报的不同成本，设计代价敏感的评价方式。
"""



import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)

# ==================================================
# 1. 构造模拟银行贷款违约数据
# ==================================================
# 0：正常客户
# 1：违约客户

X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_classes=2,
    weights=[0.8, 0.2],  # 正常客户约80%，违约客户约20%
    class_sep=1.0,
    random_state=42,
)

# 划分训练集和测试集，保持类别比例
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

# ==================================================
# 2. 训练逻辑回归模型
# ==================================================
# Pipeline 确保标准化参数只从训练集学习
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

model.fit(X_train, y_train)

# 预测类别（默认阈值0.5）
y_pred = model.predict(X_test)

# 获取每个样本属于违约类（1）的预测概率
y_score = model.predict_proba(X_test)[:, 1]

# ==================================================
# 3. 计算分类评价指标
# ==================================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# ROC-AUC 使用预测概率，而不是预测类别
auc = roc_auc_score(y_test, y_score)

print("========== 分类模型评价指标 ==========")
print(f"准确率 Accuracy : {accuracy:.4f}")
print(f"精确率 Precision: {precision:.4f}")
print(f"召回率 Recall   : {recall:.4f}")
print(f"F1-score        : {f1:.4f}")
print(f"AUC             : {auc:.4f}")

# ==================================================
# 4. 混淆矩阵
# ==================================================
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0
fpr_at_05 = fp / (fp + tn) if (fp + tn) else 0

print("\n========== 混淆矩阵 ==========")
print("行表示真实类别，列表示预测类别")
print(cm)
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"特异度 Specificity: {specificity:.4f}")
print(f"FPR（阈值0.5）    : {fpr_at_05:.4f}")

print("\n========== 分类报告 ==========")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["正常客户", "违约客户"],
        zero_division=0,
    )
)

# ==================================================
# 5. 绘制 ROC 曲线
# ==================================================
fpr, tpr, thresholds = roc_curve(y_test, y_score)

plt.figure(figsize=(8, 6))
plt.plot(
    fpr, tpr,
    label=f"Logistic Regression (AUC = {auc:.3f})",
    linewidth=2,
)
plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random Classifier",
)

plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve - Loan Default Prediction")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ==================================================
# 6. 绘制混淆矩阵
# ==================================================
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.colorbar(label="Number of Samples")

plt.xticks([0, 1], ["Predicted Normal", "Predicted Default"])
plt.yticks([0, 1], ["Actual Normal", "Actual Default"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center", va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
            fontsize=13,
        )

plt.tight_layout()
plt.show()
