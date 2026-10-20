r"""
这次我们不只讲 KNN 的定义，而是用一个接近真实业务的案例，把 KNN 的原理、距离计算、特征标准化、K 值选择、分类预测、模型评价和可视化 全部串起来，并提供可以直接在 PyCharm 运行的完整 Python 代码。

你之前学过归一化、标准化、分类评价指标和 ROC 曲线，这个案例正好能把它们联系起来。
一、实际案例：银行如何判断客户是否会购买理财产品？
假设一家银行想根据客户的基本信息，预测客户是否会购买某款理财产品。

我们收集客户的以下信息：
特征	含义	示例
年龄	客户年龄	35 岁
年收入	年收入，单位为万元	18 万
每月存款	每月存款，单位为千元	3.5 千元
联系次数	客户经理联系客户的次数	4 次
是否购买	预测目标	是 / 否
例如，一个新客户的信息是：
- 年龄：35 岁
- 年收入：18 万元
- 每月存款：3.5 千元
- 联系次数：4 次
银行希望知道：这个客户会不会购买理财产品？

我们使用 KNN 算法来解决这个问题。
1. KNN 的核心思想
KNN，全称 K-Nearest Neighbors，即 K 近邻算法。

它的思想很直观：

一个新样本属于哪个类别，可以参考它附近最相似的 K 个已知样本。

比如，我们已经知道 5 位与新客户比较相似的客户中：
- 3 人购买了理财产品；
- 2 人没有购买。
当 \(K=5\) 时，采用多数投票，新客户就会被预测为“购买”。

这里的关键问题有三个：
1. 怎样判断两个客户是否相似？——计算距离。
2. 应该参考多少个邻居？——选择 K 值。
3. 如何判断预测效果好不好？——使用分类评价指标。
下面一步步解决。




2. 准备数据：让 KNN 有东西可以学习
现实中，我们会从银行的历史客户数据中获取训练样本。为了让案例可以直接运行，我们用 Python 生成一批模拟客户数据。

下面的代码会生成 600 名客户，每个人都有 4 个特征和一个购买标签。

标签约定：
- 0：没有购买。
- 1：购买了。
这是一份用于演示算法流程的模拟数据，不是真实银行的统计结论。
二、先理解 KNN 是怎么预测的
1. 第一步：计算两个客户之间的距离
假设我们有两个客户：
客户	年龄	年收入（万元）	每月存款（千元）	联系次数
A	30	20	3	2
B	35	25	4	3
最常见的距离计算方式是欧氏距离。

假设两个客户的特征分别是：
\[
A=(x_1,x_2,\ldots,x_n)
\]

\[
B=(y_1,y_2,\ldots,y_n)
\]

那么欧氏距离为：
\[
d(A,B)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

代入上面的数据：
\[
\begin{aligned}
d(A,B)&=\sqrt{(30-35)^2+(20-25)^2}\\
&\quad+\text{其余特征的平方项}
\end{aligned}
\]

更准确地把所有特征放在同一个根号内：
\[
d(A,B)=\sqrt{25+25+1+1}=\sqrt{52}
\]

因此，距离约为 \(7.21\)。

距离越小，说明两个客户在这些数值特征上越接近。

但这里马上会遇到一个大问题。
2. 为什么 KNN 通常需要标准化？
想象一下：
- 年龄的差距可能是 10 岁；
- 年收入的差距可能是 20 万元；
- 每月存款的差距可能是 2 千元；
- 联系次数的差距可能是 3 次。
直接计算欧氏距离时，大数值范围的特征可能对距离产生更大的影响。

例如，仅年收入相差 20 万元，就会贡献 \(20^2=400\) 的平方距离；而联系次数相差 3 次，只贡献 \(3^2=9\)。

这会让模型不知不觉地更加重视年收入。

我们未必希望这样，因为每个特征的数值单位不同，并不代表它的重要性也不同。

因此，常见做法是使用 Z-score 标准化：
\[
x'=\frac{x-\mu}{\sigma}
\]

处理后，各个特征都转换到相同的统计尺度上，再计算距离。

注意：标准化不等于让所有特征同样重要，它只是减少量纲和数值尺度造成的影响。
3. 第二步：找到距离最近的 K 个客户
假设我们已经计算出新客户与历史客户的距离，得到以下结果：
历史客户	距离	是否购买
客户 A	0.18	购买
客户 B	0.24	不购买
客户 C	0.31	购买
客户 D	0.38	购买
客户 E	0.42	不购买
客户 F	0.67	不购买
如果 \(K=3\)，就只选择距离最小的前三位客户。

他们的标签分别是：
\[
[1,0,1]
\]

其中两位购买，一位没有购买。

通过多数投票：
\[
\text{预测类别}=
\begin{cases}
1,&\text{购买票数更多}\\
0,&\text{不购买票数更多}
\end{cases}
\]

所以最终预测为 1，即购买。

这就是 KNN 分类的核心过程：计算距离 → 选取最近的 K 个邻居 → 多数投票。
4. K 值为什么很重要？
K 决定了我们参考多少个历史客户。
K=1

只看最近的一个邻居

优点：对局部细节非常敏感。缺点：容易被异常样本或噪声影响，可能过拟合。



K=5

参考最近的五个邻居

通常比 K=1 稳定，但仍能反映局部特征。实际效果取决于数据。



K=100

参考大量邻居

预测可能变得过于平滑，忽略局部结构，出现欠拟合。

所以，K 并不是越大越好，也不是越小越好。

通常我们会尝试多个 K 值，通过验证集或交叉验证，选择表现更好的 K。

还有一个小技巧：二分类时，经常先尝试奇数 K，减少两类票数相同的可能。但奇数并不能保证完全没有平票，例如三分类时就仍可能出现平票。
"""



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ==================================================
# 1. 生成模拟银行客户数据
# ==================================================
np.random.seed(42)
n_samples = 600

age = np.random.randint(20, 66, n_samples)
income = np.random.uniform(5, 60, n_samples)       # 年收入：万元
savings = np.random.uniform(0.2, 10, n_samples)    # 每月存款：千元
contacts = np.random.randint(1, 11, n_samples)     # 联系次数

# 构造一个模拟购买倾向：收入、存款、联系次数等共同影响购买概率
score = (
    0.035 * (income - 30)
    + 0.22 * (savings - 5)
    + 0.18 * (contacts - 5)
    - 0.012 * (age - 40)
    + np.random.normal(0, 0.9, n_samples)
)

# 将分数转换成购买概率
probability = 1 / (1 + np.exp(-score))
y = (np.random.rand(n_samples) < probability).astype(int)

df = pd.DataFrame({
    "年龄": age,
    "年收入": income.round(1),
    "每月存款": savings.round(1),
    "联系次数": contacts,
    "是否购买": y
})

print("前 5 条客户数据：")
print(df.head())
print("\n类别分布：")
print(df["是否购买"].value_counts())

# ==================================================
# 2. 准备特征 X 和目标 y
# ==================================================
feature_names = ["年龄", "年收入", "每月存款", "联系次数"]

X = df[feature_names]
y = df["是否购买"]

# 先划分训练集与测试集，测试集不能参与选 K
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n训练集大小：", len(X_train))
print("测试集大小：", len(X_test))

# ==================================================
# 3. 建立标准化 + KNN 的流水线
# ==================================================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

# 通过 5 折交叉验证比较不同 K
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2]
}

# p=1：曼哈顿距离；p=2：欧氏距离
search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    # 项目路径包含中文时，joblib 的多进程资源跟踪器可能按 ASCII
    # 编码路径并抛出 UnicodeEncodeError；当前数据量较小，串行执行即可。
    n_jobs=1
)

# 只在训练集上进行拟合和交叉验证
search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\n最佳参数：", search.best_params_)
print("最佳交叉验证 F1：", round(search.best_score_, 4))

# ==================================================
# 4. 在测试集上评估模型
# ==================================================
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\n========== 测试集评价 ==========")
print("Accuracy：", round(accuracy_score(y_test, y_pred), 4))
print("Precision：", round(
    precision_score(y_test, y_pred, zero_division=0), 4
))
print("Recall：", round(
    recall_score(y_test, y_pred, zero_division=0), 4
))
print("F1：", round(
    f1_score(y_test, y_pred, zero_division=0), 4
))
print("\n分类报告：")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("混淆矩阵（行是真实类别，列是预测类别）：")
print(cm)

# ==================================================
# 5. 绘制混淆矩阵
# ==================================================
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["预测不购买", "预测购买"])
ax.set_yticklabels(["实际不购买", "实际购买"])
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title("KNN 混淆矩阵")

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=13)

fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()

# ==================================================
# 6. 绘制 ROC 曲线并计算 AUC
# ==================================================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"KNN AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="随机分类参考线")
plt.xlabel("FPR（假正例率）")
plt.ylabel("TPR（真正例率）")
plt.title("KNN ROC 曲线")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ==================================================
# 7. 预测一个新客户
# ==================================================
new_customer = pd.DataFrame([{
    "年龄": 35,
    "年收入": 18.0,
    "每月存款": 3.5,
    "联系次数": 4
}])

prediction = best_model.predict(new_customer)[0]
purchase_probability = best_model.predict_proba(new_customer)[0, 1]

print("\n========== 新客户预测 ==========")
print(new_customer)
print("预测类别：", "购买" if prediction == 1 else "不购买")
print("模型估计的购买概率：", round(purchase_probability, 4))

# ==================================================
# 8. 找出该客户最近的 K 个历史客户
# ==================================================
scaler = best_model.named_steps["scaler"]
knn = best_model.named_steps["knn"]

# 使用训练集拟合得到的标准化参数
new_scaled = scaler.transform(new_customer)
train_scaled = scaler.transform(X_train)

distances, indices = knn.kneighbors(new_scaled)

neighbors = X_train.iloc[indices[0]].copy()
neighbors["真实标签"] = y_train.iloc[indices[0]].values
neighbors["标准化空间距离"] = distances[0]

print("\n========== 最近的历史客户 ==========")
print(neighbors.to_string(index=False))
