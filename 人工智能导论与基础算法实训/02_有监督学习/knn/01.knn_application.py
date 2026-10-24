# -*- coding: utf-8 -*-
"""
KNN 算法在人工智能专业中的应用 —— AI 蘑菇毒性识别（Mushroom Edibility）

【场景故事】
每年秋季都有很多人去野外采蘑菇，但也总有"误食毒蘑菇"的新闻。
如果给 AI 几千朵蘑菇的形态特征（菌盖形状、气味、颜色、菌褶……），
它能不能学会判断"这朵蘑菇能不能吃"？答案是可以——这就是 KNN 在
食品安全领域的一个经典应用。

KNN 在 AI 专业中常见的应用远不止于此：
- 食品安全：识别毒蘑菇、判断食品是否变质
- 医疗诊断：根据检查指标判断是否患病（还能预测患病概率）
- 文本分类：垃圾邮件过滤、新闻自动分类
- 推荐系统：找最相似的用户，推荐商品 / 视频
- 图像识别：手写数字、人脸识别、农作物病虫害
- 异常检测：信用卡欺诈、工业设备故障预警

【本程序亮点】
前面几个例子（葡萄酒、交通、手写数字）用的都是数值特征，
而蘑菇数据全部是【类别特征】（如气味=恶臭/无味/杏仁味...）。
如何把文字类别变成 KNN 能计算的数字？—— 这就是本程序要补充的
新知识点：类别特征编码（LabelEncoder）+ 标准化。

数据：UCI 蘑菇数据集，8124 朵蘑菇、22 个形态特征，二分类：
     e = 可食（edible），p = 有毒（poisonous）

流程：加载数据 -> 缺失值处理 -> 数据探索（发现"气味"是最强线索）
      -> 类别特征编码 -> 划分 -> 标准化 -> KNN 建模
      -> 网格搜索选最优 K -> 评估 -> 混淆矩阵 -> 预测一朵"新蘑菇"
"""

# ==================== 导包 ====================
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 画图风格与中文支持（先设置风格，再设置中文字体，避免中文乱码）
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ==================== 1. 加载蘑菇数据 ====================
# 列名：class=目标(可食/有毒)，其余 22 列是形态特征
COLUMNS = ["class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
           "gill-attachment", "gill-spacing", "gill-size", "gill-color",
           "stalk-shape", "stalk-root", "stalk-surface-above-ring",
           "stalk-surface-below-ring", "stalk-color-above-ring",
           "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
           "ring-type", "spore-print-color", "population", "habitat"]

DATA_PATH = Path(__file__).resolve().parent / "mushroom.csv"

# 数据不存在时自动下载（UCI 官网，备选 GitHub 镜像）
if not DATA_PATH.exists():
    DATA_URLS = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data",
        "https://raw.githubusercontent.com/pratikpv/mushroom-classification/master/agaricus-lepiota.data",
    ]
    for url in DATA_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            text = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            with open(DATA_PATH, "w", encoding="utf-8", newline="") as f:
                f.write(",".join(COLUMNS) + "\n")
                f.write("\n".join(lines) + "\n")
            print(f"数据不存在，已自动下载到: {DATA_PATH}（{len(lines)} 行）")
            break
        except Exception as e:
            print(f"下载失败 {url}: {e}")
    else:
        raise FileNotFoundError(f"数据文件不存在且自动下载失败: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
CLASS_CN = {"e": "可食", "p": "有毒"}
ODOR_CN = {"a": "杏仁味", "l": "茴香味", "c": "杂酚油味", "y": "鱼腥味",
           "f": "恶臭味", "m": "霉味", "n": "无气味", "p": "辛辣味", "s": "香料味"}
print(f"数据形状: {df.shape}")

# ==================== 2. 缺失值处理 ====================
# 数据中 '?' 表示该特征缺失，直接删除这些行
print(f"含缺失值行数: {(df == '?').any(axis=1).sum()}")
df = df.replace("?", np.nan).dropna(subset=df.columns.difference(["class"])).reset_index(drop=True)
print(f"清洗后数据形状: {df.shape}")

# 'veil-type'（菌幕类型）所有蘑菇取值都相同，是常量列，对分类毫无帮助，删掉
df.drop(columns=["veil-type"], inplace=True)
feature_cols = df.columns.difference(["class"]).tolist()
print(f"特征列数: {len(feature_cols)}")

# ==================== 3. 数据探索：气味是区分毒蘑菇的最强线索 ====================
print("\n========== 类别分布 ==========")
print(df["class"].value_counts().rename(index=CLASS_CN).to_string())

# 统计每种气味下有毒比例（这是 UCI 蘑菇数据里最经典的数据洞察）
odor_stat = df.groupby("odor")["class"].value_counts().unstack(fill_value=0)
odor_stat = odor_stat.assign(有毒占比=odor_stat["p"] / (odor_stat["e"] + odor_stat["p"]))
odor_stat = odor_stat.sort_values("有毒占比")
odor_stat.index = [ODOR_CN.get(i, i) for i in odor_stat.index]

fig, ax = plt.subplots(figsize=(9.5, 5.6), constrained_layout=True)
y_pos = np.arange(len(odor_stat))
ax.barh(y_pos, odor_stat["e"], color="#27AE60", label="可食", height=0.62)
ax.barh(y_pos, odor_stat["p"], left=odor_stat["e"], color="#E74C3C", label="有毒", height=0.62)
for i, (idx, row) in enumerate(odor_stat.iterrows()):
    total = row["e"] + row["p"]
    ax.text(total + 20, i, f"有毒占 {row['有毒占比']:.0%}", va="center", fontsize=10,
            color="#E74C3C" if row["有毒占比"] > 0.5 else "#27AE60")
ax.set_yticks(y_pos, odor_stat.index, fontsize=11)
ax.set_xlabel("蘑菇数量", fontsize=12)
ax.set_title("关键洞察：不同气味的蘑菇中，有毒 vs 可食的分布", fontsize=14,
             fontweight="bold", color="#2C3E50")
ax.legend(fontsize=11, loc="lower right")
ax.grid(axis="x", ls="--", alpha=0.4)
plt.show()

# 打印趣味结论：哪些气味的蘑菇 100% 有毒 / 100% 可食
safe_odors = odor_stat[odor_stat["有毒占比"] == 0].index.tolist()
deadly_odors = odor_stat[odor_stat["有毒占比"] == 1].index.tolist()
print(f"\n数据洞察：气味为 {safe_odors} 的蘑菇 100% 可食；"
      f"气味为 {deadly_odors} 的蘑菇 100% 有毒——气味几乎可以单独判定毒性！")

# ==================== 4. 类别特征编码（本案例的新知识点） ====================
# KNN 靠"距离"分类，而特征值是字母（如气味 f=恶臭），必须变成数字。
# LabelEncoder 把每个类别的字母映射成 0,1,2...（保持同一列内编码一致）
label_encoders = {}
for col in feature_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
df["class"] = (df["class"] == "p").astype(int)   # 1=有毒, 0=可食
print("\n类别特征编码完成，示例（前5行前6列）:")
print(df[feature_cols[:6]].head().to_string())

X = df[feature_cols]
y = df["class"]

# ==================== 5. 划分数据集 + 标准化 ====================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
print(f"\n训练集: {X_train.shape}，测试集: {X_test.shape}")

# 编码后的数字只是"编号"，量纲仍不统一，KNN 依赖距离计算，必须标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==================== 6. 先用默认 K=5 训练 ====================
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
print(f"\n默认 K=5 的准确率: {accuracy_score(y_test, model.predict(X_test)):.4f}")

# ==================== 7. 网格搜索：选择最优 K、投票方式、距离 ====================
param_grid = {
    "n_neighbors": range(1, 11),          # K 从 1 到 10
    "weights": ["uniform", "distance"],   # 等权投票 / 按距离加权投票
    "p": [1, 2],                          # 1=曼哈顿距离, 2=欧氏距离
}
# 串行执行（并行会因 Windows 中文用户名路径在 joblib 中报错）
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
print(f"最优参数: {grid_search.best_params_}")
print(f"交叉验证最优得分: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
print(f"最优模型测试集准确率: {accuracy_score(y_test, y_pred):.4f}")

# ==================== 8. 分类报告 ====================
print("\n分类报告（1=有毒, 0=可食）:")
print(classification_report(y_test, y_pred, digits=4))

# ==================== 9. 特征选择与准确率随 K 值的变化 ====================
# 全特征时数据集"太简单"（气味几乎一票判毒），准确率一路 100%，看不出 K 的作用。
# 这里特意只用 6 个【弱特征】（菌盖/颜色/菌褶颜色），观察 K 值如何影响泛化：
# 去掉气味等强特征后准确率明显下降，K 的选择终于开始起作用（过小易过拟合、过大欠拟合）
weak_cols = ["cap-shape", "cap-surface", "cap-color", "gill-color",
             "stalk-color-above-ring", "stalk-color-below-ring"]
Xw = df[weak_cols]
# 与上面使用相同的 random_state，保证训练/测试划分一致
Xw_train, Xw_test, _, _ = train_test_split(Xw, y, test_size=0.2,
                                           random_state=42, stratify=y)
scaler_w = StandardScaler()
Xw_train = scaler_w.fit_transform(Xw_train)
Xw_test = scaler_w.transform(Xw_test)

k_range = range(1, 21)
full_test, weak_train, weak_test = [], [], []
for k in k_range:
    full_test.append(KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test))
    m_w = KNeighborsClassifier(n_neighbors=k).fit(Xw_train, y_train)
    weak_train.append(m_w.score(Xw_train, y_train))
    weak_test.append(m_w.score(Xw_test, y_test))

best_k = k_range[int(np.argmax(weak_test))]
fig, ax = plt.subplots(figsize=(9.5, 5.6), constrained_layout=True)
ax.plot(list(k_range), full_test, marker="o", ls="--",
        label="全特征（有气味，准确率≈1.0）", color="#95A5A6")
ax.plot(list(k_range), weak_train, marker="^", ls=":", label="弱特征·训练集", color="#3498DB")
ax.plot(list(k_range), weak_test, marker="s", ls="-", label="弱特征·测试集", color="#E74C3C")
ax.axvline(best_k, color="#27AE60", ls=":", lw=2)
ax.annotate(f"弱特征下最优 K={best_k}\n测试准确率 {max(weak_test):.3f}",
            xy=(best_k, max(weak_test)), xytext=(best_k + 2.5, max(weak_test) - 0.012),
            arrowprops=dict(arrowstyle="->", color="#27AE60"), fontsize=11, color="#27AE60")
ax.set_xlabel("K 值（邻居数量）", fontsize=12)
ax.set_ylabel("准确率", fontsize=12)
ax.set_ylim(0.85, 1.02)
ax.set_title("特征选择的重要性：去掉气味等强特征后，KNN 准确率随 K 值的变化",
             fontsize=14, fontweight="bold", color="#2C3E50")
ax.legend(fontsize=10, loc="lower right")
ax.grid(alpha=0.4)
plt.show()
# ==================== 10. 混淆矩阵 ====================
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6.2, 5.4), constrained_layout=True)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["可食", "有毒"])
ax.set_yticks([0, 1], ["可食", "有毒"])
ax.set_xlabel("预测结果", fontsize=12)
ax.set_ylabel("真实结果", fontsize=12)
ax.set_title(f"蘑菇毒性识别混淆矩阵（准确率 {accuracy_score(y_test, y_pred):.3f}）",
             fontsize=13, fontweight="bold", color="#2C3E50")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "#2C3E50")
fig.colorbar(im, ax=ax, shrink=0.85)
plt.show()

# ==================== 11. 预测一朵"新蘑菇" ====================
# 用测试集里的一朵蘑菇模拟"野外采到的新蘑菇"
idx = 0
new_mushroom = X_test[idx:idx + 1]
true_label = y_test.iloc[idx]
pred_label = best_model.predict(new_mushroom)[0]
prob = best_model.predict_proba(new_mushroom)[0]   # [可食概率, 有毒概率]

fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
bars = ax.bar(["可食", "有毒"], prob, color=["#27AE60", "#E74C3C"], width=0.55,
              edgecolor="white", linewidth=1.2)
for bar, v in zip(bars, prob):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.1%}",
            ha="center", va="bottom", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("预测概率", fontsize=12)
ax.set_title(f"AI 对这朵蘑菇的判断：{'有毒，不要吃！' if pred_label == 1 else '可食'}",
             fontsize=14, fontweight="bold",
             color="#E74C3C" if pred_label == 1 else "#27AE60")
ax.grid(axis="y", ls="--", alpha=0.4)
plt.show()

print(f"\n========== 新蘑菇预测结果 ==========")
print(f"真实结果: {'有毒' if true_label == 1 else '可食'}")
print(f"AI 预测: {'有毒，不要吃！' if pred_label == 1 else '可食，可以放心~'}")
print(f"有毒概率: {prob[1]:.3f}，可食概率: {prob[0]:.3f}")

# 看看 AI 参考了哪些最近的"邻居"（教学彩蛋：KNN 的可解释性）
distances, neighbor_idx = best_model.kneighbors(new_mushroom)
neighbor_labels = y_train.iloc[neighbor_idx[0]].values
print("\n这朵蘑菇最近的邻居（K=5）：")
for d, lbl in zip(distances[0], neighbor_labels):
    print(f"  标准化空间距离 {d:.3f} -> 真实标签：{'有毒' if lbl == 1 else '可食'}")

print("\n结论：KNN 不需要训练参数，靠'距离最近的 K 个邻居'投票分类。"
      "在蘑菇毒性识别上，类别特征编码 + 标准化 + 网格搜索调参后，"
      f"测试集准确率可达 {accuracy_score(y_test, y_pred):.3f}，"
      "而最简单的判断法则其实是数据探索发现的：气味恶臭/辛辣/鱼腥的蘑菇，一律有毒！")


