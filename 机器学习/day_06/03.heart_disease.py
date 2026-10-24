import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,recall_score,f1_score
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
#消除图中的负号显示问题和中文显示问题
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["SimHei"]
data = pd.read_csv(r"D:\文件\大模型学习笔记\机器学习\data\heart_disease.csv")

# data.info()
#
# print(data.head())

#数据清晰
data.dropna(inplace=True)
#获取特征和目标变量
X = data.drop(columns=["是否患有心脏病"])
y = data["是否患有心脏病"]
# print(X)
# print(y)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

#特征工程
#1.对数值型特征进行标准化
#2.对多分类问题进行独热编码
#3.对二分类不处理

# 数值型特征
numerical_features = ["年龄", "静息血压", "胆固醇", "最大心率", "运动后的ST下降", "主血管数量"]
# 类别型特征
categorical_features = ["胸痛类型", "静息心电图结果", "峰值ST段的斜率", "地中海贫血"]
# 二元特征
binary_features = ["性别", "空腹血糖", "运动性心绞痛"]

column_transformer = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
        ("bin", "passthrough", binary_features)
    ],
)
x_train = column_transformer.fit_transform(x_train)
x_test = column_transformer.transform(x_test)
print(x_train.shape)

#定义模型
model = LogisticRegression(penalty="l2",max_iter=1000)

#模型训练
model.fit(x_train, y_train)

#模型评估

y_pred = model.predict(x_test)
print(f"准确率: {accuracy_score(y_test, y_pred)}")
print(f"召回率: {recall_score(y_test, y_pred)}")
print(f"F1值: {f1_score(y_test, y_pred)}")

#画图展示模型性能


# ==================== 以下为追加的画图代码（不改动上面的原有代码） ====================
import numpy as np
from sklearn.model_selection import learning_curve
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

# ---------- 图1：学习曲线（训练性能的核心指标）----------
# 观察"训练集准确率"与"验证集准确率"随训练样本量的变化，判断欠拟合/过拟合
train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(penalty="l2", max_iter=1000),
    x_train, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="accuracy", n_jobs=1, random_state=42,
)
train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

ax = axes[0][0]
ax.plot(train_sizes, train_mean, "o-", color="#3498DB", label="训练集准确率")
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                color="#3498DB", alpha=0.15)
ax.plot(train_sizes, val_mean, "s-", color="#E74C3C", label="验证集准确率（5折交叉验证）")
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                color="#E74C3C", alpha=0.15)
ax.set_xlabel("训练样本数量")
ax.set_ylabel("准确率")
ax.set_title("学习曲线：训练性能随样本量的变化", fontsize=13,
             fontweight="bold", color="#2C3E50")
ax.legend(fontsize=10, loc="lower right")
ax.grid(alpha=0.3)
ax.set_ylim(0.5, 1.02)

# ---------- 图2：不同正则化强度 C 下的训练性能 ----------
C_values = [0.001, 0.01, 0.1, 1, 10, 100]
train_accs, test_accs = [], []
for C in C_values:
    m_c = LogisticRegression(penalty="l2", C=C, max_iter=1000)
    m_c.fit(x_train, y_train)
    train_accs.append(m_c.score(x_train, y_train))
    test_accs.append(m_c.score(x_test, y_test))

ax = axes[0][1]
# 用分类刻度代替对数刻度，避免 mathtext 负号在 SimHei 下缺字形
x_idx = np.arange(len(C_values))
ax.plot(x_idx, train_accs, "o--", color="#3498DB", label="训练集准确率")
ax.plot(x_idx, test_accs, "s-", color="#E74C3C", label="测试集准确率")
ax.set_xticks(x_idx, [str(c) for c in C_values])
best_idx = int(np.argmax(test_accs))
best_C = C_values[best_idx]
x_text = best_idx + 0.5 if best_idx < len(C_values) - 1 else best_idx - 2.2
ax.axvline(best_idx, color="#27AE60", ls=":", lw=2)
ax.annotate(f"最佳 C={best_C}\n测试准确率 {max(test_accs):.3f}",
            xy=(best_idx, max(test_accs)), xytext=(x_text, max(test_accs) - 0.07),
            arrowprops=dict(arrowstyle="->", color="#27AE60"),
            fontsize=10, color="#27AE60")
ax.set_xlabel("正则化强度 C（越小正则越强）")
ax.set_ylabel("准确率")
ax.set_title("不同正则化强度下的训练性能", fontsize=13,
             fontweight="bold", color="#2C3E50")
ax.legend(fontsize=10, loc="lower right")
ax.grid(alpha=0.3)

# ---------- 图3：ROC 曲线（模型区分能力）----------
prob = model.predict_proba(x_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, prob)
auc = roc_auc_score(y_test, prob)
ax = axes[1][0]
ax.plot(fpr, tpr, color="#E74C3C", lw=2.2, label=f"ROC 曲线（AUC = {auc:.3f}）")
ax.plot([0, 1], [0, 1], ls="--", color="#7F8C8D", lw=1.5, label="随机分类参考线")
ax.set_xlabel("FPR（假正例率）")
ax.set_ylabel("TPR（真正例率）")
ax.set_title("ROC 曲线：模型区分能力", fontsize=13, fontweight="bold", color="#2C3E50")
ax.legend(fontsize=10, loc="lower right")
ax.grid(alpha=0.3)

# ---------- 图4：混淆矩阵 ----------
cm = confusion_matrix(y_test, y_pred)
ax = axes[1][1]
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["未患病(0)", "患病(1)"])
ax.set_yticks([0, 1], ["未患病(0)", "患病(1)"])
ax.set_xlabel("预测结果")
ax.set_ylabel("真实结果")
ax.set_title(f"混淆矩阵（测试集准确率 {accuracy_score(y_test, y_pred):.3f}）",
             fontsize=13, fontweight="bold", color="#2C3E50")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                color="white" if cm[i, j] > cm.max() / 2 else "#2C3E50")
fig.colorbar(im, ax=ax, shrink=0.85)

fig.suptitle("逻辑回归模型训练性能与评估（心脏病预测）",
             fontsize=17, fontweight="bold", color="#2C3E50", y=0.995)
plt.show()

print(f"\nAUC 值: {auc:.4f}")
print(f"学习曲线最终：训练准确率 {train_mean[-1]:.4f}，验证准确率 {val_mean[-1]:.4f}，"
      f"差距 {train_mean[-1] - val_mean[-1]:.4f}（差距小说明没有明显过拟合）")
