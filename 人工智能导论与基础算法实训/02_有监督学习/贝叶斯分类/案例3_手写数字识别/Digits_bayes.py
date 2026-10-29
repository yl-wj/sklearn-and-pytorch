# -*- coding: utf-8 -*-
"""案例3：基于朴素贝叶斯的手写数字识别（人工智能专业应用实例）

应用背景：手写数字识别是人工智能与模式识别领域的经典入门任务，
常用于邮政编码自动分拣、银行票据金额识别、表单数字化等场景。

数据集：scikit-learn 内置 digits 数据集（离线数据，无需额外文件）。
    共 1797 个样本，每个样本是一张 8x8 像素的灰度数字图像（64 维特征），标签为 0~9 共 10 类。

实验流程：数据加载 -> 样本可视化 -> 划分训练/测试集 -> 三种贝叶斯分类器
        训练与预测 -> 准确率对比与混淆矩阵分析 -> 错分样本分析
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------- 1. 数据加载 ----------------
# sklearn 内置的手写数字数据集（离线数据，无需额外文件）
digits = load_digits()
X = digits.data    # 特征矩阵：1797 x 64，每行是一张 8x8 图像展平后的像素强度
y = digits.target  # 标签：0~9 十个数字类别

print('样本数量：', X.shape[0])
print('特征维度：', X.shape[1], '(8x8 像素)')
print('类别：', np.unique(y))

# ---------------- 2. 样本可视化 ----------------
# 随机抽取 12 个样本，观察手写数字图像长什么样
rng = np.random.RandomState(0)
idx = rng.choice(len(X), 12, replace=False)

fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for ax, i in zip(axes.ravel(), idx):
    ax.imshow(X[i].reshape(8, 8), cmap='gray_r')  # gray_r：笔画为深色
    ax.set_title('label: %d' % y[i])
    ax.axis('off')
plt.tight_layout()

# ---------------- 3. 划分训练集 / 测试集 ----------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# ---------------- 4. 三种朴素贝叶斯分类器 ----------------
# GaussianNB（高斯）：假设特征服从正态分布，适合连续特征
# MultinomialNB（多项式）：适合非负的计数/频次型特征（把像素强度当作强度计数）
# BernoulliNB（伯努利）：先二值化，适合“有笔画 / 无笔画”型特征
models = {
    'GaussianNB(高斯)': GaussianNB(),
    'MultinomialNB(多项式)': MultinomialNB(),
    'BernoulliNB(伯努利,二值化阈值8)': BernoulliNB(binarize=8.0),
}

preds, accs = {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)            # 训练
    preds[name] = model.predict(X_test)    # 预测
    accs[name] = accuracy_score(y_test, preds[name])
    print('{} 准确率：{:.2%}'.format(name, accs[name]))

best_name = max(accs, key=accs.get)
print()
print('表现最好的模型：{}，准确率 {:.2%}'.format(best_name, accs[best_name]))

# ---------------- 5. 准确率对比 + 混淆矩阵 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

names = list(accs.keys())
values = [accs[n] for n in names]
bars = axes[0].bar(range(len(names)), values, color=['#4C72B0', '#DD8452', '#55A868'])
axes[0].set_xticks(range(len(names)))
axes[0].set_xticklabels(['GaussianNB', 'MultinomialNB', 'BernoulliNB'])
axes[0].set_ylim(0.75, 1.0)
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Accuracy comparison')
for b, v in zip(bars, values):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.005, '{:.1%}'.format(v), ha='center')

cm = confusion_matrix(y_test, preds[best_name])
im = axes[1].imshow(cm, cmap='Blues')
axes[1].set_title('Confusion matrix - ' + best_name.split('(')[0])
axes[1].set_xlabel('Predicted label')
axes[1].set_ylabel('True label')
for i in range(10):
    for j in range(10):
        axes[1].text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                     color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=axes[1])
plt.tight_layout()

# ---------------- 6. 错分样本分析 ----------------
# 找出被最优模型分错的测试样本，观察它们错在哪里
mis = np.where(preds[best_name] != y_test)[0]
print('错分样本数：{} / {}'.format(len(mis), len(y_test)))

fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for ax, k in zip(axes.ravel(), mis[:12]):
    ax.imshow(X_test[k].reshape(8, 8), cmap='gray_r')
    ax.set_title('true:%d pred:%d' % (y_test[k], preds[best_name][k]), fontsize=9)
    ax.axis('off')
plt.tight_layout()

# ---------------- 7. 单张样本概率演示 ----------------
# 查看某个测试样本被分到各类别的概率
k = np.random.RandomState(42).randint(len(X_test))
sample = X_test[k].reshape(1, -1)
model = models[best_name]
proba = model.predict_proba(sample)[0]
pred_label = model.predict(sample)[0]

print('真实标签：{}，预测标签：{}'.format(y_test[k], pred_label))
for c in np.argsort(proba)[::-1][:3]:
    print('类别 {}：概率 {:.4f}'.format(model.classes_[c], proba[c]))

fig, ax = plt.subplots(figsize=(2.5, 2.5))
ax.imshow(X_test[k].reshape(8, 8), cmap='gray_r')
ax.set_title('true:%d pred:%d' % (y_test[k], pred_label))
ax.axis('off')
plt.tight_layout()

plt.show()
