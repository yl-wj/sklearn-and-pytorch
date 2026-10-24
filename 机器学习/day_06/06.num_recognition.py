#手写数字识别

from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from pathlib import Path
import pandas as pd
#确保文字正确显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

#读取数据
data = pd.read_csv(r"D:\文件\大模型学习笔记\机器学习\data\train.csv")
print(data.head())

#展示一张图片

#：取出第 13 条数据的所有像素值，转换成 NumPy 数组，赋值给 image
image = data.iloc[12, 1:].values.reshape(28, 28)
plt.imshow(image, cmap='gray')
plt.title(f'真实标签：{data.iloc[12, 0]}')
plt.show()



#数据清洗
data.dropna(inplace=True)
#数据可视化
print(data.info())

#划分测试集和训练集
x_train, x_test, y_train, y_test = train_test_split(data.drop(columns=['label']), data['label'], test_size=0.3, random_state=42)

#归一化处理
scaler = MinMaxScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#模型训练
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
print(model.score(x_test, y_test))
#模型评估
y_pred = model.predict(x_test)

# 结果可视化：运行后弹出图窗，同时将图片保存到脚本旁的文件夹
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
output_dir = Path(__file__).resolve().parent / 'num_recognition_results'
output_dir.mkdir(exist_ok=True)

# 将归一化后的像素还原为原始灰度值，再恢复成 28×28 的数字图片
image_side = int(np.sqrt(x_test.shape[1]))
if image_side * image_side != x_test.shape[1]:
    raise ValueError('像素列数不是完全平方数，无法恢复为正方形图片。')
test_images = scaler.inverse_transform(x_test).reshape(-1, image_side, image_side)
true_labels = y_test.to_numpy()
confidence = model.predict_proba(x_test).max(axis=1)
correct = y_pred == true_labels


def plot_digit_samples(indices, title, filename, columns=4):
    """显示测试图片；绿色标题表示正确，红色标题表示误判。"""
    rows = (len(indices) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * 2.6, rows * 2.7),
        squeeze=False, constrained_layout=True
    )
    for ax in axes.ravel():
        ax.axis('off')
    for ax, index in zip(axes.ravel(), indices):
        ax.imshow(test_images[index], cmap='gray', vmin=0, vmax=255)
        ax.set_title(
            f'真实：{true_labels[index]}  预测：{y_pred[index]}\n'
            f'预测概率：{confidence[index]:.1%}',
            color='#15803d' if correct[index] else '#dc2626', fontsize=11
        )
    fig.suptitle(title, fontsize=16)
    fig.savefig(output_dir / filename, dpi=160, facecolor='white')


# 1. 固定随机种子抽取测试样本，便于重复运行时对比结果
rng = np.random.default_rng(42)
sample_indices = rng.choice(len(y_pred), size=min(16, len(y_pred)), replace=False)
plot_digit_samples(
    sample_indices, f'测试集预测样例｜整体准确率 {correct.mean():.2%}',
    '01_prediction_samples.png'
)

# 2. 展示模型预测概率最高的误判样本，观察哪些数字容易被混淆
wrong_indices = np.flatnonzero(~correct)
if len(wrong_indices):
    selected_errors = wrong_indices[np.argsort(-confidence[wrong_indices])[:12]]
    plot_digit_samples(
        selected_errors, f'误判样例｜测试集共 {len(wrong_indices)} 个错误（按预测概率降序）',
        '02_misclassified_samples.png'
    )
else:
    # 避免上次运行的误判图片被误认为是本次结果
    (output_dir / '02_misclassified_samples.png').unlink(missing_ok=True)
    print('测试集全部预测正确，没有误判样例。')

# 3. 混淆矩阵查看误判流向；每类召回率表示该数字的测试样本中识别正确的比例
classes = model.classes_
cm = confusion_matrix(true_labels, y_pred, labels=classes)
class_counts = cm.sum(axis=1)
recall = np.divide(
    cm.diagonal(), class_counts,
    out=np.zeros(len(classes), dtype=float), where=class_counts != 0
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
ConfusionMatrixDisplay(cm, display_labels=classes).plot(
    ax=axes[0], cmap='Blues', colorbar=False, values_format='d'
)
axes[0].set(title='测试集混淆矩阵', xlabel='预测数字', ylabel='真实数字')
bars = axes[1].bar(np.arange(len(classes)), recall * 100, color='#3b82f6')
axes[1].set_xticks(np.arange(len(classes)), labels=classes)
axes[1].set(
    title='各数字的识别正确率（召回率）', xlabel='真实数字',
    ylabel='识别正确的比例（%）', ylim=(0, 110)
)
axes[1].bar_label(bars, labels=[f'{value:.1%}' for value in recall], fontsize=9)
axes[1].grid(axis='y', alpha=0.2)
axes[1].set_axisbelow(True)
fig.savefig(output_dir / '03_classification_metrics.png', dpi=160, facecolor='white')

print(f'测试样本：{len(y_pred)}，预测正确：{correct.sum()}，预测错误：{(~correct).sum()}')
print(f'可视化图片已保存到：{output_dir}')
plt.show()









