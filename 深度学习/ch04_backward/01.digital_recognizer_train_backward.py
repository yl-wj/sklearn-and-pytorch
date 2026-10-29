from pathlib import Path

from common.load_data import get_data
from two_layer_net import TwoLayerNet
import numpy as np
import matplotlib.pyplot as plt


x_train, x_test, y_train, y_test = get_data()
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

model = TwoLayerNet(input_size=x_train.shape[1], hidden_size=50, output_size=10)




#实现批量随机梯度下降训练
batch_size = 100
epochs = 10
learning_rate = 0.1
n = x_train.shape[0]
train_loss_list = []
train_acc_list = []
test_acc_list = []
iter_per_epoch = int(np.ceil(n / batch_size))
iterations = iter_per_epoch * epochs
for iteration in range(iterations):
    batch_mask = np.random.choice(n, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = y_train[batch_mask]
    grads = model.gradient(x_batch, t_batch)
    for key in model.params:
        model.params[key] -= learning_rate * grads[key]
    loss = model.loss(x_batch, t_batch)
    train_loss_list.append(loss)
    # 每完成一轮训练，分别计算训练集和测试集的准确率
    if (iteration + 1) % iter_per_epoch == 0:
        epoch = (iteration + 1) // iter_per_epoch
        train_acc = model.accuracy(x_train, y_train)
        train_acc_list.append(train_acc)
        print(f"第{epoch}轮训练的准确率: {train_acc:.4f}")
        test_acc = model.accuracy(x_test, y_test)
        test_acc_list.append(test_acc)
        print(f"第{epoch}轮测试的准确率: {test_acc:.4f}")
        print(f"第{epoch}轮训练的损失值: {loss:.4f}")


# 训练结束后，可视化损失和准确率
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 每次参数更新后的当前批次损失
iteration_axis = np.arange(1, len(train_loss_list) + 1)
axes[0].plot(iteration_axis, train_loss_list, color="tab:blue", linewidth=1)
axes[0].set_title("训练损失曲线")
axes[0].set_xlabel("迭代次数")
axes[0].set_ylabel("交叉熵损失")
axes[0].grid(alpha=0.3)

# 每轮训练结束时的准确率，用于比较训练效果和泛化表现
epoch_axis = np.arange(1, len(train_acc_list) + 1)
axes[1].plot(epoch_axis, train_acc_list, marker="o", label="训练集")
axes[1].plot(epoch_axis, test_acc_list, marker="s", linestyle="--", label="测试集")
axes[1].set_title("训练集与测试集准确率")
axes[1].set_xlabel("训练轮次（epoch）")
axes[1].set_ylabel("准确率")
axes[1].set_xticks(epoch_axis)
axes[1].set_ylim(0, 1)
axes[1].grid(alpha=0.3)
axes[1].legend()

fig.tight_layout()
output_path = Path(__file__).with_name("digital_recognizer_training.png")
fig.savefig(output_path, dpi=150)
print(f"训练结果图已保存至: {output_path}")
plt.show()
