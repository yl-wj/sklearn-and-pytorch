import torch
import matplotlib.pyplot as plt

# 定义数据
x = torch.linspace(-10, 10, 1000, requires_grad=True)
# y = x.sigmoid()
y = torch.sigmoid(x)

# 利用反向传播计算梯度，得到导数值
y.sum().backward()

# 画图
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# 1. 原函数
ax[0].plot(x.data, y.data, color='purple')
ax[0].set_title('sigmoid(x)')
# 画出参考线
ax[0].axhline(0.5, color='gray', alpha=0.7, linewidth=1)
ax[0].axhline(1.0, color='gray', alpha=0.7, linewidth=1)

ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].spines['left'].set_position("zero")
ax[0].spines['bottom'].set_position("zero")

# 2. 导函数
ax[1].plot(x.data, x.grad, color='purple')
ax[1].set_title("sigmoid'(x)")

ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].spines['left'].set_position("zero")
ax[1].spines['bottom'].set_position("zero")

plt.show()