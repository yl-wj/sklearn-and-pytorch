import torch
import torch.optim  as optimizers
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    x0 = x[0]
    x1 = x[1]

    return 0.05*x0**2 + x1**2


def grad_f(x, optimizer,iterations=500):
    x0_list = []
    x1_list = []
    y_list = []

    for i in range(iterations):
        x0_list.append(x[0].detach().numpy().copy())
        x1_list.append(x[1].detach().numpy().copy())
        y = f(x)
        y_list.append(y.item())
        y.backward()
        optimizer.step()
        optimizer.zero_grad()
    return x0_list,x1_list,y_list


#测试
x = torch.tensor([2.0,4], requires_grad=True)
#
optimizer = optimizers.SGD([x],lr=0.1,momentum=0)
x0_list,x1_list,y_list = grad_f(x, optimizer)

# 带动量：使用相同的初始值、学习率和默认迭代次数
x_momentum = torch.tensor([2.0,4], requires_grad=True)
optimizer_momentum = optimizers.SGD([x_momentum], lr=0.01, momentum=0.9)
x0_momentum_list, x1_momentum_list, y_momentum_list = grad_f(
    x_momentum, optimizer_momentum
)

# 生成目标函数的三维曲面
x0_grid = np.linspace(-3, 3, 120)
x1_grid = np.linspace(-5, 5, 120)
X0, X1 = np.meshgrid(x0_grid, x1_grid)
Z = f([X0, X1])

# 并排比较不带动量和带动量的迭代轨迹
fig = plt.figure(figsize=(14, 6))
comparisons = [
    ('SGD (momentum=0)', x0_list, x1_list, y_list, 'tab:blue'),
    ('SGD (momentum=0.9)', x0_momentum_list, x1_momentum_list,
     y_momentum_list, 'tab:red'),
]

for i, (title, x0_history, x1_history, y_history, color) in enumerate(
    comparisons, start=1
):
    ax = fig.add_subplot(1, 2, i, projection='3d')
    ax.plot_surface(X0, X1, Z, cmap='viridis', alpha=0.3,
                    edgecolor='none')
    ax.plot(x0_history, x1_history, y_history, 'o-', color=color,
            markersize=2, linewidth=2, label='Trajectory')
    ax.scatter(x0_history[0], x1_history[0], y_history[0],
               color='orange', s=60, label='Start')
    ax.scatter(0, 0, 0, color='black', marker='*', s=100,
               label='Minimum (0, 0, 0)')
    ax.set_xlabel('$x_0$')
    ax.set_ylabel('$x_1$')
    ax.set_zlabel('$f(x_0, x_1)$')
    ax.set_title(title)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-5, 5)
    ax.set_zlim(0, 26)
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc='upper left', fontsize=8)

fig.suptitle('SGD vs. Momentum: $f(x_0, x_1) = 0.05x_0^2 + x_1^2$')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()
