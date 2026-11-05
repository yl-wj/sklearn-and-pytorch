import torch
import torch.optim  as optimizers
import numpy as np
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR, MultiStepLR
def f(x):
    x0 = x[0]
    x1 = x[1]

    return 0.05*x0**2 + x1**2


def grad_f(x, optimizer,iterations=500,scheduler:StepLR=None):
    x0_list = []
    x1_list = []
    y_list = []
    lr_list = []

    for i in range(iterations):
        x0_list.append(x[0].detach().numpy().copy())
        x1_list.append(x[1].detach().numpy().copy())
        y = f(x)
        y_list.append(y.item())
        y.backward()
        optimizer.step()
        optimizer.zero_grad()
        if scheduler is not None:
            scheduler.step()
            lr_list.append(optimizer.param_groups[0]['lr'])

    return x0_list,x1_list,y_list,lr_list
#测试
x = torch.tensor([2.0,4], requires_grad=True)
#定义超参数
lr = 0.9
iterations = 500

optimizer = optimizers.SGD([x],lr=lr,momentum=0)
scheduler = MultiStepLR(optimizer, milestones=[10,50,100,200,250],  gamma=0.7)

x0_list,x1_list,y_list,lr_list = grad_f(x, optimizer,iterations=iterations,scheduler=scheduler)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 生成目标函数的等高线网格，范围覆盖已有的下降轨迹和原点
x0_limit = max(3.0, float(np.max(np.abs(x0_list))) * 1.2)
x1_limit = max(1.0, float(np.max(np.abs(x1_list))) * 1.2)
x0_grid = np.linspace(-x0_limit, x0_limit, 400)
x1_grid = np.linspace(-x1_limit, x1_limit, 400)
X0, X1 = np.meshgrid(x0_grid, x1_grid)
Z = f([X0, X1])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# 左图：灰色等高线和红色梯度下降轨迹
levels = np.linspace(0.1, np.sqrt(Z.max()), 30) ** 2
axes[0].contour(X0, X1, Z, levels=levels, colors='gray', linewidths=1.2)
axes[0].plot(x0_list, x1_list, color='red', linewidth=1.5)
axes[0].set_title('梯度下降过程')
axes[0].set_xlabel('$x_0$')
axes[0].set_ylabel('$x_1$')
axes[0].set_xlim(-x0_limit, x0_limit)
axes[0].set_ylim(-x1_limit, x1_limit)

# 右图：lr_list 记录调度后的学习率，补上第 0 次迭代的初始值
lr_history = [lr] + lr_list
iteration_steps = np.arange(len(lr_history))
axes[1].step(iteration_steps, lr_history, where='post',
             color='black', linewidth=1.5)
axes[1].set_title('学习率衰减')
axes[1].set_xlabel('迭代次数')
axes[1].set_ylabel('学习率')
axes[1].set_ylim(0, lr * 1.05)

plt.tight_layout()
plt.show()