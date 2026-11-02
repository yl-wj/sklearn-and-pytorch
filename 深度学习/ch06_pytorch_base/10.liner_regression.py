import torch
import matplotlib.pyplot as plt
from pathlib import Path
from torch import nn,optim
from torch.utils.data import TensorDataset, DataLoader


#定义数据集
x = torch.randn(100, 1)
w = torch.tensor(1.5)
b = torch.tensor(2.5)
#定义噪音
noisy = torch.randn(100,1)*0.3


y = w*x + b + noisy

#定义数据集
dataset = TensorDataset(x,y)
dataloader = DataLoader(dataset=dataset, batch_size=10, shuffle=True)

#定义模型
model  = nn.Linear(1,1)
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

#模型训练
epochs = 100
loss_history = []

for epoch in range(epochs):
    epoch_loss = 0.0

    for x_train,y_train in dataloader:
        #前向传播
        y_pred = model(x_train)
        loss = loss_fn(y_pred, y_train)
        loss.backward()
        optimizer.step()
        #正常pytorch的优化器需要手动清空梯度，否则会累加
        optimizer.zero_grad()
        #记录每个批次的损失，按样本数累加
        epoch_loss += loss.item() * x_train.size(0)

    loss_history.append(epoch_loss / len(dataset))


#打印参数
print(f"权重为：{model.weight}")
print(f"偏置为：{model.bias}")


#绘制训练效果
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

with torch.no_grad():
    #按从小到大的顺序取点，绘制拟合直线
    x_line = torch.linspace(x.min().item(), x.max().item(), 100).reshape(-1, 1)
    y_line = model(x_line)
    y_true = w * x_line + b

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

#损失曲线
ax1.plot(range(1, epochs + 1), loss_history, color='tab:blue')
ax1.set_title('训练损失曲线')
ax1.set_xlabel('训练轮次（Epoch）')
ax1.set_ylabel('每轮平均 MSE（对数刻度）')
ax1.set_yscale('log')
ax1.grid(alpha=0.3)

#训练样本、真实直线和拟合直线
ax2.scatter(x.numpy().ravel(), y.numpy().ravel(), alpha=0.6, label='训练样本')
ax2.plot(x_line.numpy().ravel(), y_true.numpy().ravel(), 'k--', label='真实直线')
ax2.plot(x_line.numpy().ravel(), y_line.numpy().ravel(), color='tab:orange',
         label=f'拟合直线：y = {model.weight.item():.4f}x {model.bias.item():+.4f}')
ax2.set_title('训练后的拟合效果')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(Path(__file__).with_name('10.liner_regression_training.png'), dpi=150)
plt.show()



