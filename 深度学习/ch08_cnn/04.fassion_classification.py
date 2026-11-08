import torch
import torchvision
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd

#从文件读取数据
train_data = pd.read_csv(r"D:\文件\大模型学习笔记\深度学习\data\fashion-mnist_train.csv")
test_data = pd.read_csv(r"D:\文件\大模型学习笔记\深度学习\data\fashion-mnist_test.csv")
x_train = train_data.drop(columns=['label'])
y_train = train_data['label']
x_test = test_data.drop(columns=['label'])
y_test = test_data['label']


# print(train_data.head())
# print(train_data.shape)


#转化为tensor形式
x_train = torch.tensor(x_train.values,dtype=torch.float32).reshape(-1,1,28,28)
x_test = torch.tensor(x_test.values,dtype=torch.float32).reshape(-1,1,28,28)
y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

#展示第一张图
plt.imshow(x_train[0].squeeze().numpy(),cmap='gray')
plt.show()
print(y_train[0])


#构建数据集
train_dataset = TensorDataset(x_train,y_train)
test_dataset = TensorDataset(x_test,y_test)



#构建模型
model = nn.Sequential(
    nn.Conv2d(1,6,kernel_size=5,stride=1,padding=2),
    nn.ReLU(),
    nn.AvgPool2d(kernel_size=2,stride=2),
    nn.Conv2d(6,16,kernel_size=5,stride=1,padding=0),
    nn.ReLU(),
    nn.AvgPool2d(kernel_size=2,stride=2),
    nn.Flatten(),
    nn.Linear(in_features=400,out_features=120),
    nn.ReLU(),
    nn.Linear(in_features=120,out_features=84),
    nn.ReLU(),
    nn.Linear(in_features=84,out_features=10),
)
#均匀分布在 [0, 1) 区间内的随机数
x = torch.rand(1,1,28,28)
for layer in model:
    x = layer(x)
    print(x.shape)

#初始化相关参数
# def init_weights(layer):
#     if type(layer) == nn.Conv2d or type(layer) == nn.Linear:
#         torch.nn.init.xavier_normal_(layer.weight)
#
# model.apply(init_weights)

#定义设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

#定义超参数
lr = 0.01
epochs = 40
batch_size = 256

#创建数据加载器

train_loader = DataLoader(dataset=train_dataset,batch_size=batch_size,shuffle=True)
test_loader = DataLoader(dataset=test_dataset,batch_size=batch_size,shuffle=False)


#损失函数和优化器
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(),lr=lr,weight_decay=0.1)

#模型训练

#记录每轮训练和验证的损失、准确率
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

for epoch in range(epochs):
    model.train()
    loss_train = 0
    train_acc_num = 0

    for step,(X,y) in enumerate(train_loader):
        X = X.to(device)
        y = y.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred,y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        loss_train += loss.item() * X.shape[0]
        y_pred = y_pred.argmax(dim=1)
        train_acc_num += (y_pred.eq(y)).sum().item()
    this_train_acc = train_acc_num / len(train_dataset)
    this_train_loss = loss_train / len(train_dataset)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {this_train_loss:.4f}, Acc: {this_train_acc:.4f}")

    train_losses.append(this_train_loss)
    train_accuracies.append(this_train_acc)

    #验证集评估
    model.eval()
    loss_val = 0
    val_acc_num = 0
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            loss_val += loss.item() * X.shape[0]
            val_acc_num += (y_pred.argmax(dim=1).eq(y)).sum().item()

    this_val_loss = loss_val / len(test_dataset)
    this_val_acc = val_acc_num / len(test_dataset)
    val_losses.append(this_val_loss)
    val_accuracies.append(this_val_acc)
    print(f"Validation Loss: {this_val_loss:.4f}, Acc: {this_val_acc:.4f}")



#训练集和验证集可视化
epoch_range = range(1, epochs + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(epoch_range, train_losses, label='Train')
axes[0].plot(epoch_range, val_losses, label='Validation')
axes[0].set_title('Loss')
axes[0].set_ylabel('Loss')

axes[1].plot(epoch_range, train_accuracies, label='Train')
axes[1].plot(epoch_range, val_accuracies, label='Validation')
axes[1].set_title('Accuracy')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0, 1)

for ax in axes:
    ax.set_xlabel('Epoch')
    ax.set_xticks(epoch_range)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
