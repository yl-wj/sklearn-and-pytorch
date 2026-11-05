import torch
from torch import nn, optim



#定义模型
class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.liner1 = nn.Linear(5, 3)
        self.liner1.weight.data = torch.tensor([[0.1, 0.2, 0.3],
                                               [0.4, 0.5, 0.6],
                                               [0.7, 0.8, 0.9],
                                                [1.0,1.2,1.1],
                                                [1.3,1.4,1.5],
                                               ]).T

        self.liner1.bias.data = torch.tensor([1.0, 2.0, 3.0])

    def forward(self, x):
        return self.liner1(x)





#构造数据
X = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                 [6.0, 7.0, 8.0, 9.0, 10.0]])

y_true = torch.zeros(2, 3)
print(y_true)

model = Model()

loss = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1,momentum=0.5)

y_pred = model(X)
print(y_pred)

#计算损失
loss_val = loss(y_pred, y_true)
print(loss_val)


#反向传播
loss_val.backward()

for name, param in model.named_parameters():
    print(name)
    print(param)
    print(param.grad)


#更新参数
optimizer.step()

#清空梯度
optimizer.zero_grad()


for name, param in model.named_parameters():
    print(name)
    print(param)
    print(param.grad)