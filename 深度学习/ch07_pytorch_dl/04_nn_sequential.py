import torch.nn as nn
import torch


x = torch.randn(10, 3)
print(x)


model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),
    nn.Linear(4, 4),
    nn.ReLU(),
    nn.Linear(4, 2),
    nn.Softmax(dim=1)
)

#参数初始化

def init(layer):
    if isinstance(layer,nn.Linear):
        nn.init.xavier_uniform_(layer.weight)


model.apply(init)



y = model(x)
print(y)