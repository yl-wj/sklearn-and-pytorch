#手动构建神经网络
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.linear1 = nn.Linear(3, 4)
        self.linear2 = nn.Linear(4, 4)
        self.output = nn.Linear(4, 2)

        #初始化权重
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.kaiming_normal_(self.linear2.weight)


    def forward(self, x):
        a1 = self.linear1(x)
        z1 = torch.tanh(a1)
        a2 = self.linear2(z1)
        z2 = torch.relu(a2)
        a3 = self.output(z2)
        output = torch.softmax(a3, dim=1)

        return output



if __name__ == '__main__':
    model = Model().to('cuda')
    x = torch.randn((10, 3)).to('cuda')
    output = model.forward(x)
    print(output)

    #查看参数
    print(model.linear1.weight)
    print(model.linear1.bias)


    for param in model.parameters():
        print(param)


    for name, param in model.named_parameters():
        print(name, param)

    print(f"模型的参数字典\n", model.state_dict())


    from torchsummary import summary
    print(summary(model.to('cuda'), input_size=(3,), device='cuda'))

