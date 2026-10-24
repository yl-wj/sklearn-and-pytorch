import numpy as np
from common.functions import sigmoid, softmax, cross_entropy_error

# 激活函数层
class Relu:
    # 初始化
    def __init__(self):
        # 用属性记录哪些x<=0
        self.mask = None
    # 前向传播
    def forward(self, x):
        self.mask = (x <= 0)
        y = x.copy()
        y[self.mask] = 0
        return y
    # 反向传播
    def backward(self, dy):
        dx = dy.copy()
        dx[self.mask] = 0
        return dx

class Sigmoid:
    # 初始化
    def __init__(self):
        self.y = None
    # 前向传播
    def forward(self, x):
        y = sigmoid(x)
        self.y = y
        return y
    # 反向传播
    def backward(self, dy):
        dx = dy * self.y * (1 - self.y)
        return dx

# 仿射层（线性层）
class Affine:
    # 初始化
    def __init__(self, W, b):
        # 权重和偏置参数
        self.W = W
        self.b = b
        # 保存参数的梯度
        self.dW = None
        self.db = None
        # 保存本层的输入X
        self.X = None
        self.x_shape = None
    # 前向传播
    def forward(self, x):
        self.x_shape = x.shape
        self.X = x.reshape(x.shape[0], -1)  # 转换为二维形式
        y = self.X @ self.W + self.b
        return y
    # 反向传播
    def backward(self, dy):
        # 计算输入X的梯度（为向下一层传递）
        dX = dy @ self.W.T
        # 计算参数的梯度
        self.dW = self.X.T @ dy
        self.db = np.sum(dy, axis=0)
        return dX.reshape(*self.x_shape)

# 输出层（Softmax+CrossEntropyLoss）
class SoftmaxWithLoss:
    # 初始化
    def __init__(self):
        self.y = None
        self.t = None
    # 前向传播（最终计算出损失值）
    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        loss = cross_entropy_error(self.y, self.t)
        return loss
    # 反向传播
    def backward(self, dy=1):
        n = self.t.shape[0]
        # t是独热编码
        if self.t.size == self.y.size:
            dx = self.y - self.t
        # t是顺序编码
        else:
            dx = self.y.copy()
            dx[np.arange(n), self.t] -= 1
        return dx / n