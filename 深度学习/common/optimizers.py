import numpy as np

# 随机梯度下降
class SGD:
    # 初始化
    def __init__(self, lr=0.1):
        self.lr = lr
    # 更新参数，传入参数和梯度字典
    def update(self, params, grads):
        for key in params.keys():
            params[key] -= self.lr * grads[key]
# 动量法
class Momentum:
    # 初始化
    def __init__(self, lr=0.1, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None
    # 更新参数
    def update(self, params, grads):
        # 初始化v
        if self.v is None:
            self.v = {}
            for key, value in params.items():
                self.v[key] = np.zeros_like(value)
        # 按公式更新所有参数
        for key in params.keys():
            # 累加v
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            # 更新参数
            params[key] += self.v[key]

# AdaGrad
class AdaGrad:
    def __init__(self, lr=0.1):
        self.lr = lr
        self.h = None
    def update(self, params, grads):
        # 初始化h
        if self.h is None:
            self.h = {}
            for key, value in params.items():
                self.h[key] = np.zeros_like(value)
        # 更新参数
        for key in params.keys():
            self.h[key] += grads[key] * grads[key]
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + 1e-7)

# RMSProp
class RMSProp:
    def __init__(self, lr=0.1, decay=0.9):
        self.lr = lr
        self.decay = decay
        self.h = None
    def update(self, params, grads):
        if self.h is None:
            self.h = {}
            for key, value in params.items():
                self.h[key] = np.zeros_like(value)
        # 更新参数
        for key in params.keys():
            self.h[key] *= self.decay
            self.h[key] += (1 - self.decay) * grads[key] * grads[key]
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + 1e-7)

# Adam
class Adam:
    def __init__(self, lr=0.1, alpha1=0.9, alpha2=0.999):
        self.lr = lr
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.v = None
        self.h = None
        self.iter = 0
    def update(self, params, grads):
        # 初始化 v、h
        if self.v is None:
            self.v, self.h = {}, {}
            for key, value in params.items():
                self.v[key] = np.zeros_like(value)
                self.h[key] = np.zeros_like(value)
        # 迭代次数 +1
        self.iter += 1
        # 计算按照轮次调整之后的学习率
        lr_t = self.lr * np.sqrt(1 - self.alpha2 ** self.iter) / (1 - self.alpha1 ** self.iter)
        # 更新参数
        for key in params.keys():
            # self.v[key] = self.alpha1 * self.v[key] + (1 - self.alpha1) * grads[key]
            # self.h[key] = self.alpha2 * self.h[key] + (1 - self.alpha2) * (grads[key] ** 2)
            self.v[key] += (1 - self.alpha1) * (grads[key] - self.v[key])
            self.h[key] += (1 - self.alpha2) * (grads[key] ** 2 - self.h[key])
            params[key] -= lr_t * self.v[key] / (np.sqrt(self.h[key]) + 1e-7)