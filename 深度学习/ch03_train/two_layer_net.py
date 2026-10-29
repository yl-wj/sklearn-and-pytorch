import numpy as np
from common.functions import sigmoid, softmax, cross_entropy_error
from common.gradient import numerical_gradient

# 自定义两层神经网络类
class TwoLayerNet:
    # 初始化
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}
        self.params['W1'] = np.random.randn(input_size, hidden_size) * weight_init_std
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = np.random.randn(hidden_size, output_size) * weight_init_std
        self.params['b2'] = np.zeros(output_size)
    # 前向传播（预测）
    def forward(self, X):
        W1, W2, b1, b2 = self.params['W1'], self.params['W2'], self.params['b1'], self.params['b2']
        # 第一层传递
        a1 = X @ W1 + b1
        z1 = sigmoid(a1)
        # 第二层传递
        a2 = z1 @ W2 + b2
        y = softmax(a2)
        return y
    # 计算损失
    def loss(self, X, t):
        y = self.forward(X) # 预测输出
        loss_value = cross_entropy_error(y, t)  # 计算交叉熵损失
        return loss_value
    # 评估指标：计算准确率
    def accuracy(self, X, t):
        y_proba = self.forward(X)
        # 将预测概率分布转换为预测分类号
        y_pred = np.argmax(y_proba, axis=1)
        # 叠加分类正确的个数
        acc_cnt = np.sum(y_pred == t)
        return acc_cnt / X.shape[0]
    # 计算所有参数的梯度
    def gradient_numerical(self, X, t):
        # 定义目标函数（损失函数）
        loss_f = lambda _: self.loss(X, t)
        # 计算每个参数的梯度，保存到字典中
        grads = {}
        for key in self.params.keys():
            grads[key] = numerical_gradient(loss_f, self.params[key])
        return grads



