import numpy as np
from common.functions import sigmoid, softmax, cross_entropy_error
from common.gradient import numerical_gradient
from common.layers import *
from collections import OrderedDict     # 有序字典

# 自定义两层神经网络类
class TwoLayerNet:
    # 初始化
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}
        self.params['W1'] = np.random.randn(input_size, hidden_size) * weight_init_std
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = np.random.randn(hidden_size, output_size) * weight_init_std
        self.params['b2'] = np.zeros(output_size)
        # 定义神经网络中的所有层
        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])
        self.lastLayer = SoftmaxWithLoss()

    # 前向传播（预测）
    def forward(self, x):
        # 遍历所有层，调用forward方法
        for layer in self.layers.values():
            x = layer.forward(x)
        return x
    # 计算损失
    def loss(self, X, t):
        y = self.forward(X) # 预测输出
        return self.lastLayer.forward(y, t)
    # 评估指标：计算准确率
    def accuracy(self, X, t):
        y = self.forward(X)
        # 将预测输出得分转换为预测分类号
        y_pred = np.argmax(y, axis=1)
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
    # 利用反向传播算法计算梯度
    def gradient(self, X, t):
        # 前向传播，计算损失
        self.loss(X, t)
        # 反向传播
        reversed_layers = list( self.layers.values() )
        reversed_layers.reverse()
        # dy = 1
        dy = self.lastLayer.backward()
        for layer in reversed_layers:
            dy = layer.backward(dy)
        # 提取各层参数的梯度值，写入字典
        grads = {}
        grads['W1'], grads['b1'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W2'], grads['b2'] = self.layers['Affine2'].dW, self.layers['Affine2'].db
        return grads