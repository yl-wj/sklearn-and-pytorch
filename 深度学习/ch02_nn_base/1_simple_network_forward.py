import numpy as np
from common.functions import sigmoid, identity

# 初始化神经网络
def init_network():
    network = {}
    # 第一层权重(2×3)和偏置(3,)
    network['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    network['b1'] = np.array([0.1, 0.2, 0.3])
    # 第二层权重(3×2)和偏置(2,)
    network['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    network['b2'] = np.array([0.1, 0.2])
    # 第三层权重(2×2)和偏置(2,)
    network['W3'] = np.array([[0.1, 0.3], [0.2, 0.4]])
    network['b3'] = np.array([0.1, 0.2])
    return network

# 前向传播
def forward(network, x):
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    # 按层依次传递
    # 第一层
    a1 = x @ w1 + b1
    z1 = sigmoid(a1)    # 激活函数
    # 第二层
    a2 = z1 @ w2 + b2
    z2 = sigmoid(a2)
    # 输出层
    a3 = z2 @ w3 + b3
    y = identity(a3)
    return y

# 测试主流程
# 1. 定义数据（特征）
x = np.array([[1.0, 0.5], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0]])

# 2. 定义模型（神经网络）
network = init_network()

# 3. 前向传播（预测）
y = forward(network, x)

print(y)