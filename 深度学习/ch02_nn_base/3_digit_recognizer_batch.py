import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split    # 切分数据集
from sklearn.preprocessing import MinMaxScaler  # 归一化
from common.functions import sigmoid, softmax   # 激活函数

# 获取数据
def get_data():
    # 1. 加载数据集
    dataset = pd.read_csv("../data/train.csv")
    # 2. 划分数据集
    X = dataset.drop("label", axis=1)
    y = dataset["label"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    # 3. 特征工程（归一化）
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_test, y_test

# 初始化神经网络模型
def init_network():
    # 从文件加载模型参数
    network = joblib.load("../data/nn_sample")
    return network

# 前向传播
def forward(network, x):
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    # print(w1.shape)
    # print(w2.shape)
    # print(w3.shape)
    # print(b1.shape)
    # print(b2.shape)
    # print(b3.shape)
    # 按层依次传递
    # 第一层
    a1 = x @ w1 + b1
    z1 = sigmoid(a1)    # 激活函数
    # 第二层
    a2 = z1 @ w2 + b2
    z2 = sigmoid(a2)
    # 输出层
    a3 = z2 @ w3 + b3
    y = softmax(a3)
    return y

# 主流程
# 1. 获取测试数据
x, y = get_data()
print(x[0])

# 2. 加载模型
network = init_network()

#定义变量
n = x.shape[0]
batch = 100
acc_count = 0
#批量处理
for i in range(0, n, batch):
    batch_x = x[i:i+batch, :]
    batch_y = forward(network, batch_x)
    acc_count += np.sum(np.argmax(batch_y, axis=1) == y[i:i+batch])


#计算准确率
acc = acc_count / n
print(acc)




