import numpy as np
import matplotlib.pyplot as plt
from common.optimizers import *
from collections import OrderedDict

# 定义目标函数 f(x, y) = x^2 / 20 + y^2
def f(x, y):
    return x ** 2 / 20 + y ** 2

# 求梯度函数，返回梯度向量
def grad_f(x, y):
    return x / 10, 2 * y

# 定义初始参数（点坐标）
init_p = (-7.0, 2.0)

# 定义参数和梯度字典
params, grads = {}, {}

# 定义优化器列表（有序字典）
optimizers = OrderedDict()
optimizers['SGD'] = SGD(lr=0.9)
optimizers['Momentum'] = Momentum(lr=0.11, momentum=0.85)
optimizers['AdaGrad'] = AdaGrad(lr=1.5)
optimizers['Adam'] = Adam(lr=0.5, alpha1=0.5)

iterations = 300
idx = 1
for key in optimizers.keys():
    x_hist = []
    y_his = []
    params['x'] = init_p[0]
    params['y'] = init_p[1]
    #循环迭代
    for i in range(iterations):
        #计算梯度

        x_hist.append(params['x'])
        y_his.append(params['y'])
        grads['x'], grads['y'] = grad_f(params['x'], params['y'])
        #更新参数
        optimizers[key].update(params, grads)

    #画出等高线
    x = np.arange(-10, 10, 0.01)
    y = np.arange(-5, 5, 0.01)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    plt.subplot(2,2,idx)
    idx += 1
    plt.contour(X, Y, Z)
    #画出最小值点
    plt.plot(0, 0,0, '+', color='blue')
    #画出迭代路径
    plt.plot(x_hist, y_his, marker='o', color='red',label=key,markersize=2)
    plt.title(key)


plt.show()

