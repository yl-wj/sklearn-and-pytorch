# 中心差分，返回函数在某点处的导数值
import numpy as np

# 中心差分，返回函数在某点处的导数值
def numerical_diff(f, x):
    h = 1e-2
    return (f(x+h) - f(x-h))/(2*h)

# 利用数值微分计算梯度向量，x为向量
def _numerical_gradient(f, x):
    h = 1e-4
    # 定义要计算返回的梯度向量，形状与x相同
    grad = np.zeros_like(x)
    # 遍历向量x中的每个自变量xi，计算偏导数
    for i in range(x.size):
        # 保存当前自变量的值
        tmp = x[i]
        # 对自变量增加一个微小量
        x[i] = tmp + h
        fxh1 = f(x)
        # 对自变量减少一个微小量
        x[i] = tmp - h
        fxh2 = f(x)
        # 中心差分计算偏导数
        grad[i] = (fxh1 - fxh2) / (2*h)
        # 恢复自变量的值
        x[i] = tmp
    return grad

# 利用数值微分计算梯度，X可以是 N×m 的矩阵，也可以是m维向量
def numerical_gradient(f, X):
    # 如果是一维，就直接调用内部函数
    if X.ndim == 1:
        return _numerical_gradient(f, X)
    else:
        grad = np.zeros_like(X)
        # 遍历 X 中的每一行向量
        for i, x in enumerate(X):
            grad[i] = _numerical_gradient(f, x)
        return grad

# 梯度下降法
def gradient_descent(f, init_x, lr=0.01, iterations=100):
    i = 0
    x_history = []
    while i < iterations :
        x_history.append(init_x.copy())

        init_x = init_x - lr * numerical_gradient(f, init_x)
        i += 1
        print(f"i: {i}, init_x: {init_x}")

    return init_x,np.array(x_history)


