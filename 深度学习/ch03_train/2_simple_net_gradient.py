import numpy as np
from common.gradient import numerical_diff

from common.functions import softmax,cross_entropy_error

class SimpleNet:
    def __init__(self):
        self.W = np.random.randn(2,3)


    def forward(self,X):
        value = X @ self.W
        y = softmax(value)
        return y


    def loss(self,X,t):
        y = self.forward(X)
        return cross_entropy_error(y,t)

if __name__ == '__main__':
    net = SimpleNet()
    X = np.array([[0,1],[1,0],[0,0],[1,1]])
    t = np.array([[0,1,0],[0,0,1],[0,0,1],[1,0,0]])
    #计算损失函数对权重W的梯度
    w_fun = lambda W: net.loss(X,t)
    dw = numerical_diff(w_fun,net.W)
    print(f"dw: {dw}")

    print(f"net.W: {net.W}")
    print(f"net.forward(X): {net.forward(X)}")
    print(f"net.loss(X,t): {net.loss(X,t)}")
