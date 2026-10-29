from common.load_data import get_data
from two_layer_net import TwoLayerNet
import numpy as np
import matplotlib.pyplot as plt


x_train, x_test, y_train, y_test = get_data()
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

model = TwoLayerNet(input_size=x_train.shape[1], hidden_size=50, output_size=10)




#实现批量随机梯度下降训练
batch_size = 100
epochs = 10
learning_rate = 0.1
n = x_train.shape[0]
train_loss_list = []
train_acc_list = []
test_acc_list = []
iter_per_epoch = int(np.ceil(n / batch_size))
iterations = iter_per_epoch * epochs
for iteration in range(iterations):
    batch_mask = np.random.choice(n, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = y_train[batch_mask]
    grads = model.gradient(x_batch, t_batch)
    for key in model.params:
        model.params[key] -= learning_rate * grads[key]
    train_loss_list.append(model.loss(x_batch, t_batch))
    print(f"第{iteration+1}轮训练的损失值: {model.loss(x_batch, t_batch)}")
    #每一轮计算准确率
    if iteration % iter_per_epoch == 0:
        train_acc = model.accuracy(x_test, y_test)
        train_acc_list.append(train_acc)
        print(f"第{iteration+1}轮训练的准确率: {train_acc}")
        test_acc = model.accuracy(x_test, y_test)
        test_acc_list.append(test_acc)
        print(f"第{iteration+1}轮测试的准确率: {test_acc}")


