#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import matplotlib.pyplot as plt
#from sklearn.datasets import fetch_mldata
# modify by jiang
from sklearn.datasets import fetch_openml
import numpy as np
from sklearn.neural_network import MLPClassifier
# modify by jiang
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state
from sklearn.model_selection import train_test_split
#加载MNIST手写数字数据集
mnist = fetch_openml('mnist_784')

mnist


# In[ ]:


print('样本数量：{}, 样本特征数：{}'.format(mnist.data.shape[0],
                                 mnist.data.shape[1]))


# In[ ]:


X = mnist.data/255.
y = mnist.target


# In[ ]:


#random_state = check_random_state(0)
#permutation = random_state.permutation(X.shape[0])
#X = X[permutation]
#y = y[permutation]
#X = X.reshape((X.shape[0],-1))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size = 5000, test_size=1000,random_state=62)


# In[ ]:


#scaler = StandardScaler()
#X_train = scaler.fit_transform(X_train)
#X_test = scaler.transform(X_test)


# In[ ]:


mlp_hw = MLPClassifier(solver='lbfgs',hidden_layer_sizes=[100,100],
                       activation='relu', alpha = 1e-5,random_state=62)
mlp_hw.fit(X_train,y_train)
print('测试数据集得分：{:.2f}%'.format(mlp_hw.score(X_test,y_test)*100))


# In[ ]:


fig, axes = plt.subplots(4, 4)
# use global min / max to ensure all weights are shown on the same scale
vmin, vmax = mlp_hw.coefs_[0].min(), mlp_hw.coefs_[0].max()
for coef, ax in zip(mlp_hw.coefs_[0].T, axes.ravel()):
    ax.matshow(coef.reshape(28, 28), cmap=plt.cm.gray, vmin=.5 * vmin,
               vmax=.5 * vmax)
    ax.set_xticks(())
    ax.set_yticks(())

plt.show()


# In[ ]:


from PIL import Image


# In[ ]:


image=Image.open(r'E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\BP神经网络\9.png').convert('F')
image=image.resize((28,28))


# In[ ]:


image.show()


# In[ ]:


arr=[]
for i in range(28):
    for j in range(28):
        pixel = float(image.getpixel((j,i)))/255.
        #pixel = float(image.getpixel((j,i)))/255.

        arr.append(pixel)
arr1 = np.array(arr).reshape(1,-1)

print('图片中的数字是:{}'.format(mlp_hw.predict(arr1)[0]))


# In[ ]:





# In[ ]:



