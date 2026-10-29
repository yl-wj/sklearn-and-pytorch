#!/usr/bin/env python
# coding: utf-8

# In[2]:


import matplotlib.pyplot as plt  #导入matplotlib库
import numpy as np  #导入numpy库
import pandas as pd  #导入pandas库
from sklearn import model_selection  #模型比较和选择包
from sklearn.metrics import confusion_matrix #计算混淆矩阵，主要来评估分类的准确性
from sklearn.metrics import accuracy_score #计算精度得分


# In[3]:


df = pd.read_csv(r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\knn\7_traffic.csv") #读取csv数据
df.head()  #展示前五行数据


# In[4]:


X = df.iloc[:,0:6]  #取df的前5列为X变量
y = df['traffic'] #设置y变量

# 把X、y转化为数组形式，以便于计算
X = np.array(X.values)  
y = np.array(y.values)


# In[5]:


from sklearn.model_selection import train_test_split  
#以25%的数据构建测试样本，剩余作为训练样本
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state =2)


# In[6]:


X_train.shape,X_test.shape,y_train.shape,y_test.shape


# In[7]:


from sklearn import neighbors  #导入近邻算法库
#定义一个knn算法分类器
knn = neighbors.KNeighborsClassifier(n_neighbors = 5, weights='distance')
knn.fit(X_train, y_train)  #进行训练


# In[8]:


y_pred_knn = knn.predict(X_test)
y_pred_knn


# In[9]:


accuracy_score(y_test, y_pred_knn)  #计算准确率


# In[10]:


confusion_matrix(y_true=y_test, y_pred=y_pred_knn)  #计算混淆矩阵


# In[14]:


knn1 = neighbors.KNeighborsClassifier(n_neighbors =15, weights='distance')
knn1.fit(X_train, y_train)
y_pred_knn1 = knn1.predict(X_test)


# In[15]:


accuracy_score(y_test, y_pred_knn1)  #计算准确率


# In[16]:


confusion_matrix(y_true=y_test, y_pred=y_pred_knn1)  #计算混淆矩阵


# In[17]:


knn2 = neighbors.KNeighborsClassifier(n_neighbors =15, metric='cosine',weights='distance')
knn2.fit(X_train, y_train)


# In[18]:


y_pred_knn2 = knn2.predict(X_test)


# In[22]:


accuracy_score(y_test, y_pred_knn2)  #计算准确率


# In[21]:


confusion_matrix(y_true=y_test, y_pred=y_pred_knn2)  #计算混淆矩阵

