import matplotlib.pyplot as plt  #导入matplotlib库
import numpy as np  #导入numpy库
import pandas as pd  #导入pandas库

df = pd.read_csv(r'E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\贝叶斯分类器\6_credit.csv') #读取csv数据
df.head()  #展示前五行数据

a1 = df[df['credit'] == 1] #把credit为1的数据筛选出来形成单独的数据集
a2 = df[df['credit'] == 2] #把credit为2的数据筛选出来形成单独的数据集  
a3 = df[df['credit'] == 3] #把credit为3的数据筛选出来形成单独的数据集

fig, ax = plt.subplots(figsize=(8,5))  #创建子图，大小为8*5
ax.scatter(a1['income'], a1['points'], s=30, c='b', marker='o', label='credit=1')
#构建a1的散点图，设置散点形状为o
ax.scatter(a2['income'], a2['points'], s=30, c='r', marker='x', label='credit=2')  
#构建a2的散点图，设置散点形状为x
ax.scatter(a3['income'], a3['points'], s=30, c='g', marker='^', label='credit=3')  
#构建a3的散点图，设置散点形状为x
ax.legend()  #设置图例
ax.set_xlabel('income')  #设置x轴标签
ax.set_ylabel('points')  #设置y轴标签

fig, ax = plt.subplots(figsize=(8,5))  #创建子图，大小为8*5
ax.scatter(a1['house'], a1['default'], s=30, c='b', marker='o', label='credit=1')
#构建a1的散点图，设置散点形状为o
ax.scatter(a2['house'], a2['default'], s=30, c='r', marker='x', label='credit=2')  
#构建a2的散点图，设置散点形状为x
ax.scatter(a3['house'], a3['default'], s=30, c='g', marker='^', label='credit=3')  
#构建a3的散点图，设置散点形状为x
ax.legend(loc='upper right')  #设置图例
ax.set_xlabel('house')  #设置x轴标签
ax.set_ylabel('default')  #设置y轴标签

fig, ax = plt.subplots(figsize=(8,5))  #创建子图，大小为8*5
ax.scatter(a1['house'], a1['numbers'], s=30, c='b', marker='o', label='credit=1')
#构建a1的散点图，设置散点形状为o
ax.scatter(a2['house'], a2['numbers'], s=30, c='r', marker='x', label='credit=2')  
#构建a2的散点图，设置散点形状为x
ax.scatter(a3['house'], a3['numbers'], s=30, c='g', marker='^', label='credit=3')  
#构建a3的散点图，设置散点形状为x
ax.legend(loc='upper left')  #设置图例
ax.set_xlabel('house')  #设置x轴标签
ax.set_ylabel('numbers')  #设置y轴标签

X = df.iloc[:,0:5]  #取df的前5列为X变量
y = df['credit'] #设置y变量

# 把X、y转化为数组形式，以便于计算
X = np.array(X.values)  
y = np.array(y.values)

len(y)

from sklearn.model_selection import train_test_split  
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state =1)
X_train.shape,X_test.shape,y_train.shape,y_test.shape
print("---------------------------------------------------------------------------------")
print("以下为GNB")
#GNB:

from sklearn.naive_bayes import GaussianNB #导入高斯朴素贝叶斯分类包
GNB = GaussianNB()  #设定模型为高斯朴素贝叶斯
GNB.fit(X_train, y_train) #训练数据
print(GNB.class_prior_)#获取各个类标记对应的先验概率
print(GNB.class_count_)#获取各类标记对应的训练样本数
print(GNB.theta_)#获取各类标记在各个特征值上的均值
print(GNB.var_)#获取各个类标记在各个特征上的方差

y_pred = GNB.predict(X_test)
print(y_pred)

from sklearn import model_selection  #模型比较和选择包
from sklearn.metrics import confusion_matrix #计算混淆矩阵，主要来评估分类的准确性
from sklearn.metrics import accuracy_score #计算精度得分

print(accuracy_score(y_test, y_pred))  #计算准确率
print(confusion_matrix(y_true=y_test, y_pred=y_pred))  #计算混淆矩阵
print("---------------------------------------------------------------------------------")
print("以下为BNB")

#BNB:

from sklearn.naive_bayes import BernoulliNB #导入高斯朴素贝叶斯分类包
BNB = BernoulliNB(binarize=2.0)  #设定模型为高斯朴素贝叶斯
BNB.fit(X_train, y_train) #训练数据

print(BNB.class_log_prior_)#获取各个类标记对应的先验概率对数值
print(BNB.feature_log_prob_)#获取指定类的各特征概率对数值
y_pred_BNB = BNB.predict(X_test)

print(y_pred_BNB)
print(accuracy_score(y_test, y_pred_BNB))  #计算准确率
print(confusion_matrix(y_true=y_test, y_pred=y_pred_BNB))  #计算混淆矩阵
print("---------------------------------------------------------------------------------")
print("以下为MNB")

#MNB:

from sklearn.naive_bayes import MultinomialNB	 #导入高斯朴素贝叶斯分类包
MNB = MultinomialNB	()  #设定模型为高斯朴素贝叶斯
MNB.fit(X_train, y_train) #训练数据
print(MNB.class_log_prior_)#获取各个类标记对应的先验概率对数值
print(MNB.class_log_prior_)#获取各个类标记对应的先验概率对数值

y_pred_MNB = MNB.predict(X_test)
print(y_pred_MNB)

print(accuracy_score(y_test, y_pred_MNB))  #计算准确率
print(confusion_matrix(y_true=y_test, y_pred=y_pred_MNB))  #计算混淆矩阵
print("---------------------------------------------------------------------------------")
