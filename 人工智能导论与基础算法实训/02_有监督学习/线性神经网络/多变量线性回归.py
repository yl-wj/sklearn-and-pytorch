#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as plt  #导入matplotlib库
import numpy as np  #导入numpy库
import pandas as pd  #导入pandas库


# In[2]:


df = pd.read_csv(r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\线性神经网络\3_film.csv") #读取csv数据
df.head()  #展示前五行数据


# In[3]:


#plt.figure(figsize=(15,8))  #设置图片尺寸
df.hist() #绘制直方图
plt.show()


# In[4]:


df.hist(xlabelsize=12,ylabelsize=12,figsize=(12,7))  #调整直方图尺寸
plt.show()


# In[5]:


#绘制密度图
df.plot(kind='density', subplots=True, layout=(2,2), sharex=False,fontsize=8,figsize=(12,7))
plt.show()


# In[6]:


#绘制箱线图
df.plot(kind='box', subplots=True, layout=(2,2), sharex=False, sharey=False, fontsize=8,figsize=(12,7))
plt.show()


# In[7]:


names = ['filmnum','filmsize','ratio','quality'] #设置变量名


# In[8]:


correlations = df.corr()  #计算变量之间的相关系数矩阵
# 绘制相关系数热力图
fig = plt.figure() #调用figure创建一个绘图对象
ax = fig.add_subplot(111) # 调用画板绘制第一个子图
cax = ax.matshow(correlations, vmin=0.3, vmax=1)  #绘制热力图，从0.3到1
fig.colorbar(cax)  #将matshow生成热力图设置为颜色渐变条
ticks = np.arange(0,4,1) #生成0-4，步长为1
ax.set_xticks(ticks)  #生成刻度
ax.set_yticks(ticks)
ax.set_xticklabels(names) #生成x轴标签
ax.set_yticklabels(names)
plt.show()


# In[9]:


correlations  #相关系数矩阵


# In[10]:


#from pandas.tools.plotting import scatter_matrix  #导入散点图矩阵
from pandas.plotting import scatter_matrix
scatter_matrix(df,figsize=(8,8), c='b')  #绘制散点图
plt.show()


# In[11]:


X = df.iloc[:,1:4]  #选取data中的RM变量
y =df.filmnum  #设定target为y


# In[12]:


y.head()


# In[13]:


#from sklearn.cross_validation import train_test_split #导入数据划分包 
from sklearn.model_selection import train_test_split
# 把X、y转化为数组形式，以便于计算
X = np.array(X.values)  
y = np.array(y.values) 
#以25%的数据构建测试样本，剩余作为训练样本
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state =1)


# In[14]:


X_train.shape,X_test.shape,y_train.shape,y_test.shape


# In[15]:


from sklearn.linear_model import LinearRegression #使用LinearRegression库
lr=LinearRegression()  #设定回归算法
lr.fit(X_train,y_train) #使用训练数据进行参数求解


# In[16]:


print ('求解截距项为：',lr.intercept_)


# In[17]:


print ('求解系数为：',lr.coef_)


# In[18]:


y_hat = lr.predict(X_test) #对测试集的预测
y_hat[0:9]  #打印前10个预测值


# In[19]:


plt.figure(figsize=(10,6))  #设置图片尺寸
t = np.arange(len(X_test))  #创建t变量
#绘制y_test曲线
plt.plot(t, y_test, 'r', linewidth=2, label='y_test') 
#绘制y_test曲线
plt.plot(t, y_hat, 'g', linewidth=2, label='y_hat') 
plt.legend() #设置图例
plt.show()


# In[81]:


from sklearn import metrics
from sklearn.metrics import r2_score
# 拟合优度R2的输出方法一
print ("r2:",lr.score(X_test, y_test)) 
# 拟合优度R2的输出方法二
print ("r2_score:",r2_score(y_test, y_hat) )
# 用scikit-learn计算MAE
print ("MAE:", metrics.mean_absolute_error(y_test, y_hat))
# 用scikit-learn计算MSE
print ("MSE:", metrics.mean_squared_error(y_test, y_hat))
# # 用scikit-learn计算RMSE
print ("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, y_hat)))


# In[ ]:





# In[ ]:




