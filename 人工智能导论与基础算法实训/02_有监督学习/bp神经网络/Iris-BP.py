# -*- coding: utf-8 -*-
"""
Created on Wed Nov 13 19:22:03 2024

@author: Administrator
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

file_path=r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\BP神经网络\Iris.csv"
data=pd.read_csv(r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\BP神经网络\Iris.csv")

X=data[['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm']].values
y=data['Species'].values

label_encoder=LabelEncoder()
y=label_encoder.fit_transform(y)


scaler=StandardScaler()
X=scaler.fit_transform(X)


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=2)

mlp=MLPClassifier(hidden_layer_sizes=(10,),max_iter=1000,learning_rate_init=0.01,random_state=2)
mlp.fit(X_train,y_train)

y_pred=mlp.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)\

print(f'Accuracy:{accuracy*100:.2f}%')

conf_matrix=confusion_matrix(y_test, y_pred)
print(conf_matrix)

def plot_iris(X,y,title):
    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X[:,0], y=X[:,1],hue=y,palette='deep',style=y,markers=['o','s','D'],s=100)
    plt.xlabel('Sepal Length')
    plt.ylabel('Sepal Width')
    plt.show()
    
plot_iris(X_test,y_pred,'Predicted Scatter Plot')