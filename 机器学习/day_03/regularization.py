import numpy as np

from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.preprocessing import PolynomialFeatures

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

#构造数据
X = np.linspace(-3,3,500).reshape(-1,1)
y = np.sin(X) + np.random.uniform(-0.2,0.2,500).reshape(-1,1)

#画出散点图
fig,ax = plt.subplots(2,3,figsize=(12,8))
ax[0,0].scatter(X,y,color = 'red')
ax[0,1].scatter(X,y,color = 'blue')
ax[0,2].scatter(X,y,color = 'green')

#划分数据集
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)


# #构造线性回归模型
# model = LinearRegression()
# #训练模型
# model.fit(x_train,y_train)
# #模型参数
# coef = model.coef_.flatten()
# ax[1,0].bar(range(len(coef)),coef)
# ax[1,0].set_title("线性回归模型系数")
# #测试误差
# test_loss = mean_squared_error(y_test,model.predict(x_test))
# #训练误差
# train_loss = mean_squared_error(y_train,model.predict(x_train))
# ax[0,0].text(-3,1,f"测试误差:{test_loss:.4f}")
# ax[0,0].plot(X,model.predict(X),color = 'blue')
# ax[0,0].text(-3,1.2,f"训练误差:{train_loss:.4f}")
#
#
#
#
# #--------------------------------------------------
# #恰好拟合
# poly5 = PolynomialFeatures(degree=5)
# x_train_poly5 = poly5.fit_transform(x_train)
# x_test_poly5 = poly5.transform(x_test)
# #训练模型
# model.fit(x_train_poly5,y_train)
#
# #模型参数
# coef5 = model.coef_.flatten()
# ax[1,1].bar(range(len(coef5)),coef5)
# ax[1,1].set_title("5次多项式回归模型系数")
# #测试误差
# test_loss_5 = mean_squared_error(y_test,model.predict(x_test_poly5))
# ax[0,1].plot(X,model.predict(poly5.transform(X)),color = 'red')
# ax[0,1].text(-3,1,f"测试误差:{test_loss_5:.4f}")
# #训练误差
# train_loss_5 = mean_squared_error(y_train,model.predict(x_train_poly5))
# ax[0,1].text(-3,1.2,f"训练误差:{train_loss_5:.4f}")
#
#
# #--------------------------------------------------
# #过拟合
# poly_20 = PolynomialFeatures(degree=20)
# x_train_poly20 = poly_20.fit_transform(x_train)
# x_test_poly20 = poly_20.transform(x_test)

poly_20 = PolynomialFeatures(degree=20)
x_train_poly20 = poly_20.fit_transform(x_train)
x_test_poly20 = poly_20.transform(x_test)

#过拟合情况
model = LinearRegression()
model.fit(x_train_poly20,y_train)
coef20 = model.coef_.flatten()
ax[1,2].bar(range(len(coef20)),coef20.reshape(-1))
ax[1,2].set_title("20次多项式回归模型系数")
#测试误差
test_loss_20 = mean_squared_error(y_test,model.predict(x_test_poly20))
ax[0,2].plot(X,model.predict(poly_20.transform(X)),color = 'red')
ax[0,2].text(-3,1,f"测试误差:{test_loss_20:.4f}")
#训练误差
train_loss_20 = mean_squared_error(y_train,model.predict(x_train_poly20))
ax[0,2].text(-3,1.2,f"训练误差:{train_loss_20:.4f}")
ax[0,2].plot(X,model.predict(poly_20.transform(X)),color = 'yellow')
#----------------------------------------------------------------------------
#过拟合加入lasso正则化
model = Lasso(alpha=0.01)
model.fit(x_train_poly20,y_train)
coef20_lasso = model.coef_.flatten()
ax[1,1].bar(range(len(coef20_lasso)),coef20_lasso.reshape(-1))
ax[1,1].set_title("20次多项式回归模型系数")


ax[0,1].plot(X,model.predict(poly_20.transform(X)),color = 'red')
ax[0,1].text(-3,1,f"lasso正则化模型测试误差:{test_loss_20:.4f}")
ax[0,1].text(-3,1.2 ,f"lasso正则化模型训练误差:{train_loss_20:.4f}")


#----------------------------------------------------------------------------
#过拟合加入ridge正则化
model = Ridge(alpha=1)
model.fit(x_train_poly20,y_train)
coef20_ridge = model.coef_.flatten()
ax[1,0].bar(range(len(coef20_ridge)),coef20_ridge.reshape(-1))
ax[1,0].set_title("20次多项式回归模型系数")
ax[0,0].plot(X,model.predict(poly_20.transform(X)),color = 'blue')
ax[0,0].text(-3,1,f"ridge正则化模型测试误差:{test_loss_20:.4f}")
ax[0,0].text(-3,1.2,f"ridge正则化模型训练误差:{train_loss_20:.4f}")

plt.show()


















