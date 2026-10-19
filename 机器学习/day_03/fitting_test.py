import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
#1.生成数据
X = np.linspace(-3,3,500).reshape(-1,1)
# print(type(X))
# print(X)
# print(X.shape)
y = np.sin(X) + np.random.uniform(-0.3,0.3,500).reshape(-1,1)

#画出散点图
fig,ax = plt.subplots(1,3,figsize=(12,4))
ax[0].scatter(X,y,color = 'red')
ax[1].scatter(X,y,color = 'blue')
ax[2].scatter(X,y,color = 'green')
# plt.show()


#划分训练集和测试级
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#构造线性回归模型

model = LinearRegression()

#x训练模型
model.fit(x_train,y_train)
#获取参数
print(f"系数:{model.coef_}")
print(f"截距:{model.intercept_}")
#


ax[0].plot(X,model.predict(X),color = 'blue')
# plt.show()
#测试，训练误差
y_pred= model.predict(x_test)
test_loss = mean_squared_error(y_test,y_pred)
print(f"测试误差:{test_loss}")
train_loss = mean_squared_error(y_train,model.predict(x_train))
print(f"训练误差:{train_loss}")
ax[0].text(-3,1,f"测试误差:{test_loss:.4f}")
ax[0].text(-3,1.2,f"训练误差:{train_loss:.4f}")
# plt.show()

#用了 PolynomialFeatures(degree=5) 之后，x_train_poly 不再是原来的 [x]，而是五个特征：


# Plain Text
# x, x², x³, x⁴, x⁵
# 然后把这份扩展后的数据丢给同一个线性回归模型，模型拟合的就变成：
# Plain Text
# y = a₁·x + a₂·x² + a₃·x³ + a₄·x⁴ + a₅·x⁵ + b
# 注意——虽然模型还是"线性"模型（对参数 a₁...a₅ 是线性的），但因为加入了 x 的高次项，它现在能画出一条曲线了.
# 项数越多、次数越高，能表达的曲线越光滑、越贴合你的正弦数据。
# 用一句话概括核心思想
# 线性模型本身只能拟合直线；我们通过对输入特征做"升维"（加上 x²、x³…），让原本只能画直线的模型，具备了拟合复杂曲线（非线性关系）的能力。
#构建多项式特征
# 5次多项式特征，恰好拟合数据
poly = PolynomialFeatures(degree=5)
x_train_poly1 = poly.fit_transform(x_train)
x_test_poly1 = poly.transform(x_test)

# 训练模型
model.fit(x_train_poly1,y_train)
#获取参数
print(f"系数:{model.coef_}")
print(f"截距:{model.intercept_}")
#


ax[1].plot(X,model.predict(poly.transform(X)),color = 'red')
# plt.show()
#测试，训练误差
y_pred_1= model.predict(x_test_poly1)
test_loss = mean_squared_error(y_test,y_pred_1)
print(f"测试误差:{test_loss}")
train_loss = mean_squared_error(y_train,model.predict(x_train_poly1))
print(f"训练误差:{train_loss}")
ax[1].text(-3,1,f"测试误差:{test_loss:.4f}")
ax[1].text(-3,1.2,f"训练误差:{train_loss:.4f}")
# plt.show()

#------------------------------------------------------------------------------------------
#过拟合
poly = PolynomialFeatures(degree=20)
x_train_poly2 = poly.fit_transform(x_train)
x_test_poly2 = poly.transform(x_test)

#训练模型
model.fit(x_train_poly2,y_train)
#获取参数
print(f"系数:{model.coef_}")
print(f"截距:{model.intercept_}")
#
# plt.show()
#测试，训练误差
y_pred_2= model.predict(x_test_poly2)
test_loss = mean_squared_error(y_test,y_pred_2)
print(f"测试误差:{test_loss}")
train_loss = mean_squared_error(y_train,model.predict(x_train_poly2))
print(f"训练误差:{train_loss}")
ax[2].text(-3,1,f"测试误差:{test_loss:.4f}")
ax[2].text(-3,1.2,f"训练误差:{train_loss:.4f}")

ax[2].plot(X,model.predict(poly.transform(X)),color = 'yellow')
plt.show()