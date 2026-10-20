import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,recall_score,f1_score
import joblib
from sklearn.model_selection import GridSearchCV
data = pd.read_csv(r"D:\文件\大模型学习笔记\机器学习\data\heart_disease.csv")

# data.info()
#
# print(data.head())

#数据清晰
data.dropna(inplace=True)
#获取特征和目标变量
X = data.drop(columns=["是否患有心脏病"])
y = data["是否患有心脏病"]
# print(X)
# print(y)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

#特征工程
#1.对数值型特征进行标准化
#2.对多分类问题进行独热编码
#3.对二分类不处理

# 数值型特征
numerical_features = ["年龄", "静息血压", "胆固醇", "最大心率", "运动后的ST下降", "主血管数量"]
# 类别型特征
categorical_features = ["胸痛类型", "静息心电图结果", "峰值ST段的斜率", "地中海贫血"]
# 二元特征
binary_features = ["性别", "空腹血糖", "运动性心绞痛"]

column_transformer = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
        ("bin", "passthrough", binary_features)
    ],
)
x_train = column_transformer.fit_transform(x_train)
x_test = column_transformer.transform(x_test)
print(x_train.shape)


knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(x_train, y_train)
#预测测试集结果
y_pred = knn.predict(x_test)
print(y_pred)

#计算准确率
accuracy = accuracy_score(  y_test, y_pred)
print(f"准确率: {accuracy:.4f}")

#计算准确率
score = knn.score(x_test, y_test)
print(f"准确率: {score:.4f}")

#计算召回率
recall = recall_score(y_test, y_pred)
print(f"召回率: {recall:.4f}")

#计算F1值

f1 = f1_score(y_test, y_pred)
print(f"F1值: {f1:.4f}")


#模型保存
joblib.dump(knn, "knn_model_save")


#进行交叉验证
knn_grid_search = KNeighborsClassifier()
param_grid = {"n_neighbors": range(1, 15),"p":[1,2,3],"weights":["uniform","distance"]}

grid_search_cv = GridSearchCV(knn_grid_search, param_grid, cv=10)
grid_search_cv.fit(x_train, y_train)
print(grid_search_cv.best_params_)
print(grid_search_cv.best_estimator_)
print(grid_search_cv.best_score_)
#把cv_results_转换为DataFrame
cv_results_df = pd.DataFrame(grid_search_cv.cv_results_)
# 打印所有结果
print(cv_results_df.to_string())

#测试集准确率
accuracy = grid_search_cv.score(x_test, y_test)
print(f"测试集准确率: {accuracy:.4f}")
