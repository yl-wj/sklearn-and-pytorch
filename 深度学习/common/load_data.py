import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# 获取数据
def get_data():
    # 1. 加载数据集
    dataset = pd.read_csv("../data/train.csv")
    # 2. 划分数据集
    X = dataset.drop("label", axis=1)
    y = dataset["label"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    # 3. 特征工程（归一化）
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_train, x_test, y_train.values, y_test.values