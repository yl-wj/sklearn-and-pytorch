import torch
from torch import nn, optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer#缺失值填充
from sklearn.pipeline import Pipeline#管道
from sklearn.compose import ColumnTransformer#列转换器

from torch.utils.data import TensorDataset, DataLoader




def create_dataset():
    data = pd.read_csv(r"D:\文件\大模型学习笔记\深度学习\data\house_prices.csv")
    #数据清洗
    data.drop(['Id'], axis=1, inplace=True)
    # print(data.head())
    # # print(data.info())
    # print(data.shape)

    X = data.drop(columns=['SalePrice'])
    Y = data['SalePrice']
    #划分数据集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)


    numerical_features = X.select_dtypes(exclude=['object', 'str']).columns
    categorical_features = X.select_dtypes(include=['object', 'str']).columns

    numerical_features_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("std", StandardScaler())
    ])

    categorical_features_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
               ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    column_transformer = ColumnTransformer([
        ("numerical", numerical_features_transformer, numerical_features),
        ("categorical", categorical_features_transformer, categorical_features)
    ])

    x_train = column_transformer.fit_transform(X_train)

    x_test = column_transformer.transform(X_test)
    input_features = x_train.shape[1]


    # print(x_train.shape)
    # print(x_test.shape)
    #
    #
    #
    # print(numerical_features)
    # print(categorical_features)

    #构建数据集
    train_dataset = TensorDataset(torch.tensor(x_train).float(), torch.tensor(y_train.to_numpy()).float())
    test_dataset = TensorDataset(torch.tensor(x_test).float(), torch.tensor(y_test.to_numpy()).float())

    return train_dataset, test_dataset,input_features

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset, test_dataset,input_features = create_dataset()
#定义模型
model = nn.Sequential(
    nn.Linear(in_features=input_features, out_features=128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(in_features=128, out_features=1),
).to(device)


#定义各种参数
epochs = 200
batch_size = 64
lr = 0.1
optimizer = optim.Adam(model.parameters(), lr=lr)


train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)



#初始化权重
def init(layer):
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight)


model.apply(init)

#定义损失函数
def log_loss( y_pred, y_true):
    mse = nn.MSELoss()
    y_pred = torch.clamp(y_pred, 1,torch.inf)

    return  torch.sqrt(mse(torch.log(y_pred), torch.log(y_true)))

loss_list = []
for epoch in range(epochs):
    model.train()
    loss_total = 0
    for step, (batch_x, batch_y) in enumerate(train_loader):
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        #前向传播
        y_pred = model(batch_x)
        #计算损失
        loss = log_loss(y_pred.squeeze(), batch_y.squeeze())
        #反向传播
        loss.backward()
        #更新参数
        optimizer.step()
        #清空梯度
        optimizer.zero_grad()
        #计算批量的损失
        loss_total += loss.item()*batch_x.size(0)

    this_train_loss = loss_total / len(train_dataset)
    loss_list.append(this_train_loss)
    print(f"Epoch {epoch + 1}, train_loss: {this_train_loss}")

    #模型评估
    model.eval()
    test_total_loss = 0
    test_loss_list = []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)
            y_pred = model(X).to(device)
            loss = log_loss(y_pred.squeeze(), y.squeeze())
            test_total_loss += loss.item()*X.size(0)

    test_total_loss = test_total_loss / len(test_dataset)
    test_loss_list.append(test_total_loss)
    print(f"Epoch {epoch + 1}, test_loss: {test_total_loss}")














