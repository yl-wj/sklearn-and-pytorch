
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# =========================
# 1. 构造数据
# =========================
np.random.seed(42)

n_samples = 200
n_features = 10

# 生成 200 个样本，每个样本有 10 个特征
X = np.random.randn(n_samples, n_features)

# 真实权重：只有前 3 个特征真正有用
true_weights = np.array([
    5, 3, -2, 0, 0, 0, 0, 0, 0, 0
])

# 加入随机噪声
noise = np.random.randn(n_samples) * 0.8#一维数组

# 根据真实规律生成目标值
y = X @ true_weights + noise

# =========================
# 2. 定义三个模型
# =========================
models = {
    "普通线性回归": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "L1（Lasso）": make_pipeline(
        StandardScaler(),#归一化特征
        Lasso(alpha=0.15, max_iter=10000)
    ),

    "L2（Ridge）": make_pipeline(
        StandardScaler(),
        Ridge(alpha=5.0)
    )
}

# =========================
# 3. 训练模型并提取权重
# =========================
feature_names = [f"x{i + 1}" for i in range(n_features)]

results = {
    "真实权重": true_weights
}

for name, model in models.items():
    model.fit(X, y)

    # 获取流水线最后一个模型的权重
    regressor = model.steps[-1][1]
    results[name] = regressor.coef_

# =========================
# 4. 输出权重对比表
# =========================
df = pd.DataFrame(results, index=feature_names)

print("\n========== 权重对比 ==========")
print(df.round(3).to_string())

# 统计每个模型的零权重数量
print("\n========== 稀疏性统计 ==========")

for name, model in models.items():
    weights = model.steps[-1][1].coef_

    zero_count = np.sum(np.isclose(weights, 0, atol=1e-8))
    nonzero_count = n_features - zero_count

    print(
        f"{name}: "
        f"零权重数量 = {zero_count}, "
        f"非零权重数量 = {nonzero_count}"
    )

# =========================
# 5. 绘制权重对比图
# =========================
df.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

plt.axhline(y=0, linewidth=1)
plt.title("Comparison of Regression Coefficients")
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.show()
