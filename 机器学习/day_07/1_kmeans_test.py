import os
os.environ['OMP_NUM_THREADS']='2'

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

plt.rcParams['font.sans-serif'] = ['KaiTi']
plt.rcParams['axes.unicode_minus'] = False

# 1. 生成数据
X, y = make_blobs(n_samples=300, n_features=2, centers=3, cluster_std=2, random_state=42)

# 散点图
fig, ax = plt.subplots(2, figsize=(8, 8))
ax[0].scatter(X[:, 0], X[:, 1], c="gray", label="原始数据")
ax[0].set_title("原始数据（无监督）")
ax[0].legend()
# plt.show()

# 2. 定义模型
kmeans = KMeans(n_clusters=3)

# 3. 训练模型
kmeans.fit(X)
# 得到聚簇中心点
centers = kmeans.cluster_centers_
print(centers)

# 4. 预测每个点的分簇标签
y_pred = kmeans.predict(X)
# print(y_pred)

# 画图：按聚簇结果染成不同颜色
ax[1].scatter(X[:, 0], X[:, 1], c=y_pred, label="聚簇结果数据")
ax[1].scatter(centers[:, 0], centers[:, 1], s=200, c="red", label="簇中心")
ax[1].set_title("K-Means聚簇结果（K=3）")
ax[1].legend()
plt.show()

# 5. 评估
print( kmeans.inertia_ )

from sklearn.metrics import silhouette_score, calinski_harabasz_score
print(silhouette_score(X, y_pred))
print(calinski_harabasz_score(X, y_pred))