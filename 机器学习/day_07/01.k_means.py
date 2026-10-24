#导库
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from matplotlib import pyplot as plt
#消除文字和坐标轴的中文显示问题
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


#生成数据集
X, y = make_blobs(n_samples=300, n_features=2, centers=3, cluster_std=2, random_state=42)
fig, ax = plt.subplots(2, 1, figsize=(10, 10))
ax[0].scatter(X[:, 0], X[:, 1], c="green", label="原始数据")
ax[0].set_title("原始数据集")
ax[0].set_xlabel("特征1")
ax[0].set_ylabel("特征2")
ax[0].legend()

print(X)
# 2. 定义模型
kmeans = KMeans(n_clusters=3)
kmeans.fit(X)

#获取聚类中心
centers = kmeans.cluster_centers_
print(centers)

# 3. 预测每个点的分簇标签
y_pred = kmeans.predict(X)
print(y_pred)

# 画图：按聚簇结果染成不同颜色
ax[1].scatter(X[:, 0], X[:, 1], c=y_pred, label="聚簇结果数据")
ax[1].scatter(centers[:, 0], centers[:, 1], s=200, c="red", label="簇中心")
ax[1].set_title("K-Means聚簇结果（K=3）")
ax[1].legend()
fig.tight_layout()
plt.show()

# 5. 评估
print( kmeans.inertia_ )

from sklearn.metrics import silhouette_score, calinski_harabasz_score
print(silhouette_score(X, y_pred))
print(calinski_harabasz_score(X, y_pred))



