"""DBSCAN：模拟双月与均匀干扰点，比较密度聚类、K-Means 和参数敏感性。"""
from _common import SEED, lesson_cli, plt, save_csv, save_figure
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def describe_clusters(points, labels):
    keep = labels != -1
    groups = set(labels[keep])
    silhouette = None
    if 2 <= len(groups) < int(keep.sum()):
        silhouette = float(silhouette_score(points[keep], labels[keep]))
    return {"clusters": len(groups), "noise_fraction": float(np.mean(~keep)),
            "silhouette_without_noise": silhouette}


def run(output):
    moons, _ = make_moons(n_samples=800, noise=0.055, random_state=SEED)
    rng = np.random.default_rng(SEED)
    interference = rng.uniform([-1.5, -0.9], [2.5, 1.5], size=(80, 2))
    X = np.vstack([moons, interference])
    points = StandardScaler().fit_transform(X)
    # 无监督探索：未把双月生成时的类别传给聚类器，也没有“簇分类准确率”。
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(points)
    rows, labels_by_eps = [], {}
    for eps in [0.12, 0.18, 0.24, 0.30]:
        labels = DBSCAN(eps=eps, min_samples=8, n_jobs=1).fit_predict(points)
        labels_by_eps[eps] = labels
        rows.append({"eps": eps, "min_samples": 8, **describe_clusters(points, labels)})
    # 固定演示参数，表中保留其他参数的结果，用于理解密度半径的影响。
    labels = labels_by_eps[0.18]
    diagnostics = pd.DataFrame(rows)
    save_csv(diagnostics, output / "eps_diagnostics.csv")
    save_csv(pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1],
                           "kmeans_cluster": kmeans, "dbscan_cluster": labels}), output / "cluster_assignments.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    axes[0].scatter(points[:, 0], points[:, 1], c=kmeans, s=10, cmap="tab10", alpha=0.7)
    axes[0].set_title("K-Means：每个点都会被分给最近中心")
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        axes[1].scatter(points[mask, 0], points[mask, 1], s=11, alpha=0.7,
            label="噪声 -1" if cluster == -1 else f"簇 {cluster}",
            **({"color": "#94a3b8"} if cluster == -1 else {}))
    axes[1].set_title("DBSCAN：沿密集邻域连接，允许 -1")
    axes[1].legend(fontsize=8)
    axes[2].plot(diagnostics.eps, diagnostics.noise_fraction, "o-", color="#dc2626")
    for row in rows:
        axes[2].annotate(f"{row['clusters']} 簇", (row["eps"], row["noise_fraction"]), xytext=(3, 7),
                         textcoords="offset points", fontsize=9)
    axes[2].set(title="同一数据：改变 eps 会改变划分", xlabel="标准化空间的 eps", ylabel="噪声点比例", ylim=(0, 1))
    for ax in axes[:2]:
        ax.set(xlabel="标准化特征 1", ylabel="标准化特征 2")
    save_figure(fig, output / "dbscan.png")
    return {"lesson": "DBSCAN", "data": "模拟双月 + 均匀干扰，880 个样本", "eps": 0.18,
            **describe_clusters(points, labels),
            "note": "轮廓系数会偏好紧凑凸簇；不能只凭这个数判断弯曲形状的聚类优劣。-1 也不等于已确认的数据错误。"}


if __name__ == "__main__":
    lesson_cli(run, "07_dbscan", "DBSCAN：核心点、边界点、噪声与 eps 敏感性")
