"""第 5 章：将每日 24 小时曲线做 PCA 展示和 K-Means 运营日型复盘。"""

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, Context, plt, save_csv, save_figure, save_json, stage_cli


def daily_profiles(raw: pd.DataFrame) -> pd.DataFrame:
    """将小时记录转成“每天一行、每小时一列”，只保留至少记录 18 小时的天。"""
    frame = raw.assign(day=raw.timestamp.dt.normalize())

    # 固定 0～23 点的列顺序，缺失的小时保留 NaN，供训练期插补器统一处理。
    profiles = frame.pivot(index="day", columns="hr", values="cnt").reindex(
        columns=range(24)
    )

    # 未记录小时不是零；过于残缺的天不强行分型，其余缺失只用训练期小时中位数补齐。
    return profiles.loc[profiles.notna().sum(axis=1) >= 18]


def run(context: Context) -> dict:
    """学习历史日需求类型，保存典型曲线、各日归属和辅助解释图。"""
    # 1. 每段独立整理日曲线，插补中位数和缩放参数只从训练期学习。
    profiles = {
        name: daily_profiles(part.raw) for name, part in context.dataset.parts.items()
    }
    train = profiles["train"]
    transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    z_train = transform.fit_transform(train)

    # 2. 在训练曲线上比较不同 K；轮廓系数衡量簇内紧密与簇间分离程度。
    # n_init=10 表示尝试 10 组初始化，降低单次初始中心不佳的影响。
    rows, fitted = [], {}
    for k in range(2, 6 if context.quick else 7):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(z_train)
        fitted[k] = model
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(z_train, labels),
                "calinski_harabasz": calinski_harabasz_score(z_train, labels),
                "inertia": model.inertia_,
            }
        )

    scores = pd.DataFrame(rows).sort_values(
        ["silhouette", "k"], ascending=[False, True]
    )
    save_csv(scores, context.output / "cluster_selection.csv")
    k = int(scores.iloc[0]["k"])
    model = fitted[k]
    labels = model.labels_

    # 3. 聚类模型已选定，再降到二维绘图；二维坐标不参与 K 的选择。
    # 聚类使用 24 维标准化曲线；PCA 的两维只是展示，不能把画面距离等同全部信息。
    pca = PCA(n_components=2, random_state=SEED).fit(z_train)
    coordinates = pca.transform(z_train)

    # 解释典型日型时只做缺失插补，保留“租赁次数”单位后再按簇求均值。
    imputed_train = transform.named_steps["simpleimputer"].transform(train)
    centers = pd.DataFrame(imputed_train, columns=range(24)).groupby(labels).mean()
    save_csv(
        centers.rename_axis("cluster").reset_index(),
        context.output / "cluster_hourly_profiles.csv",
    )

    # 4. 根据每簇历史均值曲线找出两个峰时，给出复盘时优先关注的小时。
    # 簇编号只是标识，没有从低到高的业务等级含义。
    recommendations = []
    for cluster in range(k):
        days = train.index[labels == cluster]
        peak_hours = centers.loc[cluster].nlargest(2).index.tolist()
        recommendations.append(
            {
                "cluster": cluster,
                "training_days": len(days),
                "weekday_share": float(np.mean(days.dayofweek < 5)),
                "mean_daily_volume_imputed": float(centers.loc[cluster].sum()),
                "peak_hours": ",".join(str(hour) for hour in sorted(peak_hours)),
                "suggestion": f"复盘此日型时优先检查 {peak_hours[0]:02d} 时与 {peak_hours[1]:02d} 时的站点服务保障。",
            }
        )
    save_csv(
        pd.DataFrame(recommendations), context.output / "cluster_operations_notes.csv"
    )

    # 5. 其他时间段只用已冻结的插补器、缩放器和聚类中心分配日型。
    # observed_total 仅统计实际记录的小时总量；缺失部分没有伪装成真实观测。
    assignments = []
    for name, daily in profiles.items():
        predicted = model.predict(transform.transform(daily))
        assignments.append(
            pd.DataFrame(
                {
                    "day": daily.index,
                    "partition": name,
                    "cluster": predicted,
                    "observed_total": daily.sum(axis=1).to_numpy(),
                }
            )
        )
    save_csv(
        pd.concat(assignments, ignore_index=True),
        context.output / "retrospective_day_clusters.csv",
    )

    metadata = {
        "selected_k": k,
        "selection": "highest training silhouette",
        "training_days": len(train),
        "pca_two_components_explained": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(scores.iloc[0].silhouette),
        "scope": "日型基于整天实际需求，是事后复盘；不能在早晨输入尚未发生的全天需求来预测。",
    }
    save_json(metadata, context.output / "segmentation_summary.json")
    joblib.dump(
        {"transform": transform, "model": model, "pca": pca},
        context.models / "day_clusters.joblib",
        compress=3,
    )

    # 6. 同时展示原始单位的日曲线、二维投影、K 的比较和各簇训练天数。
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    for cluster in range(k):
        mask = labels == cluster
        axes[0, 0].plot(
            range(24),
            centers.loc[cluster],
            marker="o",
            markersize=3,
            label=f"日型 {cluster}",
        )
        axes[0, 1].scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=14,
            alpha=0.6,
            label=f"日型 {cluster}",
        )

    axes[0, 0].set(title="训练期各日型的典型小时曲线", xlabel="小时", ylabel="租赁次数")
    axes[0, 0].legend()
    axes[0, 1].set(
        title="PCA 二维投影（聚类仍使用 24 维）",
        xlabel="第一主成分",
        ylabel="第二主成分",
    )
    axes[0, 1].legend()

    ordered = scores.sort_values("k")
    axes[1, 0].plot(ordered.k, ordered.silhouette, "o-", color="#0d9488")
    axes[1, 0].set(title="用训练期轮廓系数选择 K", xlabel="K", ylabel="轮廓系数")

    axes[1, 1].bar(
        [str(item["cluster"]) for item in recommendations],
        [item["training_days"] for item in recommendations],
        color="#f59e0b",
    )
    axes[1, 1].set(
        title="各日型的历史频次", xlabel="日型编号（无等级含义）", ylabel="天数"
    )

    save_figure(fig, context.figures / "05_day_segmentation.png")

    return metadata


if __name__ == "__main__":
    stage_cli(run, "PCA 与 K-Means 运营日型复盘")
