#导包
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
advertising_data = pd.read_csv(r"D:\文件\大模型学习笔记\机器学习\data\advertising.csv")
import matplotlib.pyplot as plt
# print(advertising_data.head())
# 画图风格：先设置风格，再设置中文字体（否则 SimHei 会被风格覆盖导致中文乱码）
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
#去掉无关的排名列
advertising_data.drop(columns=["Unnamed: 0"], inplace=True)
print(advertising_data.head())

#数据划分
X = advertising_data[["TV", "Radio", "Newspaper"]]
y = advertising_data["Sales"]

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"训练集特征形状: {X_train.shape}")
print(f"测试集特征形状: {X_test.shape}")


# 模型训练

model = LinearRegression()
model.fit(X_train, y_train)
print(f"截距: {model.intercept_}")
print(f"系数: {model.coef_}")

#模型评估
y_pred = model.predict(X_test)
# 计算R^2值
print(f"R^2值: {model.score(X_test, y_test)}")
#计算损失函数均方误差
loss = mean_squared_error(y_test, y_pred)
print(f"均方误差: {loss}")


#==================== SGDRegressor 模型训练与对比 ====================
# SGD（随机梯度下降）对特征尺度非常敏感，必须先标准化，否则很难收敛；
# 这里用 Pipeline 把"标准化 + SGD"串成一条流水线
sgd_model = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(max_iter=1000, tol=1e-3, random_state=42)),
])
sgd_model.fit(X_train, y_train)

sgd_pred = sgd_model.predict(X_test)
sgd_r2 = sgd_model.score(X_test, y_test)
sgd_mse = mean_squared_error(y_test, sgd_pred)
print(f"\nSGDRegressor 截距: {sgd_model.named_steps['sgd'].intercept_}")
print(f"SGDRegressor 系数（针对标准化后的特征）: {sgd_model.named_steps['sgd'].coef_}")
print(f"SGDRegressor R^2值: {sgd_r2}")
print(f"SGDRegressor 均方误差: {sgd_mse}")

#========== 模型对比（R^2 越高越好，MSE 越低越好）==========
r2_lr = model.score(X_test, y_test)
mse_lr = loss
comparison_df = pd.DataFrame({
    "模型": ["LinearRegression", "SGDRegressor"],
    "R^2": [r2_lr, sgd_r2],
    "MSE": [mse_lr, sgd_mse],
})
print("\n========== 模型对比 ==========")
print(comparison_df.round(4).to_string(index=False))

# 对比可视化：上排=真实vs预测散点，下排=R^2与MSE柱状图
fig_cmp, axes_cmp = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
model_info = [
    ("LinearRegression", y_pred, "#3498DB"),
    ("SGDRegressor", sgd_pred, "#E67E22"),
]
for ax, (name, pred, color) in zip(axes_cmp[0], model_info):
    ax.scatter(y_test, pred, s=45, alpha=0.75, color=color,
               edgecolor="white", linewidth=0.6, zorder=3)
    lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lim, lim, ls="--", color="#2C3E50", lw=2, label="完美预测线 y=x")
    ax.set_xlabel("真实销量", fontsize=11)
    ax.set_ylabel("预测销量", fontsize=11)
    r2_here = r2_lr if name == "LinearRegression" else sgd_r2
    ax.set_title(f"{name} 预测效果（R^2={r2_here:.3f}）", fontsize=13,
                 fontweight="bold", color="#2C3E50")
    ax.legend(fontsize=9)

# 下排左：R^2 对比
bars_r2 = axes_cmp[1][0].bar(["LinearRegression", "SGDRegressor"],
                             [r2_lr, sgd_r2], width=0.5,
                             color=["#3498DB", "#E67E22"], edgecolor="white")
for bar, v in zip(bars_r2, [r2_lr, sgd_r2]):
    axes_cmp[1][0].text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                        f"{v:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
axes_cmp[1][0].set_ylim(0, 1.05)
axes_cmp[1][0].set_ylabel("R^2 分数", fontsize=12)
axes_cmp[1][0].set_title("R^2 对比（越高越好）", fontsize=13, fontweight="bold", color="#2C3E50")

# 下排右：MSE 对比
bars_mse = axes_cmp[1][1].bar(["LinearRegression", "SGDRegressor"],
                              [mse_lr, sgd_mse], width=0.5,
                              color=["#3498DB", "#E67E22"], edgecolor="white")
for bar, v in zip(bars_mse, [mse_lr, sgd_mse]):
    axes_cmp[1][1].text(bar.get_x() + bar.get_width() / 2, v + 0.05,
                        f"{v:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
axes_cmp[1][1].set_ylabel("MSE 均方误差", fontsize=12)
axes_cmp[1][1].set_title("MSE 对比（越低越好）", fontsize=13, fontweight="bold", color="#2C3E50")
axes_cmp[1][1].grid(axis="y", ls="--", alpha=0.4)

better = "LinearRegression" if r2_lr >= sgd_r2 else "SGDRegressor"
fig_cmp.suptitle(f"模型对比：{better} 综合更优（R^2 更高、MSE 更低）",
                 fontsize=17, fontweight="bold", color="#2C3E50", y=0.995)
plt.show()

if abs(r2_lr - sgd_r2) < 0.001:
    print("\n结论：两个模型在本数据上表现几乎一致。LinearRegression 用解析解（一步求解、稳定且快）；"
          "SGDRegressor 用迭代梯度下降逼近相同的解，在小数据量下两者差别很小，"
          "SGD 的优势主要体现在大规模数据（内存友好、可增量训练）。")
else:
    print(f"\n结论：{better} 更优——R^2 更高（{max(r2_lr, sgd_r2):.4f} vs {min(r2_lr, sgd_r2):.4f}），MSE 更低。")

#==================== 画图：TV / Radio / Newspaper 与 Sales 的关系 ====================
features = ["TV", "Radio", "Newspaper"]
colors = {"TV": "#E74C3C", "Radio": "#3498DB", "Newspaper": "#27AE60"}

fig = plt.figure(figsize=(14, 9.5), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
ax_bar = fig.add_subplot(gs[1, :])

# 上排：三种媒体与 Sales 的散点图 + 线性拟合线
for ax, feat in zip(axes, features):
    x = advertising_data[feat]
    y_sales = advertising_data["Sales"]

    # 散点
    ax.scatter(x, y_sales, s=50, alpha=0.75, color=colors[feat],
               edgecolor="white", linewidth=0.8, zorder=3)

    # 拟合线
    k, b = np.polyfit(x, y_sales, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, k * xs + b, color="#2C3E50", lw=2.4, ls="--", zorder=4)

    # 标注相关系数与拟合方程
    r = x.corr(y_sales)
    box = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor=colors[feat])
    ax.text(0.04, 0.90, f"Pearson r = {r:.3f}\ny = {k:.2f}x {b:+.2f}",
            transform=ax.transAxes, fontsize=11, va="top", bbox=box, zorder=5)

    ax.set_xlabel(f"{feat} 广告预算", fontsize=12)
    if feat == "TV":
        ax.set_ylabel("销售量 Sales", fontsize=12)
    ax.set_title(f"{feat} 与 Sales 的关系", fontsize=14, fontweight="bold", color=colors[feat])
    ax.tick_params(labelsize=10)

# 下排：各媒体与 Sales 的相关系数对比柱状图
corr = advertising_data[features].corrwith(advertising_data["Sales"]).sort_values(ascending=False)
bar_colors = [colors[f] for f in corr.index]
bars = ax_bar.bar(corr.index, corr.values, width=0.55, color=bar_colors,
                  edgecolor="white", linewidth=1.2, zorder=3)
for bar, v in zip(bars, corr.values):
    ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.015,
                f"{v:.3f}", ha="center", va="bottom", fontsize=13, fontweight="bold")

ax_bar.axhline(0, color="#7F8C8D", lw=1)
ax_bar.set_ylim(0, 1.0)
ax_bar.set_ylabel("Pearson 相关系数", fontsize=12)
ax_bar.set_title("各媒体投放与 Sales 的相关系数对比", fontsize=14, fontweight="bold", color="#2C3E50")
ax_bar.tick_params(labelsize=11)
ax_bar.grid(axis="y", ls="--", alpha=0.4)

best = corr.index[0]
ax_bar.text(0.015, 0.90,
            f"相关性最强的是 {best}（r = {corr[best]:.3f}），广告预算对销售量的解释力最高。",
            transform=ax_bar.transAxes, fontsize=11, color="#34495E", va="top")

fig.suptitle("广告投放与销售量的关系分析（Advertising vs Sales）",
             fontsize=19, fontweight="bold", color="#2C3E50", y=0.995)
plt.show()
