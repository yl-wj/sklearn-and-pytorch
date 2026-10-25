import numpy as np
import matplotlib.pyplot as plt
from common.gradient import gradient_descent

def f(x):
    return x[0] ** 2 + x[1] ** 2


# 定义参数，在绘图前计算梯度下降轨迹。
x_init = np.array([3.0, 4.0])
lm = 0.05
final_x, x_history = gradient_descent(f, x_init, lr=lm, iterations=200)
print(final_x)

# 历史记录不含最后一次更新后的点，将最终结果补到轨迹末尾。
trajectory = np.vstack((x_history, final_x))
trajectory_z = f(trajectory.T)

x = np.arange(-3.0, 4.04, 0.1)
y = np.arange(-3.0, 4.04, 0.1)
# 将一维坐标展开成二维网格，计算每个网格点的函数值。
X, Y = np.meshgrid(x, y)
z = f(np.array([X, Y]))

fig = plt.figure(figsize=(8, 6))
# 手动设置绘制层次，让曲面上的轨迹和点清晰可见。
ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
surface = ax.plot_surface(
    X, Y, z, cmap="viridis", edgecolor="none", alpha=0.7, zorder=1
)
ax.plot(
    trajectory[:, 0], trajectory[:, 1], trajectory_z,
    color="crimson", marker="o", markersize=4, linewidth=2,
    label="Gradient descent", zorder=3,
)
ax.scatter(
    trajectory[0, 0], trajectory[0, 1], trajectory_z[0],
    color="orange", edgecolors="black", s=80, label="Start", zorder=4,
)
ax.scatter(
    final_x[0], final_x[1], f(final_x),
    color="black", marker="*", s=130, label="End", zorder=4,
)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title(r"$z = x^2 + y^2$")
ax.legend(loc="upper left")
fig.colorbar(surface, ax=ax, shrink=0.65, pad=0.1, label="z")
plt.tight_layout()
plt.show()
