import numpy as np
import matplotlib.pyplot as plt
from common.gradient import numerical_diff

def f(x):
    return 0.01*x**2 + 0.1*x

#求解切线方程
def tangent_line(f,x):
    a = numerical_diff(f,x)
    b = f(x) - a*x
    #返回lambda函数
    return lambda x: a*x + b

x_true = np.arange(0,20,0.1)
y_true = f(x_true)

# 为每个采样点生成一个切线函数，再分别代入横坐标绘图。
y_tans = [tangent_line(f, x0) for x0 in x_true]
plt.figure(figsize=(10, 6))
for i, y in enumerate(y_tans):
    plt.plot(
        x_true, y(x_true), color="orange", alpha=0.12, linewidth=0.8,
        label="Tangents" if i == 0 else None,
    )
# 绘制原函数，让曲线显示在切线上方。
plt.plot(x_true, y_true, color="blue", linewidth=2, label="f(x)", zorder=3)
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()
