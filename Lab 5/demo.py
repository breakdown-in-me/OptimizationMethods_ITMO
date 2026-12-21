from functions import get_function
from optimizer import optimize
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

t = get_function("rosenbrock")
r = optimize(t.f, t.bounds, seed=1)
Path("img").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
blue, red, green = "#164477", "#d44820", "#008878"


def save(name):
    plt.savefig("img/" + name + ".png", dpi=170, bbox_inches="tight")
    plt.close()


x, y = np.meshgrid(np.linspace(-2, 2, 401), np.linspace(-1, 3, 401))
z = t.f((x, y))
fig, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
for ax, (n, pop), label in zip(axes.flat, r["snapshots"],
                                ["Старт", "Перед BFGS", "После BFGS", "Финиш"]):
    ax.contour(x, y, z, levels=np.geomspace(.001, 2500, 20), norm=LogNorm(),
               cmap="Blues", linewidths=.85)
    path = np.array([p for k, p in r["path"] if k <= n])
    ax.scatter(*pop.T, s=12, color=green, alpha=.7, label="Популяция")
    ax.plot(*path.T, ".-", lw=1.4, color=red, label="Рекорды")
    ax.scatter(*path[-1], color=red, edgecolor="white", s=65, zorder=4, label="Лучшее")
    ax.scatter(1, 1, marker="+", s=130, color="black", zorder=5, label="Минимум")
    ax.set(title=f"{label}  ·  {n} вычислений", xlabel="x₁", ylabel="x₂", aspect="equal")
axes[0, 0].legend(fontsize=8, loc="upper right")
save("contour")

fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
for ax, end in zip(axes, [10000, r["switches"][1] + 60]):
    ax.semilogy(np.arange(1, end + 1), np.maximum(r["history"][:end], 1e-30), color=blue)
    for i, n in enumerate(r["switches"]):
        if n <= end:
            ax.axvline(n, color=red if i % 2 == 0 else green, ls=":", lw=1,
                       label=["Вход в BFGS", "Возврат в ГА"][i] if i < 2 else None)
    ax.axhline(t.eps, color="grey", ls="--", label="Порог успеха")
    ax.set(xlim=(0, end), ylabel="Ошибка f − f*", xlabel="Вычисления функции")
axes[0].set_title("Сходимость гибрида  ·  seed = 1")
axes[1].set_title("Первое уточнение")
axes[1].legend(loc="lower left", fontsize=8)
save("convergence")

with open("results.csv", encoding="utf8") as file:
    rows = list(csv.DictReader(file))
fig, ax = plt.subplots(figsize=(8, 4))
groups = [[max(1e-30, float(row["error"])) for row in rows if row["mode"] == mode]
          for mode in ("ga", "hybrid", "bfgs")]
assert all(len(group) == 30 for group in groups)
boxes = ax.boxplot(groups, tick_labels=["ГА", "ГА + BFGS", "BFGS с перезапусками"],
                   patch_artist=True, medianprops=dict(color="black", lw=2))
for i, (box, group, color) in enumerate(zip(boxes["boxes"], groups, [blue, green, red]), 1):
    box.set_facecolor(color)
    box.set_alpha(.35)
    ax.scatter(i + np.linspace(-.11, .11, 30), group, color=color, s=9)
ax.set(yscale="log", ylabel="Нормированная ошибка", title="30 запусков каждого метода")
ax.grid(axis="y", alpha=.2)
save("boxplot")

fig = plt.figure(figsize=(8, 5))
ax = fig.add_subplot(projection="3d")
ax.plot_surface(x, y, np.log10(1 + z), cmap="viridis", rcount=150, ccount=150)
ax.set(xlabel="x₁", ylabel="x₂", zlabel="lg(1 + f)", title="Функция Розенброка")
ax.view_init(38, -57)
save("surface")
a, b = r["switches"][:2]
print(a, b, r["history"][a-1], r["history"][b-1], r["f"], len(r["switches"])//2)
