# -*- coding: utf-8 -*-
"""fix_e2_png.py — E2_collapse.png 字级返工 v2：
①右面板 xlabel 漏收尾 $（上版 replace 链 bug）；②kc 线注与左下 L=256 菱形/
刻度标签碰撞 → 移到虚线右端上方 ha=right；③图例 lower right 遮 L=128 三角 →
upper left（两面板左上均空）。同图原地覆写。"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "E2_points.csv"),
                                encoding="utf-8")))
kc = (1 - 0.98) / (1 + 0.98)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=150)
for ax, xk, xlab, ttl in ((axes[0], "cT/L2", "$cT/L^2$",
                           "(a): vs $cT/L^2$"),
                          (axes[1], "cT/L", "$cT/L$", "(b): vs $cT/L$")):
    for L, mk, col in (("48", "o", "tab:blue"), ("96", "s", "tab:orange"),
                       ("128", "^", "tab:green"), ("256", "D", "tab:red")):
        s = [r for r in rows if r["L"] == L]
        ax.scatter([float(r[xk]) for r in s], [float(r["k_eff"]) for r in s],
                   s=60, marker=mk, c=col, edgecolors="k", linewidths=0.4,
                   label="L=%s" % L, zorder=3)
    ax.axhline(kc, color="k", ls="--", lw=0.9, label="kc = 0.0101")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.3)
    ax.set_xlabel(xlab, fontsize=10)
    ax.set_ylabel(r"$k_{\mathrm{eff}}$ (fit, $T=600$)")
    ax.set_title(ttl, fontsize=10)
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8,
              loc="upper left")
fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.14, wspace=0.2)
fig.savefig(os.path.join(HERE, "E2_collapse.png"))
print("E2_collapse.png rewritten",
      os.path.getsize(os.path.join(HERE, "E2_collapse.png")))
