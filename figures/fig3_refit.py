#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图3（单栏，8.3 cm）：(a) 门控权重与指数拟合，(b) 分区间重建精度
本版改动：
  - (a) 中 RF 指数拟合改为 a=0.755、τ=3.25 h（fit_analytic 全局口径，与表2/表7 一致），
    图中标注同步为 "RF fit (a=0.755, τ=3.25 h)"；
  - 纵轴上界由 0.65 提高到 0.85：原图 k=1 的观测点（0.778±0.037）被截掉了；
  - 其余（GBDT 拟合 0.758/2.9、观测点与误差棒、panel (b)、字号/线型/字体）保持不变。
数据同 12.8/ft.log 的 w_ols/se 与表3。
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CM = 1 / 2.54

A_RF, TAU_RF = 0.755, 3.25      # 更新后的 RF 全局拟合（原为 0.732, 3.5）
A_GB, TAU_GB = 0.758, 2.9       # GBDT 拟合（本次未改）

rf = np.array([
    (1, 0.778, 0.019), (2, 0.561, 0.021), (3, 0.342, 0.022), (4, 0.221, 0.022),
    (5, 0.165, 0.019), (6, 0.152, 0.018), (7, 0.133, 0.018), (8, 0.144, 0.017),
    (9, 0.127, 0.017), (10, 0.096, 0.016), (11, 0.076, 0.015), (12, 0.069, 0.014),
    (13, 0.017, 0.013), (14, 0.010, 0.014), (15, -0.006, 0.013), (16, 0.028, 0.013),
    (17, 0.029, 0.013), (18, 0.017, 0.013), (19, 0.012, 0.014), (20, 0.022, 0.014),
    (21, -0.004, 0.014), (22, 0.013, 0.015), (23, 0.025, 0.014), (24, 0.055, 0.014)])
gb = np.array([
    (1, 0.767, 0.020), (2, 0.572, 0.023), (3, 0.329, 0.023), (4, 0.184, 0.022),
    (5, 0.169, 0.019), (6, 0.141, 0.019), (7, 0.108, 0.018), (8, 0.117, 0.018),
    (9, 0.086, 0.017), (10, 0.064, 0.016), (11, 0.052, 0.016), (12, 0.035, 0.015),
    (13, -0.023, 0.015), (14, -0.025, 0.014), (15, -0.009, 0.014), (16, -0.017, 0.014),
    (17, 0.008, 0.014), (18, -0.024, 0.013), (19, -0.011, 0.014), (20, 0.011, 0.015),
    (21, -0.006, 0.015), (22, -0.006, 0.015), (23, 0.008, 0.015), (24, 0.054, 0.015)])

boxes = ["k=1", "k=2", "k=3", "k=4~7", "k=8~12", "k=13~24"]
persist = np.array([3.039, 3.918, 4.952, 6.790, 8.688, 9.606])
rfng = np.array([3.624, 3.912, 4.064, 3.820, 4.129, 3.948])
rfg = np.array([2.600, 3.075, 3.579, 3.698, 4.119, 3.946])
gbg = np.array([2.677, 3.072, 3.606, 3.852, 4.194, 3.982])

fig, axes = plt.subplots(2, 1, figsize=(8.3 * CM, 13.2 * CM),
                         gridspec_kw=dict(height_ratios=[1.15, 1]))

# (a) 权重
ax = axes[0]
ax.axhspan(-0.02, 0.05, color="0.92", zorder=0)
ax.errorbar(rf[:, 0], rf[:, 1], yerr=1.96 * rf[:, 2], fmt="o", color="k",
            ms=3.0, lw=0.9, capsize=1.5, elinewidth=0.6,
            label="RF measured")
ax.errorbar(gb[:, 0], gb[:, 1], yerr=1.96 * gb[:, 2], fmt="s", color="0.45",
            ms=2.8, lw=0.9, capsize=1.5, elinewidth=0.6, mfc="white",
            label="GBDT measured", zorder=1)
kk = np.linspace(1, 24, 200)
ax.plot(kk, A_RF * np.exp(-(kk - 1) / TAU_RF), "k-", lw=1.0,
        label=r"RF fit ($a$=%.3f, $\tau$=%.2f h)" % (A_RF, TAU_RF))
ax.plot(kk, A_GB * np.exp(-(kk - 1) / TAU_GB), "k--", lw=0.9,
        label=r"GBDT fit ($a$=%.3f, $\tau$=%.1f h)" % (A_GB, TAU_GB))
ax.set_xlabel("Gap length (h)")
ax.set_ylabel(r"Weight $w(k)$")
ax.set_xlim(0.5, 24.5)
ax.set_ylim(-0.03, 0.85)
ax.grid(alpha=0.25, lw=0.4, ls=":")
ax.legend(loc="upper right", handlelength=2.4, borderaxespad=0.25,
          frameon=True, framealpha=1.0)
ax.set_title("(a)", loc="left", fontsize=8)

# (b) 分区间
ax = axes[1]
x = np.arange(len(boxes))
ax.plot(x, persist, color="0.55", ls="--", marker="s", ms=3.0, mfc="white",
        lw=0.8, label="Persistence")
ax.plot(x, rfng, color="k", ls=":", marker="D", ms=2.6, mfc="k", lw=0.8,
        label="RF")
ax.plot(x, rfg, color="k", ls="-", marker="o", ms=3.0, mfc="k", lw=0.9,
        label="RF+GAW")
ax.plot(x, gbg, color="k", ls="-.", marker="^", ms=3.0, mfc="k", lw=0.9,
        label="GBDT+GAW")
ax.set_xticks(x)
ax.set_xticklabels(boxes, fontsize=6.8)
ax.set_xlabel("Outage length")
ax.set_ylabel(r"RMSE (m$\cdot$s$^{-1}$)")
ax.set_ylim(2.4, 10.4)
ax.grid(alpha=0.25, lw=0.4, ls=":")
ax.legend(loc="upper left", handlelength=2.4, borderaxespad=0.25,
          frameon=True, framealpha=1.0)
ax.set_title("(b)", loc="left", fontsize=8)

fig.tight_layout(pad=0.5)
fig.savefig(os.path.join(OUT, "图3_门控权重与分区间精度.png"),
            bbox_inches="tight", pad_inches=0.02, facecolor="white")
fig.savefig(os.path.join(OUT, "图3_门控权重与分区间精度.pdf"),
            bbox_inches="tight", pad_inches=0.02, facecolor="white")
plt.close(fig)
print("saved 图3 新参数版")
