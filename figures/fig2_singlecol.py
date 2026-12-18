#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图2（单栏版）：典型断测过程的重建对比
8.3 cm 宽（单栏）；上下两块面板：上 (a) 510 m 高度时间序列，下 (b) 断测 6 h 廓线。
风格与图1单栏版/图3/图4 一致：黑白灰阶 + 线型/标记区分、刻度向内、四边框、
英文坐标标签、面板 (a)(b) 左上、图内不带图题。
数据与原图/期刊版图2 相同。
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
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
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

k = np.array([1, 2, 3, 4, 5, 6])
obs = np.array([5.11, 5.30, 7.52, 7.70, 7.75, 5.75])
per = np.full(6, 3.97)
pro = np.array([4.55, 6.05, 6.82, 8.14, 8.02, 9.08])

hgt = np.array([150, 270, 390, 510, 630, 750, 870, 990])
obs_p = np.array([6.61, 5.84, 5.49, 5.76, 9.52, 11.86, 13.44, 14.65])
per_p = np.array([3.25, 3.22, 3.33, 3.92, 5.06, 5.68, 5.97, 6.28])
pro_p = np.array([8.48, 8.17, 8.39, 9.09, 10.37, 12.32, 13.89, 14.29])

fig, axes = plt.subplots(2, 1, figsize=(8.3 * CM, 12.6 * CM),
                         gridspec_kw=dict(height_ratios=[1, 1.18]))

st = dict(obs=dict(color="k", ls="-", marker="o", ms=3.0, mfc="k"),
          per=dict(color="0.55", ls="--", marker="s", ms=3.0, mfc="white"),
          pro=dict(color="k", ls="-.", marker="^", ms=3.2, mfc="k"))

# ---------- (a) 510 m 时间序列 ----------
ax = axes[0]
ax.plot(k, obs, lw=0.8, label="Observed", **st["obs"])
ax.plot(k, per, lw=0.8, label="Persistence", **st["per"])
ax.plot(k, pro, lw=0.9, label="Proposed", **st["pro"])
ax.set_xlabel("Gap length (h)")
ax.set_ylabel(r"Wind speed (m$\cdot$s$^{-1}$)")
ax.set_xlim(0.5, 6.5)
ax.set_ylim(3.5, 9.5)
ax.set_xticks(k)
ax.grid(alpha=0.25, lw=0.4, ls=":")
ax.set_title("(a)", loc="left", fontsize=7.6)

# ---------- (b) 断测 6 h 的 8 层廓线 ----------
ax = axes[1]
ax.plot(obs_p, hgt, lw=0.8, label="Observed", **st["obs"])
ax.plot(per_p, hgt, lw=0.8, label="Persistence", **st["per"])
ax.plot(pro_p, hgt, lw=0.9, label="Proposed", **st["pro"])
ax.set_xlabel(r"Wind speed (m$\cdot$s$^{-1}$)")
ax.set_ylabel("Height (m)")
ax.set_xlim(2.8, 15.6)
ax.set_ylim(80, 1060)
ax.set_yticks(hgt)
ax.grid(alpha=0.25, lw=0.4, ls=":")
ax.set_title("(b)", loc="left", fontsize=7.6)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False,
           handlelength=2.4, columnspacing=2.0, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.075, 1, 1), pad=0.4)
fig.savefig(os.path.join(OUT, "图2_典型断测重建对比_单栏.png"),
            bbox_inches="tight", pad_inches=0.02, facecolor="white")
fig.savefig(os.path.join(OUT, "图2_典型断测重建对比_单栏.pdf"),
            bbox_inches="tight", pad_inches=0.02, facecolor="white")
plt.close(fig)
print("saved 图2 单栏版")
