#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图4（单栏 8.3 cm）：学习曲线（M1 解耦、M2 特征耦合 RF、M3 耦合 GBDT）。"""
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

N = np.array([50, 100, 150, 200, 250, 300, 360])
M1 = np.array([4.717, 4.480, 4.291, 4.154, 4.025, 3.935, 3.848])
M2 = np.array([4.837, 4.582, 4.403, 4.241, 4.190, 4.108, 3.991])
M3 = np.array([4.745, 4.524, 4.484, 4.444, 4.413, 4.398, 4.353])
fits = ((0.0, 7.14, 0.104), (0.0, 7.07, 0.095), (4.272, 9.64, 0.773))

fig, ax = plt.subplots(figsize=(8.3 * CM, 6.6 * CM))
ax.plot(N, M1, "k-", marker="o", ms=3.0, lw=0.9, mfc="k", label="Decoupled (M1)")
ax.plot(N, M2, color="0.55", ls="--", marker="s", ms=2.8, lw=0.8, mfc="white",
        label="Coupled RF (M2)")
ax.plot(N, M3, "k-.", marker="^", ms=3.0, lw=0.9, mfc="k", label="Coupled GBDT (M3)")
nn = np.linspace(50, 360, 200)
for c, a, b in fits:
    ax.plot(nn, c + a * nn ** (-b), "k:", lw=0.6, alpha=0.8)
ax.set_xlabel(r"Number of training segments $N$")
ax.set_ylabel(r"Test RMSE (m$\cdot$s$^{-1}$)")
ax.set_xlim(40, 370)
ax.set_ylim(3.8, 4.9)
ax.grid(alpha=0.25, lw=0.4, ls=":")
ax.legend(loc="upper right", handlelength=2.4, borderaxespad=0.25,
          frameon=True, framealpha=1.0)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(OUT, "图4_学习曲线.png"), bbox_inches="tight",
            pad_inches=0.02, facecolor="white")
fig.savefig(os.path.join(OUT, "图4_学习曲线.pdf"), bbox_inches="tight",
            pad_inches=0.02, facecolor="white")
plt.close(fig)
print("saved 图4")
