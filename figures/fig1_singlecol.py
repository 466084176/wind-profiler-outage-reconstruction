#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图1（单栏版，v2）：多源基准重建与缺口自适应融合的总体结构
8.0 cm 宽；阶段标题左对齐避免被箭头穿越；统一行距/边距；箭头走线避让文字。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams.update({
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
})

# ---------------- 纵向排版参数（自上而下，t 为距图顶的距离） ----------------
PAD = 2.2          # 画布上/下留白
PTITLE_DY = 2.8    # 面板顶到阶段标题
GAP = 2.2          # 面板间距 / 框间距
TITLE_DY = 2.3     # 框顶到框标题
FIRST_DY = 5.3     # 框顶到第一行内容
LH = 3.3           # 内容行距
BOT_DY = 2.2       # 最后一行到框底
W = 100.0
PW = W - 4.0       # 面板宽（x 2..98）


def box_h(k):
    """含 k 行内容的框高。"""
    return FIRST_DY + LH * (k - 1) + BOT_DY


# ---------- 先算版面（自顶向下） ----------
t = PAD
p1_top = t
p1_title = t + PTITLE_DY
t += 5.9
A_t0 = t
A_k = 4                      # 3 行特征 + 注
A_t1 = A_t0 + box_h(A_k)
t = A_t1 + GAP
B_t0 = t
B_t1 = B_t0 + box_h(2)
C_t0, C_t1 = B_t0, B_t1
t = B_t1 + 1.8
p1_bot = t

t = p1_bot + GAP
p2_top = t
p2_title = t + PTITLE_DY
t += 5.9
D_t0 = t
D_k = 3
D_t1 = D_t0 + box_h(D_k)
t = D_t1 + GAP
EG_t0 = t
E_t1 = EG_t0 + box_h(2)
G_t1 = EG_t0 + box_h(3)
t = max(E_t1, G_t1) + 1.4
CIR_t = t + 1.6              # ⊕ 圆心（r=1.6）
t = CIR_t + 1.6
t += 1.8
F_t0 = t
F_k = 1
F_t1 = F_t0 + box_h(F_k)
t = F_t1 + 1.8
NOTE1 = t
NOTE2 = t + 2.8
t = NOTE2 + 2.2
p2_bot = t

t = p2_bot + GAP
p3_top = t
p3_title = t + PTITLE_DY
t += 5.9
H_t0 = t
H_k = 2
H_t1 = H_t0 + box_h(H_k)
t = H_t1 + GAP
I_t0 = t
I_k = 4
I_t1 = I_t0 + box_h(I_k)
p3_bot = I_t1 + 1.8
TH = p3_bot + PAD
Hc = TH
print("图高 units:", round(TH, 1), "= %.2f cm" % (TH / W * 8.0))


def y(t):                       # 自上而下坐标 → 自下而上
    return Hc - t


fig = plt.figure(figsize=(8.0 / 2.54, TH / W * 8.0 / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, Hc)
ax.axis("off")

FS_S = 8.2
FS_T = 7.0
FS_B = 6.0
FS_F = 6.4
PANEL_EC = "#3a3a3a"
BOX_EC = "#1a1a1a"


def panel(x0, x1, t0, t1, title):
    ax.add_patch(FancyBboxPatch((x0, y(t1)), x1 - x0, t1 - t0,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                fill=False, ec=PANEL_EC, lw=0.8,
                                ls=(0, (3.2, 2.2)), zorder=1))
    ax.text(x0 + 5.0, y(t0 + PTITLE_DY), title, ha="left", va="center",
            fontsize=FS_S, fontfamily="SimHei", fontweight="bold", zorder=3)


def box(x0, x1, t0, t1):
    ax.add_patch(FancyBboxPatch((x0, y(t1)), x1 - x0, t1 - t0,
                                boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor="white", ec=BOX_EC, lw=0.75, zorder=2))


def txt(x, t, s, fs=FS_B, ha="center"):
    ax.text(x, y(t), s, fontsize=fs, fontfamily="SimSun", ha=ha, va="center",
            zorder=4)


def head(x, t, s):
    ax.text(x, y(t), s, fontsize=FS_T, fontfamily="SimHei", fontweight="bold",
            ha="center", va="center", zorder=4)


def arrow(x0, t0, x1, t1, lw=0.8, head_s=5):
    ax.annotate("", xy=(x1, y(t1)), xytext=(x0, y(t0)),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="black",
                                mutation_scale=head_s, shrinkA=0, shrinkB=0),
                zorder=3)


def line(pts, lw=0.8):
    ax.plot([p[0] for p in pts], [y(p[1]) for p in pts], "-", lw=lw,
            color="black", solid_capstyle="butt", zorder=3)


# ============ 面板 1：输入与预处理 ============
panel(2.0, 99.0, p1_top, p1_bot, "输入与预处理")

box(6.0, 95.0, A_t0, A_t1)
head(50.5, A_t0 + TITLE_DY, "14维多源特征  $X(t_0+k)$")
txt(25.5, A_t0 + FIRST_DY, "本站地面风（3）")
txt(25.5, A_t0 + FIRST_DY + LH, "大气层结（1）")
txt(25.5, A_t0 + FIRST_DY + 2 * LH, "邻站地面风（3）")
txt(70.5, A_t0 + FIRST_DY, "邻站同高度廓线（2）")
txt(70.5, A_t0 + FIRST_DY + LH, "时空与地形（5）")
txt(50.5, A_t0 + FIRST_DY + 3 * LH, "注：特征向量不含 $k$ 与 $y_p$", fs=5.8)

box(6.0, 44.0, B_t0, B_t1)
head(25.0, B_t0 + TITLE_DY, "断测前廓线  $y_p$")
txt(25.0, B_t0 + FIRST_DY, "断测前最后一次观测（$t_0$）", fs=5.8)
txt(25.0, B_t0 + FIRST_DY + LH, "仅参与融合，不进入特征", fs=5.8)

box(57.0, 95.0, C_t0, C_t1)
head(76.0, C_t0 + TITLE_DY, "缺口长度  $k$")
txt(76.0, C_t0 + FIRST_DY, "$1\\leq k\\leq 24$ h，逐档标定", fs=5.8)
txt(76.0, C_t0 + FIRST_DY + LH, "按精确缺口长度 $k_i=k$", fs=5.8)

# ============ 面板 2：重建层 ============
panel(2.0, 99.0, p2_top, p2_bot, "重建层")

box(6.0, 54.0, D_t0, D_t1)
head(30.0, D_t0 + TITLE_DY, "随机森林（主模型）")
txt(30.0, D_t0 + FIRST_DY, "60 棵树，叶节点样本 ≥3；")
txt(30.0, D_t0 + FIRST_DY + LH, "回归目标为 $u$、$v$ 分量；")
txt(30.0, D_t0 + FIRST_DY + 2 * LH, "GBDT 作对照学习器")

box(6.0, 54.0, EG_t0, E_t1)
head(30.0, EG_t0 + TITLE_DY, "多源基准重建  $\\hat{y}_m$")
txt(30.0, EG_t0 + FIRST_DY, "$\\hat{y}_m=f(X)$", fs=FS_F)
txt(30.0, EG_t0 + FIRST_DY + LH, "8 个高度层（150~990 m）")

box(57.0, 95.0, EG_t0, G_t1)
head(76.0, EG_t0 + TITLE_DY, "指数权重  $w(k)$")
txt(76.0, EG_t0 + FIRST_DY, "$w(k)=a\\,e^{-(k-1)/\\tau}$", fs=FS_F)
txt(76.0, EG_t0 + FIRST_DY + LH, "$a=0.755,\\ \\tau=3.25$ h", fs=6.2)
txt(76.0, EG_t0 + FIRST_DY + 2 * LH, "验证段逐档标定（RF口径）", fs=5.8)

# ⊕ 融合节点
cx, cr = 30.0, 1.6
ax.add_patch(Circle((cx, y(CIR_t)), cr, facecolor="white", ec="black",
                    lw=0.75, zorder=4))
ax.plot([cx - 0.9, cx + 0.9], [y(CIR_t), y(CIR_t)], color="black", lw=0.8, zorder=5)
ax.plot([cx, cx], [y(CIR_t - 0.9), y(CIR_t + 0.9)], color="black", lw=0.8, zorder=5)

box(6.0, 95.0, F_t0, F_t1)
head(50.5, F_t0 + TITLE_DY, "加权融合")
txt(50.5, F_t0 + FIRST_DY + 0.2, "$\\hat{y}(k) = w(k)\\,y_p + [1-w(k)]\\,\\hat{y}_m$", fs=FS_F)

txt(8.0, NOTE1, "推理时按 $k$ 查表取 $w(k)$，", fs=5.8, ha="left")
txt(8.0, NOTE2, "不增加在线计算", fs=5.8, ha="left")

# ============ 面板 3：输出与评价 ============
panel(2.0, 99.0, p3_top, p3_bot, "输出与评价")

box(6.0, 95.0, H_t0, H_t1)
head(50.5, H_t0 + TITLE_DY, "重建风廓线")
txt(50.5, H_t0 + FIRST_DY, "8 层（150~990 m）")
txt(50.5, H_t0 + FIRST_DY + LH, "输出 $\\hat{y}(t_0+k)$")

box(6.0, 95.0, I_t0, I_t1)
head(50.5, I_t0 + TITLE_DY, "精度评价")
txt(50.5, I_t0 + FIRST_DY, "RMSE、MAE", fs=5.8)
txt(50.5, I_t0 + FIRST_DY + LH, "风向MAE、风速Bias", fs=5.8)
txt(50.5, I_t0 + FIRST_DY + 2 * LH, "分块bootstrap 300 次", fs=5.8)
txt(50.5, I_t0 + FIRST_DY + 3 * LH, "配对差显著性检验", fs=5.8)

# ============ 箭头 ============
# 14维特征 → 随机森林：穿过 B/C 间隙，在重建层标题下方拐回链中心 x=30
elbow_t = D_t0 - 1.2
line([(50.5, A_t1), (50.5, elbow_t), (30.0, elbow_t)])
arrow(30.0, elbow_t, 30.0, D_t0)
arrow(30.0, D_t1, 30.0, EG_t0)                        # 随机森林 → 多源基准重建
arrow(30.0, E_t1, 30.0, CIR_t - cr)                   # 多源基准重建 → ⊕
arrow(30.0, CIR_t + cr, 30.0, F_t0)                   # ⊕ → 加权融合
arrow(76.0, C_t1, 76.0, EG_t0)                        # 缺口长度 → 指数权重
line([(62.0, G_t1), (62.0, CIR_t)])                   # 指数权重 → ⊕（先下后左）
arrow(62.0, CIR_t, cx + cr + 0.2, CIR_t)
line([(6.0, B_t0 + 5.4), (3.0, B_t0 + 5.4), (3.0, CIR_t)])
arrow(3.0, CIR_t, cx - cr - 0.2, CIR_t)               # 断测前廓线 → 左轨 → ⊕
arrow(50.5, F_t1, 50.5, H_t0)                         # 加权融合 → 重建风廓线
arrow(50.5, H_t1, 50.5, I_t0)                         # 重建风廓线 → 精度评价

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_out")
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "图1_总体结构_单栏.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(out_dir, "图1_总体结构_单栏.pdf"), facecolor="white")
print("saved 单栏图1 v2")
