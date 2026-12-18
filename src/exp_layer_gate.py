#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分层门控查表的测试集评估（为论文 2.4/3.5 节"分层门控查表"补一组测试集结果）

做四件事：
  1) 复现全局参数（a=0.732, τ=3.5 与 a=0.6885, τ=3.70 各算一次）的池化/分高度 RMSE；
  2) 用表5 的 8 个高度层参数 (a_z, τ_z) 在测试集逐高度层查表，算池化/分高度 RMSE；
  3) 站—日分块 Bootstrap 300 次：分层门控 vs 全局门控 的池化 RMSE 差及其 95% CI；
  4) k≤3 与 k≥4 两个缺口区间的对比（可选）。

用法（与 gate_exact.py / exp_stability.py 同环境、同数据）：
  python3 exp_layer_gate.py --data data

输出（在 --data 下的 out/）：
  exp_layer_gate.csv  池化对比表
  exp_layer_gate_byz.csv  分高度对比表（可直接与表7 对照）
  exp_layer_gate_ci.csv   Bootstrap 差值 CI
  exp_layer_gate.txt   全部文字结果
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

TIME = ['z', 'logz', 'h', 'mon', 'alt']
OWN = ['u10', 'v10', 'spd10']
STAB = ['lapse']
NBS = ['nb_u', 'nb_v', 'nb_spd']
NBP = ['nb_pu', 'nb_pv']
F14 = OWN + TIME + STAB + NBS + NBP
SEED = 42

# 表5：验证集按高度层分组标定的 (a_z, τ_z)（来自 exp_stability.py 的 fit_analytic）
LAYER = {
    150: (0.652, 3.02),
    270: (0.674, 3.12),
    390: (0.712, 3.16),
    510: (0.796, 3.25),
    630: (0.779, 3.63),
    750: (0.794, 3.92),
    870: (0.790, 4.23),
    990: (0.788, 4.46),
}
# 正文/图3 写的全局参数
G_PAPER = (0.732, 3.50)
# 12.8/ft.log 里实际产生 3.848 的那组（"门控标定（精确 k）：a=0.6885 tau=3.70"）
G_RUN = (0.6885, 3.70)

# 表7 的 RF+GAW 分高度值（全局参数口径），用来校验复现是否对齐
T7_RFGAW = {150: 3.511, 270: 3.379, 390: 3.502, 510: 3.727,
            630: 3.916, 750: 4.071, 870: 4.210, 990: 4.349}


def rmse(pred, y):
    """池化 RMSE：对样本求 u,v 欧氏误差平方和，再开方取均值。"""
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def fit_analytic(sub, Pva):
    """与 exp_stability.fit_analytic 相同的标定：逐档 OLS 求 w、SE，
    对 ln w 关于 (k-1) 以 1/(SE/w)^2 为权做线性拟合，返回 (a, tau)。
    sub: va 子集（含 last_u/last_v/u/v/gap）；Pva: 与 sub 行对齐的模型预测。"""
    if len(sub) < 200:
        return None
    y = sub[['u', 'v']].values
    l = sub[['last_u', 'last_v']].values
    k = sub.gap.values
    rows = []
    for kk in range(1, 25):
        s = k == kk
        if s.sum() < 15:
            continue
        d = (l[s] - Pva[s])
        r = (y[s] - Pva[s])
        den = float(np.sum(d * d))
        if den < 1e-12:
            continue
        w = float(np.sum(d * r) / den)
        res = r - w * d
        se = float(np.sqrt(np.sum(res ** 2) / ((2 * s.sum() - 1) * max(den, 1e-12))))
        rows.append((kk, w, max(se, 1e-3)))
    if not rows:
        return None
    g = pd.DataFrame(rows, columns=['k', 'w', 'se'])
    g = g[(g.w > 1e-3) & (g.k <= 8)]
    if len(g) < 3:
        return None
    x = g.k.values - 1.0
    yy = np.log(g.w.values)
    wt = 1.0 / (g.se.values / g.w.values) ** 2
    sw, sx, sy = wt.sum(), (wt * x).sum(), (wt * yy).sum()
    sxx, sxy = (wt * x * x).sum(), (wt * x * yy).sum()
    b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    return float(np.exp((sy - b * sx) / sw)), float(-1.0 / b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--boot', type=int, default=300)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')
    t0 = time.time()

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    df = pd.read_pickle(os.path.join(out, '_cache_nested_%d.pkl' % args.segments))
    df['sid'] = df.sid.astype(str)
    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = df[df.block.isin(set(blocks[:int(n * .6)]))]
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))].reset_index(drop=True)
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    print('训练 %d / 验证 %d / 测试 %d（%d 段）'
          % (len(tr), len(va), len(te), te.block.nunique()), flush=True)

    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr = imp.transform(tr[F14].values)
    A_va = imp.transform(va[F14].values)
    A_te = imp.transform(te[F14].values)

    p_va = np.zeros((len(va), 2))
    p_te = np.zeros((len(te), 2))
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        p_va[:, j] = rf.predict(A_va)
        p_te[:, j] = rf.predict(A_te)

    y = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    k = te.gap.values
    z = te.z.values.astype(int)

    # 验证集上按同一标定程序拟合的全局 (a, tau)（用于核对口径）
    gg = fit_analytic(va, p_va)
    print('验证集 fit_analytic 全局: %s' % (('a=%.3f tau=%.2f' % gg) if gg else 'None'))

    def w_of(a, tau, kk):
        return np.clip(a * np.exp(-(kk - 1.0) / tau), 0.0, 1.0)

    PRED = {}
    PRED['persist'] = lte
    PRED['rf'] = p_te

    def addgat(name, w):
        w = np.asarray(w, float)
        PRED[name] = w[:, None] * lte + (1.0 - w[:, None]) * p_te

    addgat('g_paper', w_of(G_PAPER[0], G_PAPER[1], k))
    addgat('g_run', w_of(G_RUN[0], G_RUN[1], k))
    if gg is not None:
        addgat('g_fit', w_of(gg[0], gg[1], k))

    w_l = np.zeros(len(te))
    for zz in np.unique(z):
        a, tau = LAYER[int(zz)]
        m = (z == zz)
        w_l[m] = w_of(a, tau, k[m])
    addgat('layer', w_l)

    rows = []
    for nm, pp in PRED.items():
        rows.append(dict(method=nm, rmse=round(rmse(pp, y), 4), n=len(te)))
    out_df = pd.DataFrame(rows)[['method', 'rmse', 'n']]

    # 分高度对比（含表7 值校验）
    byz = []
    for zz in sorted(np.unique(z)):
        m = (z == zz)
        rec = dict(z=zz, n=int(m.sum()), t7_rfgaw=T7_RFGAW[zz])
        for nm in ('persist', 'rf', 'g_paper', 'g_run', 'g_fit', 'layer'):
            if nm in PRED:
                rec[nm] = round(rmse(PRED[nm][m], y[m]), 3)
        byz.append(rec)
    byz_df = pd.DataFrame(byz)

    # k<=3 / k>=4 分区
    subs = []
    for lab, sel in (('k<=3', k <= 3), ('k>=4', k >= 4)):
        rec = {'subset': lab, 'n': int(sel.sum())}
        for nm in ('persist', 'rf', 'g_paper', 'g_run', 'g_fit', 'layer'):
            if nm in PRED:
                rec[nm] = round(rmse(PRED[nm][sel], y[sel]), 3)
        subs.append(rec)
    subs_df = pd.DataFrame(subs)

    # 站—日分块 Bootstrap：layer - 全局（差值<0 表示分层更好）
    blk = (te.sid + '_' + te.hour.astype(str).str[:10]).values
    ublk = pd.unique(blk)
    idx_by = {b: np.where(blk == b)[0] for b in ublk}
    rr = np.random.default_rng(SEED)
    diffs = {g: [] for g in ('g_paper', 'g_run', 'g_fit')}
    abs_layer = []
    for _ in range(args.boot):
        pick = rr.choice(ublk, size=len(ublk), replace=True)
        ii = np.concatenate([idx_by[b] for b in pick])
        ok = np.isfinite(y[ii]).all(1)
        if ok.sum() < 200:
            continue
        rl = rmse(PRED['layer'][ii][ok], y[ii][ok])
        abs_layer.append(rl)
        for g in diffs:
            if g in PRED:
                rg = rmse(PRED[g][ii][ok], y[ii][ok])
                diffs[g].append(rl - rg)

    ci_rows = []
    for g, ds in diffs.items():
        if len(ds) < 50:
            continue
        ds = np.array(ds)
        ci_rows.append(dict(compare='layer - %s' % g, diff=round(float(ds.mean()), 4),
                            lo=round(float(np.percentile(ds, 2.5)), 4),
                            hi=round(float(np.percentile(ds, 97.5)), 4),
                            P_layer_better=round(float((ds < 0).mean()), 3)))
    ci_df = pd.DataFrame(ci_rows)

    out_df.to_csv(os.path.join(out, 'exp_layer_gate.csv'), index=False, encoding='utf-8-sig')
    byz_df.to_csv(os.path.join(out, 'exp_layer_gate_byz.csv'), index=False, encoding='utf-8-sig')
    subs_df.to_csv(os.path.join(out, 'exp_layer_gate_subsets.csv'), index=False, encoding='utf-8-sig')
    ci_df.to_csv(os.path.join(out, 'exp_layer_gate_ci.csv'), index=False, encoding='utf-8-sig')
    lines = ['分层门控查表（测试集）', '',
             out_df.to_string(index=False), '',
             '分高度（对照表7 的 RF+GAW 列）', '',
             byz_df.to_string(index=False), '',
             '缺口区间', '',
             subs_df.to_string(index=False), '',
             '站—日分块 Bootstrap（%d次）：layer − 全局' % args.boot, '',
             ci_df.to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out, 'exp_layer_gate.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
