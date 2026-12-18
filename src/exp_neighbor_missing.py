#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E5：邻站同步缺测的鲁棒性（3.8 节）
场景（测试集）：
  全部可用 / 随机缺失 20/40/60% 邻站地面风特征 / 邻站廓线特征 / 两者同时
  成片缺测：整站移除 20/40/60% 的邻站（以站点为单位屏蔽）
回退策略：特征置 NaN，由训练集拟合的中位数填补器回填
用法：
  python3 exp_neighbor_missing.py --data data
"""
import argparse
import os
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


def spd(u, v):
    return np.hypot(u, v)


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def fit_analytic(va, P):
    y = va[['u', 'v']].values
    l = va[['last_u', 'last_v']].values
    k = va.gap.values
    rows = []
    for kk in range(1, 25):
        s = k == kk
        if s.sum() < 20:
            continue
        d = (l[s] - P[va.index.values][s])
        r = (y[s] - P[va.index.values][s])
        den = float(np.sum(d * d))
        if den < 1e-12:
            continue
        w = float(np.sum(d * r) / den)
        res = r - w * d
        se = float(np.sqrt(np.sum(res ** 2) / ((2 * s.sum() - 1) * max(den, 1e-12))))
        rows.append((kk, w, max(se, 1e-3)))
    g = pd.DataFrame(rows, columns=['k', 'w', 'se'])
    g = g[(g.w > 1e-3) & (g.k <= 8)]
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
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')
    os.makedirs(out, exist_ok=True)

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

    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr = imp.transform(tr[F14].values)
    A_va = imp.transform(va[F14].values)
    A_te_full = imp.transform(te[F14].values)
    p_va = np.zeros((len(va), 2)); p_te = np.zeros((len(te), 2))
    models = []
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        models.append(rf)
        p_va[:, j] = rf.predict(A_va)
        p_te[:, j] = rf.predict(A_te_full)
    a, tau = fit_analytic(va, p_va)
    wte = np.clip(a * np.exp(-(te.gap.values - 1) / tau), 0, 1)[:, None]
    yte = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    g_persist = lte
    g_gaw = wte * lte + (1 - wte) * p_te
    print('基线（全部可用）：持续性 %.3f | RF %.3f | RF+GAW %.3f'
          % (rmse(g_persist, yte), rmse(p_te, yte), rmse(g_gaw, yte)))

    def predict(masked_te):
        A = imp.transform(masked_te[F14].values)
        return np.hstack([m.predict(A)[:, None] for m in models])

    rows = []
    rng = np.random.default_rng(SEED)

    def mask_cols(frame, cols, frac):
        f = frame.copy()
        if frac > 0:
            idx = rng.choice(len(f), size=int(len(f) * frac), replace=False)
            f.loc[idx, cols] = np.nan
        return f

    scenarios = [('全部可用', None, 0.0),
                 ('地面风缺20%', NBS, 0.2), ('地面风缺40%', NBS, 0.4), ('地面风缺60%', NBS, 0.6),
                 ('廓线缺20%', NBP, 0.2), ('廓线缺40%', NBP, 0.4), ('廓线缺60%', NBP, 0.6),
                 ('两类同缺20%', NBS + NBP, 0.2), ('两类同缺40%', NBS + NBP, 0.4),
                 ('两类同缺60%', NBS + NBP, 0.6)]
    for name, cols, frac in scenarios:
        mte = te if cols is None else mask_cols(te, cols, frac)
        q = predict(mte)
        g = wte * lte + (1 - wte) * q
        rows.append(dict(场景=name, RF=round(rmse(q, yte), 3), RF加门控=round(rmse(g, yte), 3)))
        print('  %-10s RF=%.3f  RF+GAW=%.3f' % (name, rmse(q, yte), rmse(g, yte)))

    # 成片缺测：整站屏蔽邻站观测
    sids = sorted(pd.unique(te.sid))
    for frac in (0.2, 0.4, 0.6):
        drop = set(rng.choice(sids, size=max(1, int(len(sids) * frac)), replace=False))
        mte = te[~te.sid.isin(drop)]
        q = predict(mte)
        g = wte[mte.index.values] * lte[mte.index.values] + (1 - wte[mte.index.values]) * q
        y_m = yte[mte.index.values]
        rows.append(dict(场景='成片缺%.0f%%站' % (frac * 100), RF=round(rmse(q, y_m), 3),
                         RF加门控=round(rmse(g, y_m), 3)))
        print('  %-10s RF=%.3f  RF+GAW=%.3f' % ('成片缺%.0f%%站' % (frac * 100), rmse(q, y_m), rmse(g, y_m)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_neighbor_missing.csv'), index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_neighbor_missing.csv')
    print('\n说明：本实验以“特征置缺失、中位数回填”近似邻站缺测；逐邻站粒度需要原始邻站序列。')


if __name__ == '__main__':
    main()
