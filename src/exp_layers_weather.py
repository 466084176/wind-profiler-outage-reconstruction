#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4：分层与分风况评估 + 偏差订正 + 业务分布加权（3.7.2 节）
  1) 分高度：8 层 RMSE/MAE/bias/风向MAE（持续性 / RF / RF+GAW）
  2) 分风况：静稳(≤2) / 普通 / 强风(训练集90分位) 三档 RMSE
  3) 偏差订正：验证集按高度估计 u、v 加性偏差，订正前后对比
  4) 业务分布加权：三种假定断测时长分布下的加权 RMSE（等档 / 短缺口为主 / 长缺口为主）
用法：
  python3 exp_layers_weather.py --data data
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


def mae(pred, y):
    return float(np.mean(np.sqrt(np.sum((pred - y) ** 2, axis=1))))


def bias(pred, y):
    return float(np.mean(spd(y[:, 0], y[:, 1]) - spd(pred[:, 0], pred[:, 1])))


def dir_mae(pred, y):
    m = spd(y[:, 0], y[:, 1]) > 2
    d1 = np.degrees(np.arctan2(pred[:, 1], pred[:, 0]))[m]
    d2 = np.degrees(np.arctan2(y[:, 1], y[:, 0]))[m]
    diff = np.abs(d1 - d2)
    return float(np.mean(np.minimum(diff, 360 - diff)))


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
    A_te = imp.transform(te[F14].values)
    p_va = np.zeros((len(va), 2)); p_te = np.zeros((len(te), 2))
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        p_va[:, j] = rf.predict(A_va)
        p_te[:, j] = rf.predict(A_te)
    a, tau = fit_analytic(va, p_va)
    wte = np.clip(a * np.exp(-(te.gap.values - 1) / tau), 0, 1)[:, None]
    yte = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values

    g_persist = lte
    g_rf = p_te
    g_gaw = wte * lte + (1 - wte) * p_te
    names = {'持续性': g_persist, 'RF': g_rf, 'RF+GAW': g_gaw}

    # ---- 1) 分高度 ----
    rows = []
    for z, grp in te.groupby('z'):
        m = grp.index.values
        for nm, g in names.items():
            rows.append(dict(高度=z, 方法=nm, n=len(m), RMSE=round(rmse(g[m], yte[m]), 3),
                             MAE=round(mae(g[m], yte[m]), 3), bias=round(bias(g[m], yte[m]), 3),
                             风向MAE=round(dir_mae(g[m], yte[m]), 1)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_layers.csv'), index=False, encoding='utf-8-sig')
    print('=== 分高度 ===')
    print(res.pivot(index='高度', columns='方法', values='RMSE').round(3).to_string())
    print('saved out/exp_layers.csv')

    # ---- 2) 分风况 ----
    p90 = float(np.percentile(spd(tr.u.values, tr.v.values), 90))
    s_obs = spd(te.u.values, te.v.values)
    cls = np.where(s_obs <= 2, '静稳', np.where(s_obs >= p90, '强风', '普通'))
    rows = []
    for c in ('静稳', '普通', '强风'):
        m = cls == c
        if m.sum() < 20:
            continue
        for nm, g in names.items():
            rows.append(dict(风况=c, 方法=nm, n=int(m.sum()), RMSE=round(rmse(g[m], yte[m]), 3),
                             MAE=round(mae(g[m], yte[m]), 3), bias=round(bias(g[m], yte[m]), 3)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_weather.csv'), index=False, encoding='utf-8-sig')
    print('\n=== 分风况（强风阈值 %.1f m/s） ===' % p90)
    print(res.pivot(index='风况', columns='方法', values='RMSE').round(3).to_string())
    print('saved out/exp_weather.csv')

    # ---- 3) 偏差订正：各方法在验证集上按高度估计 u、v 加性偏差，订正测试预测 ----
    wva = np.clip(a * np.exp(-(va.gap.values - 1) / tau), 0, 1)[:, None]
    preds_va = {'持续性': va[['last_u', 'last_v']].values,
                'RF': p_va,
                'RF+GAW': wva * va[['last_u', 'last_v']].values + (1 - wva) * p_va}
    yva = va[['u', 'v']].values
    rows = []
    for nm, g in names.items():
        pv = preds_va[nm]
        bu = va.groupby('z').apply(
            lambda gg: float(np.mean(yva[gg.index.values, 0] - pv[gg.index.values, 0])))
        bv = va.groupby('z').apply(
            lambda gg: float(np.mean(yva[gg.index.values, 1] - pv[gg.index.values, 1])))
        te_c = te.copy()
        te_c['bu'] = te_c.z.map(bu)
        te_c['bv'] = te_c.z.map(bv)
        g_c = np.column_stack([g[:, 0] + te_c.bu.values, g[:, 1] + te_c.bv.values])
        rows.append(dict(方法=nm, 状态='订正前', RMSE=round(rmse(g, yte), 3),
                         MAE=round(mae(g, yte), 3), bias=round(bias(g, yte), 3)))
        rows.append(dict(方法=nm, 状态='订正后', RMSE=round(rmse(g_c, yte), 3),
                         MAE=round(mae(g_c, yte), 3), bias=round(bias(g_c, yte), 3)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_biasfix.csv'), index=False, encoding='utf-8-sig')
    print('\n=== 偏差订正（按高度加性，验证集标定） ===')
    print(res.to_string(index=False))
    print('saved out/exp_biasfix.csv')

    # ---- 4) 业务分布加权 ----
    bins = [te.gap <= 3, (te.gap >= 4) & (te.gap <= 7),
            (te.gap >= 8) & (te.gap <= 12), te.gap >= 13]
    dists = {
        '现状(样本比例)': [float(m.sum()) / len(te) for m in bins],
        '短缺口为主': [0.60, 0.25, 0.10, 0.05],
        '长缺口为主': [0.05, 0.10, 0.25, 0.60],
    }
    rows = []
    for dname, dist in dists.items():
        for nm, g in names.items():
            wsum = 0.0
            for m, wd in zip(bins, dist):
                if m.sum():
                    wsum += wd * rmse(g[m], yte[m]) ** 2
            rows.append(dict(分布=dname, 方法=nm, 加权RMSE=round(float(np.sqrt(wsum)), 3)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_weighted.csv'), index=False, encoding='utf-8-sig')
    print('\n=== 按断测时长分布加权的池化 RMSE ===')
    print(res.to_string(index=False))
    print('saved out/exp_weighted.csv')


if __name__ == '__main__':
    main()
