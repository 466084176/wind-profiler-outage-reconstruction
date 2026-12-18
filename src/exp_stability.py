#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3：参数稳定性与跨站外推（3.6 节）
  1) 分组标定 a、τ：按高度(8)、按雷达(10)、按风速档(静稳/普通/强风)
     每组站-日分块 bootstrap 300 次 → 均值±SD、95% CI
  2) 留一雷达验证（LORO）：每次以 1 部雷达为测试，其余 9 部训练与标定，循环 10 次
用法：
  python3 exp_stability.py --data data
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


def fit_analytic(sub):
    """sub: DataFrame(va 子集)，含 last_u/last_v/u/v/gap/block"""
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
        d = (l[s] - P[sub.index.values][s])
        r = (y[s] - P[sub.index.values][s])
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


P = None  # 验证集上的基准模型预测（模块级，供 fit_analytic 使用）


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--boot', type=int, default=300)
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

    # ---- 全局基准模型（用于分组标定）----
    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr = imp.transform(tr[F14].values)
    A_va = imp.transform(va[F14].values)
    A_te = imp.transform(te[F14].values)
    P = np.zeros((len(va), 2))
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        P[:, j] = rf.predict(A_va)
    p_va_global = P

    # ---- 1) 分组标定 + bootstrap ----
    spd_tr = np.hypot(tr.u.values, tr.v.values)
    p90 = float(np.percentile(spd_tr, 90))
    print('强风阈值(训练集90分位)=%.2f m/s' % p90)

    def wind_class(spd):
        return np.where(spd <= 2, '静稳', np.where(spd >= p90, '强风', '普通'))

    va = va.copy()
    va['wcls'] = wind_class(np.hypot(va.u.values, va.v.values))
    va['block2'] = va.sid + '_' + va.gap.astype(str).str[:10]  # 站-日块（同原口径）

    groups = [('高度', 'z', sorted(va.z.unique()))] + \
             [('雷达', 'sid', sorted(va.sid.unique()))] + \
             [('风况', 'wcls', ['静稳', '普通', '强风'])]
    rows = []
    for gname, col, vals in groups:
        for v in vals:
            sub = va[va[col] == v]
            fits = []
            blk = sub.block2.values
            ublk = np.unique(blk)
            r = np.random.default_rng(SEED)
            for _ in range(args.boot):
                pick = r.choice(ublk, size=len(ublk), replace=True)
                idx = np.concatenate([np.where(blk == b)[0] for b in pick])
                s2 = sub.iloc[idx]
                g = fit_analytic(s2)
                if g is not None:
                    fits.append(g)
            if len(fits) < 50:
                print('  %s=%s 样本不足(%d)，跳过' % (gname, v, len(sub)))
                continue
            a_arr = np.array([f[0] for f in fits])
            t_arr = np.array([f[1] for f in fits])
            rows.append(dict(分组=gname, 值=str(v), n=len(sub),
                             a均值=round(a_arr.mean(), 3), aSD=round(a_arr.std(), 3),
                             a_lo=round(np.percentile(a_arr, 2.5), 3),
                             a_hi=round(np.percentile(a_arr, 97.5), 3),
                             τ均值=round(t_arr.mean(), 2), τSD=round(t_arr.std(), 2),
                             τ_lo=round(np.percentile(t_arr, 2.5), 2),
                             τ_hi=round(np.percentile(t_arr, 97.5), 2)))
            print('  %s=%s  n=%d  a=%.3f±%.3f [%.3f,%.3f]  τ=%.2f±%.2f [%.2f,%.2f]'
                  % (gname, v, len(sub), a_arr.mean(), a_arr.std(),
                     np.percentile(a_arr, 2.5), np.percentile(a_arr, 97.5),
                     t_arr.mean(), t_arr.std(), np.percentile(t_arr, 2.5), np.percentile(t_arr, 97.5)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_stability_groups.csv'), index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_stability_groups.csv')

    # ---- 2) 留一雷达验证 ----
    print('\n=== 留一雷达验证 ===')
    lte = te[['last_u', 'last_v']].values
    yte = te[['u', 'v']].values
    kte = te.gap.values
    loro = []
    for st in sorted(pd.unique(df.sid)):
        tr_s = tr[tr.sid != st]
        va_s = va[va.sid != st]
        te_s = te[te.sid == st]
        if len(te_s) < 50:
            print('  雷达 %s 测试样本不足(%d)，跳过' % (st, len(te_s)))
            continue
        imp_s = SimpleImputer(strategy='median', add_indicator=True).fit(tr_s[F14].values)
        A_trs = imp_s.transform(tr_s[F14].values)
        A_vas = imp_s.transform(va_s[F14].values)
        A_tes = imp_s.transform(te_s[F14].values)
        p_vas = np.zeros((len(va_s), 2))
        p_tes = np.zeros((len(te_s), 2))
        for j, c in enumerate(['u', 'v']):
            rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                       random_state=SEED).fit(A_trs, tr_s[c].values)
            p_vas[:, j] = rf.predict(A_vas)
            p_tes[:, j] = rf.predict(A_tes)
        g = fit_analytic(va_s)  # 用其余雷达的验证段标定
        if g is None:
            print('  雷达 %s 标定失败，跳过' % st)
            continue
        a_s, tau_s = g
        w = np.clip(a_s * np.exp(-(kte[te.sid == st] - 1) / tau_s), 0, 1)[:, None]
        gated = w * te_s[['last_u', 'last_v']].values + (1 - w) * p_tes
        loro.append(dict(雷达=st, n=len(te_s), a=round(a_s, 3), τ=round(tau_s, 2),
                         RMSE=round(rmse(gated, te_s[['u', 'v']].values), 3)))
        print('  雷达 %-8s n=%5d  a=%.3f τ=%.2f  RMSE=%.3f' % (st, len(te_s), a_s, tau_s, rmse(gated, te_s[['u', 'v']].values)))
    lr = pd.DataFrame(loro)
    lr.to_csv(os.path.join(out, 'exp_stability_loro.csv'), index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_stability_loro.csv')


if __name__ == '__main__':
    main()
