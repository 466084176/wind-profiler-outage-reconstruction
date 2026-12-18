#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2：风场自相关与权重函数形式的对照（3.3.1 节）
  A 风场时间自相关：8 个高度层，滞后 1~12 h 的矢量异常自相关 ρ_z(Δt)，拟合 ρ=A·exp(−Δt/T)
    比较 T_z 与标定的 τ=2.5 h
  B 权重函数形式对照（验证集）：指数 / 拉伸指数 / 幂律 / 线性 / 逐档自由标定
    报告参数个数与验证集 RMSE
用法：
  python3 exp_autocorr.py --data data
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


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def fit_analytic(va, p_va):
    y = va[['u', 'v']].values
    l = va[['last_u', 'last_v']].values
    k = va.gap.values
    rows = []
    for kk in range(1, 25):
        s = k == kk
        if s.sum() < 20:
            continue
        d = (l - p_va)[s]
        r = (y - p_va)[s]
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

    from scipy.optimize import minimize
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

    # ---------- A 自相关 ----------
    print('=== A 风场自相关 ===')
    rows = []
    for z, grp in te.groupby('z'):
        piv = grp.pivot_table(index='block', columns='gap', values=['u', 'v'])
        acc = []
        for lag in range(1, 13):
            num = den = 0.0
            for col in ('u', 'v'):
                A = piv[col]
                for t in A.columns:
                    if t + lag not in A.columns:
                        continue
                    x = A[t] - A.mean(axis=1)
                    y = A[t + lag] - A.mean(axis=1)
                    m = x.notna() & y.notna()
                    num += float((x[m] * y[m]).sum())
                    den += float((x[m] ** 2).sum())
            acc.append((lag, num / max(den, 1e-9)))
        acc = pd.DataFrame(acc, columns=['lag', 'rho'])
        # 拟合 rho = A exp(-lag/T)
        g = acc[acc.lag <= 12].query('rho > 0.05')
        if len(g) >= 3:
            x = g.lag.values
            y = np.log(g.rho.values)
            b, a0 = np.polyfit(x, y, 1)
            rows.append((z, float(np.exp(a0)), float(-1.0 / b)))
            print('  z=%4dm  T_z=%5.2f h  A_z=%.3f' % (z, np.exp(a0), -1.0 / b))
    ac = pd.DataFrame(rows, columns=['z', 'A', 'T'])
    ac.to_csv(os.path.join(out, 'exp_autocorr.csv'), index=False, encoding='utf-8-sig')
    print('  标定 τ=2.5 h；T_z 与 τ 处于相近量级即说明指数形式与资料自相关一致')
    print('  saved out/exp_autocorr.csv')

    # ---------- B 权重形式对照（验证集） ----------
    print('\n=== B 权重函数形式对照 ===')
    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr = imp.transform(tr[F14].values)
    A_va = imp.transform(va[F14].values)
    p_va = np.zeros((len(va), 2))
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        p_va[:, j] = rf.predict(A_va)

    yva = va[['u', 'v']].values
    lva = va[['last_u', 'last_v']].values
    kva = va.gap.values
    nva = len(va)

    def wmap(fn, theta):
        w = fn(kva, theta)
        return np.clip(w, 0, 1)[:, None]

    def loss(fn, theta):
        w = wmap(fn, theta)
        pred = w * lva + (1 - w) * p_va
        return np.mean(np.sum((pred - yva) ** 2, axis=1))

    forms = {
        '指数衰减 exp': (lambda k, t: t[0] * np.exp(-(k - 1) / t[1]),
                         [0.45, 2.5], [(0.05, 1), (0.3, 20)], 2),
        '拉伸指数': (lambda k, t: t[0] * np.exp(-(t[1] * (k - 1)) ** t[2]),
                     [0.45, 0.5, 0.8], [(0.05, 1), (0.01, 3), (0.1, 3)], 3),
        '幂律衰减': (lambda k, t: t[0] * (1 + t[1] * (k - 1)) ** (-t[2]),
                     [0.45, 0.5, 1.5], [(0.05, 1), (0.01, 10), (0.1, 6)], 3),
        '线性衰减': (lambda k, t: np.maximum(0, t[0] - t[1] * (k - 1)),
                     [0.45, 0.05], [(0.05, 1), (0.001, 0.5)], 2),
    }
    out_rows = []
    for name, (fn, p0, bnds, np_) in forms.items():
        r = minimize(lambda t: loss(fn, t), np.array(p0), method='L-BFGS-B', bounds=bnds)
        err = loss(fn, r.x)
        rms = rmse(wmap(fn, r.x) * lva + (1 - wmap(fn, r.x)) * p_va, yva)
        aic = nva * np.log(rms ** 2) + 2 * np_
        out_rows.append((name, np_, rms, float(np.sqrt(rms ** 2)), aic, r.x))
        print('  %-8s 参数%d  验证RMSE=%.4f  AIC=%.1f  参数=%s'
              % (name, np_, rms, aic, np.round(r.x, 3)))
    # 逐档自由标定（9 参数）
    dlt = lva - p_va
    r0 = yva - p_va
    w_f = np.zeros_like(kva, dtype=float)
    for kk in range(1, 25):
        s = kva == kk
        if s.sum() < 20:
            continue
        den = float(np.sum(dlt[s] * dlt[s]))
        w_f[s] = np.clip(np.sum(dlt[s] * r0[s]) / max(den, 1e-12), 0, 1)
    rms_f = rmse(w_f[:, None] * lva + (1 - w_f[:, None]) * p_va, yva)
    aic_f = nva * np.log(rms_f ** 2) + 2 * 9
    out_rows.append(('逐档自由标定', 9, rms_f, rms_f, aic_f, '—'))
    print('  %-8s 参数%d  验证RMSE=%.4f  AIC=%.1f' % ('逐档自由标定', 9, rms_f, aic_f))
    res = pd.DataFrame(out_rows, columns=['形式', '参数数', '验证RMSE', 'RMSE', 'AIC', '最优参数'])
    res.to_csv(os.path.join(out, 'exp_autocorr_forms.csv'), index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_autocorr_forms.csv')
    print('\n判读：若指数形式在参数数与RMSE的权衡上不劣于更灵活形式，则式(7)的低维选择成立；')
    print('     若指数明显劣于其它形式，应如实报告并按最优形式改写2.4节。')


if __name__ == '__main__':
    main()
