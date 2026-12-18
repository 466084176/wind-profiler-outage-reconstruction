#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 学习曲线：解耦 vs 耦合（回答审稿意见 (4)，3.5 节）

设计（按《论文修改建议.pdf》第12-13页）：
  N ∈ {50,100,150,200,250,300,360} 个训练段，每档 --reps 次独立随机抽样
  M1 解耦      RF(14 维，不含 k/y_p) + 双参数解析门控（每档 N 重新标定）
  M2 耦合-RF   RF(14 维 + k + y_p)
  M3 耦合-GBDT GBDT(14 维 + k + y_p)   —— 换学习器，排除“树容量不够”
  M4 柔性门控  RF(14 维) + 9 档自由标定 —— 排除“指数形状表达不了”
  验证集(120)与测试集(120)固定；超参数不随 N 调整。

用法：
  python3 exp_learning_curve.py --data . --reps 1          # 快速（约 30 min）
  python3 exp_learning_curve.py --data . --reps 3          # 正式（约 1.5 h，报告均值±SD）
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
NS = [50, 100, 150, 200, 250, 300, 360]


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def fit_gate_analytic(va, p_va):
    yva = va[['u', 'v']].values
    lva = va[['last_u', 'last_v']].values
    kv = va.gap.values
    rows = []
    for k in range(1, 25):
        s = kv == k
        if s.sum() < 50:
            continue
        d = (lva - p_va)[s]
        r = (yva - p_va)[s]
        den = float(np.sum(d * d))
        if den < 1e-12:
            continue
        w = float(np.sum(d * r) / den)
        res = r - w * d
        se = float(np.sqrt(np.sum(res ** 2) / ((2 * s.sum() - 1) * max(den, 1e-12))))
        rows.append((k, w, max(se, 1e-3)))
    g = pd.DataFrame(rows, columns=['k', 'w', 'se'])
    g = g[(g.w > 1e-3) & (g.k <= 8)]
    x = g.k.values - 1.0
    y = np.log(g.w.values)
    wt = 1.0 / (g.se.values / g.w.values) ** 2
    sw, sx, sy = wt.sum(), (wt * x).sum(), (wt * y).sum()
    sxx, sxy = (wt * x * x).sum(), (wt * x * y).sum()
    b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    return float(np.exp((sy - b * sx) / sw)), float(-1.0 / b)


def fit_gate_free(va, p_va):
    yva = va[['u', 'v']].values
    lva = va[['last_u', 'last_v']].values
    kv = va.gap.values
    ws = {}
    for k in range(1, 25):
        s = kv == k
        if s.sum() < 50:
            continue
        d = (lva - p_va)[s]
        r = (yva - p_va)[s]
        den = float(np.sum(d * d))
        if den > 1e-12:
            ws[k] = float(np.clip(np.sum(d * r) / den, 0, 1))
    return ws


def apply_gate(p, l, k, wmap=None, a=None, tau=None):
    if wmap is not None:
        ks = sorted(wmap)
        w = np.interp(np.clip(k, ks[0], ks[-1]), ks, [wmap[x] for x in ks])
    else:
        w = np.clip(a * np.exp(-(k - 1) / tau), 0, 1)
    w = w[:, None]
    return w * l + (1 - w) * p


def coup(imp, frame):
    return np.hstack([imp.transform(frame[F14].values),
                      frame[['gap', 'last_u', 'last_v']].values])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--reps', type=int, default=1)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')
    os.makedirs(out, exist_ok=True)

    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer

    df = pd.read_pickle(os.path.join(out, '_cache_nested_%d.pkl' % args.segments))
    df['sid'] = df.sid.astype(str)
    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr_all = df[df.block.isin(set(blocks[:int(n * .6)]))]
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))].reset_index(drop=True)
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    tr_blocks = list(pd.unique(tr_all.block))
    print('训练 %d 段 / 验证 %d 段 / 测试 %d 段；reps=%d'
          % (len(tr_blocks), va.block.nunique(), te.block.nunique(), args.reps))

    yte = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    kte = te.gap.values

    rows = []
    for N in NS:
        acc = {m: [] for m in ('M1', 'M2', 'M3', 'M4')}
        at = []
        for rep in range(args.reps):
            rng2 = np.random.default_rng(SEED + rep)
            pick = rng2.permutation(tr_blocks)[:N]
            trN = tr_all[tr_all.block.isin(set(pick))]
            impN = SimpleImputer(strategy='median', add_indicator=True).fit(trN[F14].values)
            A_tr = impN.transform(trN[F14].values)
            A_va = impN.transform(va[F14].values)
            A_te = impN.transform(te[F14].values)
            C_tr, C_va, C_te = (coup(impN, trN), coup(impN, va), coup(impN, te))

            p_te = np.zeros((len(te), 2)); p_va = np.zeros((len(va), 2))
            for j, c in enumerate(['u', 'v']):
                rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                           random_state=SEED).fit(A_tr, trN[c].values)
                p_te[:, j] = rf.predict(A_te)
                p_va[:, j] = rf.predict(A_va)
            a, tau = fit_gate_analytic(va, p_va)
            wmap = fit_gate_free(va, p_va)
            acc['M1'].append(rmse(apply_gate(p_te, lte, kte, a=a, tau=tau), yte))
            acc['M4'].append(rmse(apply_gate(p_te, lte, kte, wmap=wmap), yte))
            at.append((a, tau))

            q_te = np.zeros((len(te), 2))
            for j, c in enumerate(['u', 'v']):
                rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                           random_state=SEED).fit(C_tr, trN[c].values)
                q_te[:, j] = rf.predict(C_te)
            acc['M2'].append(rmse(q_te, yte))

            g_te = np.zeros((len(te), 2))
            for j, c in enumerate(['u', 'v']):
                gb = GradientBoostingRegressor(n_estimators=250, learning_rate=0.05,
                                               max_depth=3, random_state=SEED)
                gb.fit(C_tr, trN[c].values)
                g_te[:, j] = gb.predict(C_te)
            acc['M3'].append(rmse(g_te, yte))

        rec = {'N': N, 'n_train': len(trN)}
        for m in ('M1', 'M2', 'M3', 'M4'):
            rec[m] = round(float(np.mean(acc[m])), 3)
            if args.reps > 1:
                rec[m + '_sd'] = round(float(np.std(acc[m])), 3)
        rec['a'] = round(float(np.mean([t[0] for t in at])), 3)
        rec['tau'] = round(float(np.mean([t[1] for t in at])), 2)
        rows.append(rec)
        print('N=%-4d  M1 %.3f | M2 %.3f | M3 %.3f | M4 %.3f | a=%.3f τ=%.2f'
              % (N, rec['M1'], rec['M2'], rec['M3'], rec['M4'], rec['a'], rec['tau']))

    res = pd.DataFrame(rows)
    csv = os.path.join(out, 'exp_learning_curve.csv')
    res.to_csv(csv, index=False, encoding='utf-8-sig')
    print('\n' + res.to_string(index=False))

    from scipy.optimize import curve_fit

    def f(n_, c, a_, b_):
        return c + a_ * n_ ** (-b_)

    print('\n渐近极限 RMSE(N)=c+a*N^(-b)：')
    for m in ('M1', 'M2', 'M3'):
        try:
            popt, _ = curve_fit(f, res.N.values.astype(float), res[m].values,
                                p0=[res[m].min() * 0.9, 5.0, 0.3],
                                bounds=([0, 0, 0.01], [20, 100, 3]), maxfev=20000)
            print('  %-3s c=%.3f  a=%.2f  b=%.3f' % (m, *popt))
        except Exception as e:
            print('  %-3s 失败 %s' % (m, e))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8,
                         'xtick.direction': 'in', 'ytick.direction': 'in',
                         'savefig.dpi': 600, 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(8.5 / 2.54, 7.0 / 2.54))
    sty = {'M1': ('k', '-', 'o', 'Decoupled (M1)'),
           'M2': ('0.55', '--', 's', 'Coupled RF (M2)'),
           'M3': ('0.25', '-.', '^', 'Coupled GBDT (M3)')}
    xx = np.linspace(min(NS), max(NS), 120)
    for m, (c_, ls, mk, lab) in sty.items():
        ax.plot(res.N, res[m], color=c_, ls=ls, marker=mk, ms=3, lw=0.9, mfc='w', label=lab)
        try:
            popt, _ = curve_fit(f, res.N.values.astype(float), res[m].values,
                                p0=[res[m].min() * 0.9, 5.0, 0.3],
                                bounds=([0, 0, 0.01], [20, 100, 3]), maxfev=20000)
            ax.plot(xx, f(xx, *popt), color=c_, ls=':', lw=0.6)
        except Exception:
            pass
    m4 = float(res.M4.mean())
    ax.axhline(m4, color='0.75', ls=(0, (1, 1)), lw=0.7)
    ax.text(max(NS), m4 + 0.008, 'M4 flexible gate', ha='right', fontsize=6)
    ax.set_xlabel('Number of training segments $N$')
    ax.set_ylabel('Test RMSE (m s$^{-1}$)')
    ax.grid(alpha=.25, lw=.4, ls=':')
    ax.legend(frameon=False, fontsize=6.2, loc='upper right')
    fig.tight_layout(pad=0.3)
    png = os.path.join(out, 'figs', 'exp_learning_curve.png')
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig.savefig(png, dpi=600, bbox_inches='tight', pad_inches=0.02, facecolor='white')
    print('saved', png)


if __name__ == '__main__':
    main()
