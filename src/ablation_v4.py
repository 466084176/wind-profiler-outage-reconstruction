#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融 v4：闭式权重估计 + 2×2 维数配置

回答四个问题：
  1. 常数权重的最优解是多少（无约束 OLS，带符号）；
  2. 逐档权重的无约束 OLS 解、SE、以及截断到 [0,1] 后的测试表现；
  3. 14/15/16/17 四种配置下，“直接建模”与“加 GAW”各是多少（分解 +0.7% 来源）；
  4. 2 参数指数式 w=a·e^{-(k-1)/τ} 与 9 档自由标定差多少（极简性测量）。

权重估计（给定预测 m 与持续性 p，目标 y）：
  ŷ = m + w(p−m)  ⇒  w* = Σ(p−m)(y−m) / Σ(p−m)²
  SE = sqrt( s² / Σ(p−m)² )，s² = RSS/(n−1)

用法：
  python3 ablation_v4.py --data data

输出：out/ablation_v4.csv、out/ablation_v4.txt
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from train_lowlevel import score, SEED, ITERS, LR
from gap_nested import LAGS

warnings.filterwarnings('ignore')

TIME = ['z', 'logz', 'h', 'mon', 'alt']
OWN = ['u10', 'v10', 'spd10']
STAB = ['lapse']
NBS = ['nb_u', 'nb_v', 'nb_spd']
NBP = ['nb_pu', 'nb_pv']
A14 = OWN + TIME + STAB + NBS + NBP

CONFIGS = {
    '14(基准)': A14,
    '15(+gap)': A14 + ['gap'],
    '16(+last)': A14 + ['last_u', 'last_v'],
    '17(+gap+last)': A14 + ['gap', 'last_u', 'last_v'],
}
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def ols_w(p, m, y, mask):
    """单组样本上的无约束 OLS 权重与标准误"""
    d = (p - m)[mask]
    r = (y - m)[mask]
    den = float(np.sum(d * d))
    n = int(mask.sum())
    if den < 1e-12 or n < 3:
        return 0.0, float('nan')
    w = float(np.sum(d * r)) / den
    e = r - w * d
    s2 = float(np.sum(e * e)) / max(n - 1, 1)
    se = float(np.sqrt(s2 / den))
    return w, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--iters', type=int, default=ITERS)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression

    t0 = time.time()
    m_ = pd.read_pickle(os.path.join(out_dir, '_cache_m.pkl'))
    m_ = m_.dropna(subset=['nb_pu', 'nb_pv']).reset_index(drop=True)
    df = pd.read_pickle(os.path.join(out_dir, '_cache_nested_%d.pkl' % args.segments))
    df['sid'] = df.sid.astype(str)

    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = df[df.block.isin(set(blocks[:int(n * .6)]))]
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))].reset_index(drop=True)
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    y = te[['u', 'v']].values
    yva = va[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    lva = va[['last_u', 'last_v']].values
    kv, kt = va.gap.values, te.gap.values
    print('训练 %d / 验证 %d / 测试 %d（%d 段）'
          % (len(tr), len(va), len(te), te.block.nunique()), flush=True)

    rows = []
    detail = []

    def add(cfg, method, p, note=''):
        p = np.asarray(p, dtype='float64')
        ok = np.isfinite(p).all(1)
        r = score(y[ok], p[ok])
        r.update(config=cfg, method=method, n=int(ok.sum()), note=note)
        rows.append(r)
        print('%-14s %-16s RMSE %.3f  风向 %5.1f°  %s' % (cfg, method, r['rmse'], r['dir_mae'], note), flush=True)

    # ---------- 气候态 ----------
    cl = tr.groupby(['sid', 'mon', 'h', 'z'])[['u', 'v']].mean().reset_index()
    cm = {(r.sid, r.mon, r.h, r.z): (r.u, r.v) for r in cl.itertuples()}
    fb = tr[['u', 'v']].mean().values
    add('—', '气候态', np.array([cm.get((s, mo, hh, z), fb)
                                for s, mo, hh, z in zip(te.sid, te.mon, te.h, te.z)]))

    for cfg, cols in CONFIGS.items():
        Xtr = tr[cols].values.astype('float32')
        Xva = va[cols].values.astype('float32')
        Xte = te[cols].values.astype('float32')
        p_te = np.zeros((len(te), 2)); p_va = np.zeros((len(va), 2))
        for j, c in enumerate(['u', 'v']):
            mdl = HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=LR,
                                                random_state=SEED)
            mdl.fit(Xtr, tr[c].values)
            p_te[:, j] = mdl.predict(Xte)
            p_va[:, j] = mdl.predict(Xva)
        add(cfg, '直接建模', p_te, '%d 维' % len(cols))

        # 常数权重：网格（非负）与 OLS（无约束）
        wc_grid = min(GRID, key=lambda x: score(yva, x * lva + (1 - x) * p_va)['rmse'])
        wc_ols, wc_se = ols_w(lva, p_va, yva, np.ones(len(lva), bool))
        add(cfg, '常数权重(网格)', wc_grid * lte + (1 - wc_grid) * p_te, 'w=%.2f' % wc_grid)
        add(cfg, '常数权重(OLS)', wc_ols * lte + (1 - wc_ols) * p_te, 'w=%.3f±%.3f' % (wc_ols, wc_se))
        # OLS 截断到 [0,1]
        wcp = float(np.clip(wc_ols, 0, 1))
        add(cfg, '常数权重(OLS截断)', wcp * lte + (1 - wcp) * p_te, 'w=%.2f' % wcp)
        detail.append(dict(config=cfg, item='常数w_网格', value=wc_grid, se=np.nan))
        detail.append(dict(config=cfg, item='常数w_OLS', value=wc_ols, se=wc_se))

        # 逐档：累计口径
        wg_grid, wg_ols, wg_ols_se = {}, {}, {}
        for L in LAGS:
            s = (kv <= L)
            if s.sum() < 200:
                continue
            wg_grid[L] = min(GRID, key=lambda x: score(yva[s], x * lva[s] + (1 - x) * p_va[s])['rmse'])
            wg_ols[L], wg_ols_se[L] = ols_w(lva, p_va, yva, s)

        def build(wmap, clip=None):
            arr = np.zeros(len(te))
            for i, k in enumerate(kt):
                L = min(wmap, key=lambda z: abs(z - k))
                arr[i] = wmap.get(L, 0.0)
            return np.clip(arr, *clip) if clip else arr

        ag = build(wg_grid)
        ao = build(wg_ols)
        ac = build(wg_ols, (0, 1))
        add(cfg, 'GAW(网格)', ag[:, None] * lte + (1 - ag[:, None]) * p_te,
            ' '.join('%d:%.2f' % (a, b) for a, b in sorted(wg_grid.items())))
        add(cfg, 'GAW(OLS)', ao[:, None] * lte + (1 - ao[:, None]) * p_te,
            ' '.join('%d:%.2f' % (a, b) for a, b in sorted(wg_ols.items())))
        add(cfg, 'GAW(OLS截断)', ac[:, None] * lte + (1 - ac[:, None]) * p_te, '截断到 [0,1]')

        # 保序回归（单调不增）
        ks = sorted(wg_ols)
        iso = IsotonicRegression(increasing=False, out_of_bounds='clip')
        wi = iso.fit_transform(np.array(ks, float), np.array([wg_ols[k] for k in ks], float))
        w_iso = {k: float(v) for k, v in zip(ks, wi)}
        add(cfg, 'GAW(保序)', build(w_iso)[:, None] * lte + (1 - build(w_iso)[:, None]) * p_te,
            '单调不增')

        # 2 参数指数式
        best = (None, 1e18)
        for tau in np.arange(0.5, 40.0, 0.1):
            e = np.exp(-(np.array(ks, float) - 1) / tau)
            a = float(np.sum(np.array([wg_ols[k] for k in ks]) * e) / np.sum(e * e))
            r = float(np.sum((a * e - np.array([wg_ols[k] for k in ks])) ** 2))
            if r < best[1]:
                best = (tau, r, a)
        tau, _, a = best
        w_exp = {k: a * np.exp(-(k - 1) / tau) for k in ks}
        add(cfg, 'GAW(指数2参)', build(w_exp)[:, None] * lte + (1 - build(w_exp)[:, None]) * p_te,
            'a=%.3f τ=%.1f' % (a, tau))
        detail.append(dict(config=cfg, item='指数a', value=a, se=tau))

        for k in ks:
            detail.append(dict(config=cfg, item='w(%d)' % k, value=wg_ols[k], se=wg_ols_se[k]))

    out = pd.DataFrame(rows)[['config', 'method', 'rmse', 'mae', 'dir_mae', 'bias', 'n', 'note']]
    out.to_csv(os.path.join(out_dir, 'ablation_v4.csv'), index=False, encoding='utf-8-sig')
    det = pd.DataFrame(detail)
    det.to_csv(os.path.join(out_dir, 'ablation_v4_detail.csv'), index=False, encoding='utf-8-sig')

    lines = ['表 A　各配置 × 各权重估计（测试 %d 样本）' % len(te), '', out.round(3).to_string(index=False),
             '', '表 B　权重与标准误', '', det.round(3).to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'ablation_v4.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
