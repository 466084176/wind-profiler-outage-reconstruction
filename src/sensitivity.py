#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参数敏感性：四条曲线（复用 baselines_v3 的缓存与划分，不重跑主实验）

  ① 邻站数 k = 3/5/7/9        —— 反距离加权随邻站数的变化（纯空间，可精确定义）
  ② 训练段数 = 100/200/360    —— 样本量—误差学习曲线
  ③ 门控网格步长 = 0.05/0.10/0.20
  ④ 分档粒度 = 5/9/24 档

用法：
  python3 sensitivity.py --data data

输出：out/sensitivity.csv、out/sensitivity.txt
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
GEN = ['u10', 'v10', 'spd10', 'lapse', 'z', 'logz', 'h', 'mon', 'alt']
ENR = GEN + ['nb_u', 'nb_v', 'nb_spd', 'nb_pu', 'nb_pv', 'last_u', 'last_v', 'gap']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import HistGradientBoostingRegressor

    t0 = time.time()
    m = pd.read_pickle(os.path.join(out_dir, '_cache_m.pkl'))
    m = m.dropna(subset=['nb_pu', 'nb_pv']).reset_index(drop=True)
    df = pd.read_pickle(os.path.join(out_dir, '_cache_nested_%d.pkl' % args.segments))
    df['sid'] = df.sid.astype(str)

    st = pd.read_csv(os.path.join(args.data, 'stations.csv'), encoding='utf-8-sig')
    st.columns = [c.strip() for c in st.columns]
    sidc = 'Station_Id_C' if 'Station_Id_C' in st.columns else st.columns[0]
    st[sidc] = st[sidc].astype(str)
    st['Lat'] = pd.to_numeric(st['Lat'], errors='coerce')
    st['Lon'] = pd.to_numeric(st['Lon'], errors='coerce')
    st = st.dropna(subset=['Lat', 'Lon']).set_index(sidc)
    st['x'] = st.Lon * 111.0 * np.cos(np.deg2rad(st.Lat))
    st['y'] = st.Lat * 111.0

    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = df[df.block.isin(set(blocks[:int(n * .6)]))]
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))]
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    va = va.reset_index(drop=True)
    y = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    yva = va[['u', 'v']].values
    lva = va[['last_u', 'last_v']].values
    print('训练 %d（%d 段）/ 验证 %d / 测试 %d（%d 段）'
          % (len(tr), tr.block.nunique(), len(va), len(te), te.block.nunique()), flush=True)

    rows = []

    def rec(curve, param, value, rmse, note=''):
        rows.append(dict(curve=curve, param=param, value=value, rmse=round(rmse, 3), note=note))
        print('%-14s %-12s %-8s RMSE %.3f  %s' % (curve, param, value, rmse, note), flush=True)

    # ---------- ① 邻站数（IDW）----------
    obs = {(r.sid, r.hour, r.z): (r.u, r.v) for r in m.itertuples()}
    sxy = {s: (st.loc[s, 'x'], st.loc[s, 'y']) for s in st.index if s in set(m.sid.astype(str))}
    cache_nb = {}
    idw_preds = {}
    for i, r in enumerate(te.itertuples()):
        pts = []
        for s in sxy:
            if s == r.sid or (s, r.hour, r.z) not in obs:
                continue
            d = np.hypot(sxy[s][0] - sxy[r.sid][0], sxy[s][1] - sxy[r.sid][1]) if r.sid in sxy else np.nan
            if np.isfinite(d):
                pts.append((d, obs[(s, r.hour, r.z)]))
        pts.sort(key=lambda x: x[0])
        cache_nb[i] = pts
    for K in (3, 5, 7, 9):
        pred = np.full((len(te), 2), np.nan)
        for i, pts in cache_nb.items():
            p = pts[:K]
            if len(p) < 2:
                continue
            w = np.array([1.0 / max(d, 1.0) ** 2 for d, _ in p])   # 与 profile_feats 一致：1/d^2、下限 1 km
            v = np.array([v for _, v in p])
            pred[i] = (w[:, None] * v).sum(0) / w.sum()
        ok = np.isfinite(pred).all(1)
        rec('①邻站数', 'k', K, score(y[ok], pred[ok])['rmse'], 'IDW，n=%d' % ok.sum())
        idw_preds[K] = pred

    # ---------- 基模型（全量训练段）----------
    Xtr = tr[ENR].values.astype('float32')
    Xva = va[ENR].values.astype('float32')
    Xte = te[ENR].values.astype('float32')
    p_te = np.zeros((len(te), 2))
    p_va = np.zeros((len(va), 2))
    for j, c in enumerate(['u', 'v']):
        mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR, random_state=SEED)
        mdl.fit(Xtr, tr[c].values)
        p_te[:, j] = mdl.predict(Xte)
        p_va[:, j] = mdl.predict(Xva)
    rec('基准', '全量', '—', score(y, p_te)['rmse'], 'w≡0')

    # ---------- ② 训练段数 ----------
    tr_blocks = tr.block.unique()
    for nseg in (100, 200, 360):
        if nseg > len(tr_blocks):
            continue
        rb = np.random.default_rng(SEED).choice(tr_blocks, size=nseg, replace=False)
        sub = tr[tr.block.isin(set(rb))]
        Xs = sub[ENR].values.astype('float32')
        p = np.zeros((len(te), 2))
        for j, c in enumerate(['u', 'v']):
            mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR, random_state=SEED)
            mdl.fit(Xs, sub[c].values)
            p[:, j] = mdl.predict(Xte)
        rec('②训练段数', '段', nseg, score(y, p)['rmse'], 'w≡0')

    # ---------- ③ 门控网格步长 ----------
    def calib(grid):
        w_by, wg = {}, np.zeros(len(te))
        for L in LAGS:
            s = (va.gap <= L).values
            if s.sum() < 200:
                continue
            w_by[L] = min(grid, key=lambda x: score(yva[s], x * lva[s] + (1 - x) * p_va[s])['rmse'])
        for i, k in enumerate(te.gap.values):
            L = min(w_by, key=lambda z: abs(z - k))
            wg[i] = w_by.get(L, 0.0)
        return wg

    for step in (0.05, 0.10, 0.20):
        g = np.round(np.arange(0, 1 + 1e-9, step), 3)
        wg = calib(g)
        rec('③网格步长', 'step', step, score(y, wg[:, None] * lte + (1 - wg[:, None]) * p_te)['rmse'],
            '%d 个候选' % len(g))

    # ---------- ④ 分档粒度 ----------
    for name, knots in (('24档', list(range(1, 25))), ('9档', list(LAGS)), ('5档', [1, 3, 8, 16, 24])):
        grid = np.round(np.arange(0, 1.0001, 0.05), 2)
        w_by, wg = {}, np.zeros(len(te))
        for L in knots:
            s = (va.gap <= L).values
            if s.sum() < 200:
                continue
            w_by[L] = min(grid, key=lambda x: score(yva[s], x * lva[s] + (1 - x) * p_va[s])['rmse'])
        for i, k in enumerate(te.gap.values):
            L = min(w_by, key=lambda z: abs(z - k))
            wg[i] = w_by.get(L, 0.0)
        rec('④分档粒度', '档数', name, score(y, wg[:, None] * lte + (1 - wg[:, None]) * p_te)['rmse'],
            '非零档 %d' % sum(1 for v in w_by.values() if v > 0))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, 'sensitivity.csv'), index=False, encoding='utf-8-sig')
    lines = ['参数敏感性（测试 %d 样本 / %d 段）' % (len(te), te.block.nunique()), '',
             out.to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'sensitivity.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
