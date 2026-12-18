#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
低空风廓线重建 · 消融 / 分层 / 效率（加速版）

相对上一版的改动：
  - 折数可调（默认 5 折，即留两站），拟合次数减半
  - boosting 轮数可调（默认 250）
  - 按折并行（默认 4 进程），并强制单线程避免争核
  - 变体精简为 5 个（v1/v2 已在主实验中得到，可对照）

用法：
  python3 ablation_lowlevel.py --data data
  python3 ablation_lowlevel.py --data ... --folds 5 --iters 250 --jobs 4
  python3 ablation_lowlevel.py --data ... --quick        # 30% 抽样，再快一倍

输出：out/ablation.csv、out/stratified.csv、out/efficiency.txt
"""
import os
# 必须在导入 sklearn 之前设置，避免每个进程开满线程互相抢核
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse      # noqa: E402
import gc            # noqa: E402
import pickle        # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

from train_lowlevel import (load, surface_feats, profile_feats,  # noqa: E402
                            uv, loglaw, score, SEED)

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(SEED)

BASE_COLS = ['u10', 'v10', 'spd10', 'logz', 'sin_h', 'cos_h', 'sin_m', 'cos_m', 'z']
NB_SURF = ['nb_u', 'nb_v', 'nb_spd', 'nb_alt', 'alt', 'alt_diff', 'nb_dist', 'nb_spd_diff']
STAB = ['lapse', 'T']
NB_PROF = ['nb_pu', 'nb_pv', 'nb_pd', 'nb_n']
HIST = ['pu', 'pv']

VARIANTS = {
    'v1 仅本站地面风': BASE_COLS,
    'v2 邻站+层结': BASE_COLS + NB_SURF + STAB,
    'v3 完整模型': BASE_COLS + NB_SURF + STAB + NB_PROF + HIST,
    'v3-去邻站廓线': BASE_COLS + NB_SURF + STAB + HIST,
    'v3-去本站历史': BASE_COLS + NB_SURF + STAB + NB_PROF,
    'v3-去温度层结': BASE_COLS + NB_SURF + NB_PROF + HIST,
    'v3-去邻站地面风': BASE_COLS + STAB + NB_PROF + HIST,
}


def build_table(data_dir):
    w, s, st = load(data_dir)
    sf = surface_feats(w, s)
    rows = []
    for row in w.itertuples():
        k = (row.Station_Id_C, row.hour)
        if k in sf:
            rows.append((row.Index, row.Station_Id_C, row.hour, row.z, row.u, row.v,
                         row.mon, row.hh) + sf[k])
    cols = ['idx', 'sid', 'hour', 'z', 'u', 'v', 'mon', 'hh',
            'u10', 'v10', 'spd10', 'alt', 'T', 'nb_u', 'nb_v', 'nb_spd',
            'nb_alt', 'nb_dist', 'lapse']
    m = pd.DataFrame(rows, columns=cols)
    del rows, w, s, sf
    gc.collect()

    wr = pd.read_csv(os.path.join(data_dir, 'wpr.csv'), dtype={'Station_Id_C': str},
                     parse_dates=['Datetime'],
                     usecols=['Station_Id_C', 'Datetime', 'Heigh_Alti', 'WIN_S', 'WIN_D'])
    wr['u'], wr['v'] = uv(wr['WIN_S'], wr['WIN_D'])
    wr['z'] = pd.to_numeric(wr['Heigh_Alti'], errors='coerce').round().astype('int16')
    wr['hour'] = wr['Datetime'].dt.floor('h')
    wr = wr.dropna(subset=['u', 'v', 'z'])
    # 与主表一致：逐小时取均值
    wr = wr.groupby(['Station_Id_C', 'hour', 'z'], as_index=False).agg(
        u=('u', 'mean'), v=('v', 'mean'))
    pf = profile_feats(wr, st)
    lookup = pd.DataFrame(m[['sid', 'hour', 'z']].apply(
        lambda r: pf.get((r.sid, r.hour, r.z)), axis=1).tolist(),
        index=m.index, columns=['nb_pu', 'nb_pv', 'nb_pd', 'nb_n', 'pu', 'pv'])
    m[['nb_pu', 'nb_pv', 'nb_pd', 'nb_n', 'pu', 'pv']] = lookup
    del wr, pf
    gc.collect()

    m['logz'] = np.log(m['z'].values)
    m['sin_h'] = np.sin(2 * np.pi * m['hh'].values / 24)
    m['cos_h'] = np.cos(2 * np.pi * m['hh'].values / 24)
    m['sin_m'] = np.sin(2 * np.pi * m['mon'].values / 12)
    m['cos_m'] = np.cos(2 * np.pi * m['mon'].values / 12)
    m['alt_diff'] = m['alt'] - m['nb_alt']
    m['nb_spd_diff'] = m['nb_spd'] - m['spd10']
    return m


def mat(df, cols):
    return np.column_stack([df[c].values for c in cols]).astype('float32')


def fit_one_fold(tr, te, cols, iters, lr, z0):
    """在一个折上训练并预测；返回 y、预测、对数律基线、分层用的元数据"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    Xtr = mat(tr, cols)
    Xte = mat(te, cols)
    p = np.zeros((len(te), 2), dtype='float32')
    for j, c in enumerate(['u', 'v']):
        mdl = HistGradientBoostingRegressor(max_iter=iters, learning_rate=lr, random_state=SEED)
        mdl.fit(Xtr, tr[c].values)
        p[:, j] = mdl.predict(Xte)
    y = te[['u', 'v']].values.astype('float32')
    pl = np.column_stack([loglaw(te.u10.values, te.z.values, z0),
                          loglaw(te.v10.values, te.z.values, z0)]).astype('float32')
    meta = np.column_stack([te.z.values, te.lapse.values,
                            np.linalg.norm(y, axis=1)]).astype('float32')
    return y, p, pl, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--iters', type=int, default=250)
    ap.add_argument('--lr', type=float, default=0.06)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')
    os.makedirs(out_dir, exist_ok=True)

    from joblib import Parallel, delayed

    t_start = time.time()
    m = build_table(args.data)
    print('样本 %d' % len(m), flush=True)
    if args.quick:
        keep = RNG.choice(len(m), size=max(2000, int(len(m) * 0.3)), replace=False)
        m = m.iloc[keep].reset_index(drop=True)
        print('快速模式：%d' % len(m), flush=True)

    Z0 = np.round(np.arange(0.005, 0.51, 0.005), 4)
    errs = [np.mean((loglaw(m.u10.values, m.z.values, z) - m.u.values) ** 2) +
            np.mean((loglaw(m.v10.values, m.z.values, z) - m.v.values) ** 2) for z in Z0]
    z0 = Z0[int(np.argmin(errs))]
    print('标定 z0 = %.3f' % z0, flush=True)

    sids = sorted(m.sid.unique())
    RNG.shuffle(sids)
    folds = [sids[i::args.folds] for i in range(args.folds)]
    folds = [f for f in folds if len(f)]
    print('%d 折，每折留出 %s' % (len(folds), [len(f) for f in folds]), flush=True)

    ab_rows, detail = [], None
    for name, cols in VARIANTS.items():
        t0 = time.time()
        res = Parallel(n_jobs=args.jobs)(
            delayed(fit_one_fold)(m[~m.sid.isin(f)], m[m.sid.isin(f)],
                                  cols, args.iters, args.lr, z0)
            for f in folds)
        y = np.vstack([r[0] for r in res])
        p = np.vstack([r[1] for r in res])
        r = score(y, p)
        r.update(variant=name, nfeat=len(cols), sec=round(time.time() - t0, 1))
        ab_rows.append(r)
        print('%-18s RMSE %.3f  风向 %.1f°  (%.0fs)'
              % (name, r['rmse'], r['dir_mae'], r['sec']), flush=True)
        if name == 'v3 完整模型':
            meta = np.vstack([r2[3] for r2 in res])
            pl = np.vstack([r2[2] for r2 in res])
            detail = dict(y=y, p=p, pl=pl, z=meta[:, 0], lapse=meta[:, 1], spd=meta[:, 2])

    df_ab = pd.DataFrame(ab_rows)[['variant', 'nfeat', 'rmse', 'mae', 'dir_mae', 'bias', 'n', 'sec']]
    base = float(df_ab.loc[df_ab.variant == 'v3 完整模型', 'rmse'].iloc[0])
    df_ab['vs_full_%'] = (df_ab.rmse / base - 1) * 100
    df_ab.to_csv(os.path.join(out_dir, 'ablation.csv'), index=False, encoding='utf-8-sig')
    print('\n=== 消融（相对完整模型）===')
    print(df_ab[['variant', 'nfeat', 'rmse', 'dir_mae', 'vs_full_%']]
          .to_string(index=False, float_format=lambda v: '%.2f' % v))

    if detail:
        strata = []
        for label, mask in (
                ('强风 >8 m/s', detail['spd'] > 8),
                ('弱风 ≤8 m/s', detail['spd'] <= 8),
                ('逆温 lapse>0.5', detail['lapse'] > 0.5),
                ('中性 -5~0.5', (detail['lapse'] > -5) & (detail['lapse'] <= 0.5)),
                ('不稳定 <-5', detail['lapse'] <= -5)):
            if mask.sum() < 100:
                continue
            for nm, pp in (('loglaw', detail['pl'][mask]), ('v3', detail['p'][mask])):
                r = score(detail['y'][mask], pp)
                strata.append(dict(stratum=label, method=nm, rmse=r['rmse'],
                                   dir_mae=r['dir_mae'], n=r['n']))
        df_st = pd.DataFrame(strata)
        df_st.to_csv(os.path.join(out_dir, 'stratified.csv'), index=False, encoding='utf-8-sig')
        print('\n=== 分层 ===')
        print(df_st.to_string(index=False, float_format=lambda v: '%.2f' % v))

    # 效率
    from sklearn.ensemble import HistGradientBoostingRegressor
    X = mat(m, BASE_COLS + NB_SURF + STAB + NB_PROF + HIST)
    t0 = time.time()
    mdl = HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=args.lr, random_state=SEED)
    mdl.fit(X, m['u'].values)
    train_s = time.time() - t0
    t0 = time.time()
    for _ in range(10):
        mdl.predict(X[:5000])
    infer_ms = (time.time() - t0) / 10 * 1000
    size_kb = len(pickle.dumps(mdl)) / 1024
    txt = ('样本 %d，特征 %d\n训练耗时 %.1f s\n推理时延 %.1f ms / 5000 样本\n模型体积 %.0f KB\n'
           % (len(m), X.shape[1], train_s, infer_ms, size_kb))
    with open(os.path.join(out_dir, 'efficiency.txt'), 'w', encoding='utf-8') as f:
        f.write(txt)
    print('\n=== 效率 ===\n' + txt)
    print('总耗时 %.0f s，结果写入 %s' % (time.time() - t_start, out_dir))


if __name__ == '__main__':
    main()
