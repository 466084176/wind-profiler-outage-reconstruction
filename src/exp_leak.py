#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E7 泄漏检验与测试段代表性（3.1 节口径）
1) 打乱训练标签重训 RF → 测试 RMSE 应与持续性同级（若异常偏低=泄漏）
2) 全 600 段的 k=1 持续性误差 vs 测试 120 段的 k=1 持续性误差
用法：
  python3 exp_leak.py --data data
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

try:
    from train_lowlevel import SEED
except ImportError:
    SEED = 42

F14 = ['u10', 'v10', 'spd10', 'lapse', 'nb_u', 'nb_v', 'nb_spd',
       'nb_pu', 'nb_pv', 'z', 'logz', 'h', 'mon', 'alt']


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    df = pd.read_pickle(os.path.join(out, '_cache_nested_%d.pkl' % args.segments))
    df['sid'] = df.sid.astype(str)
    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = df[df.block.isin(set(blocks[:int(n * .6)]))]
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    yte = te[['u', 'v']].values

    # 1) 全 600 段 k=1 持续性误差（用训练+验证+测试的全体？——原口径为全部600段的 k=1 样本）
    k1_all = df[df.gap == 1]
    r_all = rmse(k1_all[['last_u', 'last_v']].values, k1_all[['u', 'v']].values)
    k1_te = te[te.gap == 1]
    r_te = rmse(k1_te[['last_u', 'last_v']].values, k1_te[['u', 'v']].values)
    print('k=1 持续性误差：全部600段 %.3f ｜ 测试120段 %.3f（n=%d）'
          % (r_all, r_te, len(k1_te)), flush=True)

    # 2) 泄漏检验：打乱训练标签
    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    Xtr = imp.transform(tr[F14].values)
    Xte = imp.transform(te[F14].values)
    y_tr = tr[['u', 'v']].values.copy()
    rr = np.random.default_rng(SEED + 7)
    rr.shuffle(y_tr)  # 打乱标签
    p = np.zeros((len(te), 2), dtype='float32')
    for j, c in enumerate(['u', 'v']):
        mdl = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                    random_state=SEED).fit(Xtr, y_tr[:, j])
        p[:, j] = mdl.predict(Xte)
    print('打乱标签重训：测试RMSE %.3f（持续性 %.3f）'
          % (rmse(p, yte), rmse(te[['last_u', 'last_v']].values, yte)), flush=True)

    pd.DataFrame([dict(k1_all=r_all, k1_test=r_te, shuffled_rmse=rmse(p, yte))]).to_csv(
        os.path.join(out, 'exp_leak.csv'), index=False, encoding='utf-8-sig')
    print('saved out/exp_leak.csv')


if __name__ == '__main__':
    main()
