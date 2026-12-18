#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
表5 累积消融（0→8→9→12→14 维，GBDT 直接建模）
与主实验同一划分（SEED 42，60/20/20）、同一矢量 RMSE 口径。
0 维（气候态）取 final_table 的 clim=8.362；本脚本产出 8/9/12/14 维。
用法：
  python3 exp_cumulative.py --data data
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

try:
    from train_lowlevel import score, SEED, ITERS, LR
except ImportError:
    SEED, ITERS, LR = 42, 250, 0.06

BASE = ['z', 'logz', 'h', 'mon', 'alt']
OWN = ['u10', 'v10', 'spd10']
STAB = ['lapse']
NBS = ['nb_u', 'nb_v', 'nb_spd']
NBP = ['nb_pu', 'nb_pv']
STEPS = [
    ('②本站地面风(8维)', BASE + OWN),
    ('③+层结(9维)', BASE + OWN + STAB),
    ('④+邻站地面风(12维)', BASE + OWN + STAB + NBS),
    ('⑤+邻站同高度廓线(14维)', BASE + OWN + STAB + NBS + NBP),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import HistGradientBoostingRegressor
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
    yte = te[['u', 'v']].values
    print('训练 %d / 验证 %d / 测试 %d' % (len(tr), len(va), len(te)), flush=True)

    rows = []
    for name, cols in STEPS:
        imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[cols].values)
        Xtr = imp.transform(tr[cols].values).astype('float32')
        Xte = imp.transform(te[cols].values).astype('float32')
        p = np.zeros((len(te), 2), dtype='float32')
        for j, c in enumerate(['u', 'v']):
            mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR,
                                                random_state=SEED)
            mdl.fit(Xtr, tr[c].values.astype('float32'))
            p[:, j] = mdl.predict(Xte)
        r = score(yte, p)
        r.update(config=name, dim=len(cols))
        rows.append(r)
        print('%-22s %d维  RMSE %.3f  风向 %.1f°  bias %.3f'
              % (name, len(cols), r['rmse'], r['dir_mae'], r['bias']), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, 'exp_cumulative.csv'), index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_cumulative.csv')
    print('对照：14维+门控(精确k)=3.911（final_table）；0维气候态=8.362。')


if __name__ == '__main__':
    main()
