#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
嵌套缺口实验：同一批断测段，看误差随断测时长如何演化

与之前 gap_gate.py 的区别：
  旧做法：每个缺口长度独立随机抽样 600 段 → 各档不是同一批段，曲线会出现"倒挂"
  新做法：抽一批"至少连续 24 小时可用"的段，同一段分别取前 1..24 小时评估
          → 曲线单调、可拟合 w(gap)=exp(-(g-1)/tau)

方法：
  persist   断测前最后一次廓线
  direct    多源特征直接预测（缺口小时数作为特征）
  gated     w(L)*persist + (1-w(L))*direct，w 在验证集上标定

用法：
  OMP_NUM_THREADS=1 python3 gap_nested.py --data data --segments 600

输出：out/gap_nested.csv、out/gap_nested.txt、out/gap_nested_w.csv
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse      # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

from train_lowlevel import score, SEED, ITERS, LR   # noqa: E402
from ablation_lowlevel import build_table            # noqa: E402

warnings.filterwarnings('ignore')
LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24]
MAXK = max(LAGS)
GRID = np.round(np.arange(0, 1.001, 0.05), 2)
FEATS = ['u10', 'v10', 'spd10', 'nb_u', 'nb_v', 'nb_spd', 'nb_pu', 'nb_pv',
         'last_u', 'last_v', 'gap', 'z', 'logz', 'h', 'mon', 'alt']


def build_nested(m, n_seg, seed=SEED):
    """抽连续可用的段，返回 1..MAXK 小时的嵌套样本"""
    key = {}
    for r in m.itertuples():
        key[(r.sid, r.hour, r.z)] = (r.u, r.v, r.u10, r.v10, r.spd10,
                                     r.nb_u, r.nb_v, r.nb_spd, r.nb_pu, r.nb_pv,
                                     r.alt, r.hh, r.mon, r.lapse)
    zs_all = sorted(m.z.unique())

    hours = sorted(m.hour.unique())
    hpos = {h: i for i, h in enumerate(hours)}

    # 每个站的连续小时游程
    runs = {}
    for sid, g in m.groupby('sid'):
        hs = sorted(g.hour.unique())
        idx = np.array([hpos[h] for h in hs])
        d = np.diff(idx)
        start = 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or d[i - 1] != 1:
                if i - start >= MAXK + 1:
                    runs.setdefault(sid, []).extend(idx[start:i - MAXK])
                start = i

    sids = [s for s in sorted(runs) if runs[s]]
    if not sids:
        raise SystemExit('没有找到连续 24 小时以上的段')
    rng = np.random.default_rng(seed)
    per = max(1, n_seg // len(sids))

    rows = []
    made = 0
    for sid in sids:
        cand = np.array(runs[sid])
        rng.shuffle(cand)
        got = 0
        for i0 in cand:
            if got >= per or made >= n_seg:
                break
            last_h = hours[i0 - 1]
            block, ok = [], True
            for k in range(1, MAXK + 1):
                t = hours[i0 + k - 1]
                zs = [z for z in zs_all if (sid, t, z) in key and (sid, last_h, z) in key]
                if len(zs) < 4:
                    ok = False
                    break
                for z in zs:
                    cur, last = key[(sid, t, z)], key[(sid, last_h, z)]
                    block.append((k, sid, t, int(i0), z,
                                  cur[0], cur[1], last[0], last[1],
                                  cur[2], cur[3], cur[4],
                                  cur[5], cur[6], cur[7], cur[8], cur[9],
                                  cur[10], cur[11], cur[12], cur[13]))
            if ok and block:
                rows += block
                got += 1
                made += 1
    print('成功段数 %d' % made, flush=True)

    df = pd.DataFrame(rows, columns=['gap', 'sid', 'hour', 'i0', 'z', 'u', 'v',
                                     'last_u', 'last_v', 'u10', 'v10', 'spd10',
                                     'nb_u', 'nb_v', 'nb_spd', 'nb_pu', 'nb_pv',
                                     'alt', 'h', 'mon', 'lapse'])
    df['logz'] = np.log(df.z.values)
    df['block'] = df.sid + '_' + df.i0.astype(str)   # 一次断测 = 一个段
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--iters', type=int, default=350)
    ap.add_argument('--B', type=int, default=500, help='bootstrap 次数，0 表示不做')
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')
    os.makedirs(out_dir, exist_ok=True)

    from sklearn.ensemble import HistGradientBoostingRegressor

    t0 = time.time()
    m = build_table(args.data)
    m = m.dropna(subset=['nb_pu', 'nb_pv'])
    df = build_nested(m, args.segments)
    print('样本合计 %d，段数 %d' % (len(df), df.block.nunique()), flush=True)

    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    te_b = set(blocks[:max(20, int(n * 0.25))])
    va_b = set(blocks[max(20, int(n * 0.25)):max(40, int(n * 0.40))])
    tr = df[~df.block.isin(te_b | va_b)]
    va = df[df.block.isin(va_b)]
    te = df[df.block.isin(te_b)]

    Xtr = tr[FEATS].values.astype('float32')
    p_va = np.zeros((len(va), 2), dtype='float32')
    p_te = np.zeros((len(te), 2), dtype='float32')
    for j, c in enumerate(['u', 'v']):
        mdl = HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=LR,
                                            random_state=SEED)
        mdl.fit(Xtr, tr[c].values)
        p_va[:, j] = mdl.predict(va[FEATS].values.astype('float32'))
        p_te[:, j] = mdl.predict(te[FEATS].values.astype('float32'))

    va = va.copy(); te = te.copy()
    va['p_u'], va['p_v'] = p_va[:, 0], p_va[:, 1]
    te['p_u'], te['p_v'] = p_te[:, 0], p_te[:, 1]

    recs, wcurve, ci_rows = [], [], []
    for L in LAGS:
        v = va[va.gap <= L]
        t = te[te.gap <= L]
        if len(v) < 200 or len(t) < 200:
            continue
        yv = v[['u', 'v']].values
        bv = v[['last_u', 'last_v']].values
        w = min(GRID, key=lambda x: score(yv, x * bv + (1 - x) * v[['p_u', 'p_v']].values)['rmse'])
        wcurve.append(dict(gap_h=L, w=w, n_seg=v.block.nunique()))

        y = t[['u', 'v']].values
        P = {'persist': t[['last_u', 'last_v']].values,
             'direct': t[['p_u', 'p_v']].values}
        P['gated'] = w * P['persist'] + (1 - w) * P['direct']
        for name, p in P.items():
            r = score(y, p)
            r.update(gap_h=L, method=name, w=w)
            recs.append(r)

        # 按段 bootstrap（置信区间）
        if args.B > 0:
            tb = t.block.values
            bl = np.unique(tb)
            idx_by_b = {b: np.where(tb == b)[0] for b in bl}
            boots = {k: [] for k in P}
            boots['diff'] = []
            rr = np.random.default_rng(SEED + L)
            for _ in range(args.B):
                pick = rr.choice(bl, size=len(bl), replace=True)
                ii = np.concatenate([idx_by_b[b] for b in pick])
                vals = {}
                for k, p in P.items():
                    vals[k] = score(y[ii], p[ii])['rmse']
                    boots[k].append(vals[k])
                boots['diff'].append(vals['gated'] - vals['persist'])
            rec = dict(gap_h=L)
            for k in ('persist', 'direct', 'gated'):
                a = np.array(boots[k])
                rec[k + '_lo'] = round(float(np.percentile(a, 2.5)), 3)
                rec[k + '_hi'] = round(float(np.percentile(a, 97.5)), 3)
            dd = np.array(boots['diff'])
            rec['diff'] = round(float(dd.mean()), 3)
            rec['diff_lo'] = round(float(np.percentile(dd, 2.5)), 3)
            rec['diff_hi'] = round(float(np.percentile(dd, 97.5)), 3)
            rec['p_better'] = round(float((dd < 0).mean()), 3)
            ci_rows.append(rec)

        print('缺口 %2d h：w=%.2f  persist %.3f  direct %.3f  gated %.3f'
              % (L, w, recs[-3]['rmse'], recs[-2]['rmse'], recs[-1]['rmse']), flush=True)

    out = pd.DataFrame(recs)[['gap_h', 'method', 'w', 'rmse', 'mae', 'dir_mae', 'bias', 'n']]
    out.to_csv(os.path.join(out_dir, 'gap_nested.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(wcurve).to_csv(os.path.join(out_dir, 'gap_nested_w.csv'),
                                index=False, encoding='utf-8-sig')
    if ci_rows:
        pd.DataFrame(ci_rows).to_csv(os.path.join(out_dir, 'gap_nested_ci.csv'),
                                     index=False, encoding='utf-8-sig')

    piv = out.pivot(index='gap_h', columns='method', values='rmse')[['persist', 'direct', 'gated']]
    lines = ['嵌套缺口实验（同一批段，前 L 小时平均）', '', piv.round(3).to_string(), '',
             '门控权重：']
    for r in wcurve:
        lines.append('  缺口 %2d h -> w = %.2f' % (r['gap_h'], r['w']))
    lines.append('')
    lines.append('相对持续性（%）：')
    for c in ('direct', 'gated'):
        lines.append('  %-8s %s' % (c, ' '.join('%+7.1f' % ((piv[c][h] / piv['persist'][h] - 1) * 100)
                                                for h in piv.index)))
    if ci_rows:
        lines.append('')
        lines.append('按段 bootstrap（B=%d）：' % args.B)
        lines.append(pd.DataFrame(ci_rows).to_string(index=False))
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'gap_nested.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
