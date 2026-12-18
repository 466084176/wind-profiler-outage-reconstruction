#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
精确 k 门控标定 + 分箱精度（图 2 数据源）

产出：
  1. 逐档 OLS 权重与 SE（精确 k 口径）
  2. 指数式 w(k)=a·e^{-(k-1)/τ} 的 a、τ（对逐档权重的 1/SE² 加权拟合）
  3. 池化 RMSE、去偏 RMSE、bias、风向
  4. 分箱精确 k 的 RMSE（k=1/2/3/4~7/8~12/13~24，含 n），供图 2 副图

用法：
  python3 gate_exact.py --data data

输出：out/gate_exact.csv、out/gate_exact_weights.csv、out/gate_exact_byk.csv、out/gate_exact.txt
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from train_lowlevel import score, SEED, ITERS, LR

warnings.filterwarnings('ignore')

TIME = ['z', 'logz', 'h', 'mon', 'alt']
OWN = ['u10', 'v10', 'spd10']
STAB = ['lapse']
NBS = ['nb_u', 'nb_v', 'nb_spd']
NBP = ['nb_pu', 'nb_pv']
F14 = OWN + TIME + STAB + NBS + NBP
KS = list(range(1, 25))
SHOW = (1, 2, 3, 4, 6, 8, 12, 16, 24)


def ols_w(p, m, y, mask):
    d = (p - m)[mask]
    r = (y - m)[mask]
    den = float(np.sum(d * d))
    n = int(mask.sum())
    if den < 1e-12 or n < 5:
        return np.nan, np.nan
    w = float(np.sum(d * r)) / den
    e = r - w * d
    s2 = float(np.sum(e * e)) / max(n - 1, 1)
    return w, float(np.sqrt(s2 / den))


def db(rmse, bias):
    v = rmse ** 2 - bias ** 2
    return float(np.sqrt(v)) if v > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer

    t0 = time.time()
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

    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr, A_va, A_te = (imp.transform(x[F14].values) for x in (tr, va, te))
    X_tr = tr[F14].values.astype('float32')
    X_va = va[F14].values.astype('float32')
    X_te = te[F14].values.astype('float32')

    PRED = {}
    rows, wk_rows = [], []

    def add(name, pred, note=''):
        pred = np.asarray(pred, dtype='float64')
        ok = np.isfinite(pred).all(1)
        r = score(y[ok], pred[ok])
        r.update(method=name, note=note, n=int(ok.sum()),
                 rmse_db=round(db(r['rmse'], r['bias']), 3))
        rows.append(r)
        PRED[name] = pred
        print('%-22s RMSE %.3f  去偏 %.3f  bias %+.3f  风向 %5.1f°  %s'
              % (name, r['rmse'], r['rmse_db'], r['bias'], r['dir_mae'], note), flush=True)

    add('persist', lte, '业务现状')

    for tag, Atr_, Ava_, Ate_, Xtr_, Xva_, Xte_ in (
            ('rf14', A_tr, A_va, A_te, None, None, None),
            ('gbdt14', None, None, None, X_tr, X_va, X_te)):
        p = np.zeros((len(te), 2)); pv = np.zeros((len(va), 2))
        for j, c in enumerate(['u', 'v']):
            if tag == 'rf14':
                mdl = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                            random_state=SEED).fit(A_tr, tr[c].values)
                p[:, j] = mdl.predict(A_te); pv[:, j] = mdl.predict(A_va)
            else:
                mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR,
                                                    random_state=SEED).fit(X_tr, tr[c].values)
                p[:, j] = mdl.predict(X_te); pv[:, j] = mdl.predict(X_va)
        add(tag, p, 'w≡0')

        w_ex, se_ex = {}, {}
        for k in KS:
            s = (kv == k)
            if s.sum() >= 50:
                w_ex[k], se_ex[k] = ols_w(lva, pv, yva, s)
                if k in SHOW:
                    wk_rows.append(dict(model=tag, k=k, w=w_ex[k], se=se_ex[k]))
        ks = np.array([k for k in KS if np.isfinite(w_ex.get(k, np.nan))], float)
        ws = np.array([w_ex[int(k)] for k in ks])
        ss = np.array([se_ex[int(k)] for k in ks])
        wt = 1.0 / np.maximum(ss, 1e-3) ** 2
        best = (None, 1e18, None)
        for tau in np.arange(0.5, 60.0, 0.05):
            e = np.exp(-(ks - 1) / tau)
            a = float(np.sum(wt * e * ws) / np.sum(wt * e * e))
            r_ = float(np.sum(wt * (ws - a * e) ** 2))
            if r_ < best[1]:
                best = (tau, r_, a)
        tau, _, a = best
        w_exp = a * np.exp(-(kt - 1) / tau)

        def build_near(wmap):
            arr = np.zeros(len(te))
            keys = np.array(sorted(wmap))
            for i, k in enumerate(kt):
                arr[i] = wmap[int(keys[np.argmin(np.abs(keys - k))])]
            return np.clip(arr, 0, 1)

        wf = build_near({k: v for k, v in w_ex.items() if np.isfinite(v)})
        add('%s+gaw(exact)' % tag, p + wf[:, None] * (lte - p), '逐档自由标定')
        add('%s+gaw(exp)' % tag, p + w_exp[:, None] * (lte - p), 'a=%.3f τ=%.1f' % (a, tau))

    out = pd.DataFrame(rows)[['method', 'rmse', 'rmse_db', 'bias', 'mae', 'dir_mae', 'n', 'note']]
    out.to_csv(os.path.join(out_dir, 'gate_exact.csv'), index=False, encoding='utf-8-sig')
    wk = pd.DataFrame(wk_rows)
    wk.to_csv(os.path.join(out_dir, 'gate_exact_weights.csv'), index=False, encoding='utf-8-sig')

    # ---------- 分箱精确 k ----------
    keep = ['persist', 'rf14', 'rf14+gaw(exp)', 'gbdt14+gaw(exp)']
    byk_rows = []
    for k in KS:
        s = (te.gap == k).values
        if s.sum() < 50:
            continue
        for name in keep:
            sel = s & np.isfinite(PRED[name]).all(1)
            if sel.sum() < 50:
                continue
            rr = score(y[sel], PRED[name][sel])
            byk_rows.append(dict(k=k, method=name, rmse=rr['rmse'], n=int(sel.sum())))
    byk = pd.DataFrame(byk_rows)
    byk.to_csv(os.path.join(out_dir, 'gate_exact_byk.csv'), index=False, encoding='utf-8-sig')

    bins = {'k=1': [1], 'k=2': [2], 'k=3': [3], 'k=4~7': [4, 5, 6, 7],
            'k=8~12': [8, 9, 10, 11, 12], 'k=13~24': list(range(13, 25))}
    binned = []
    for nm, ks_ in bins.items():
        rec = {'box': nm}
        for name in keep:
            q = byk[(byk.k.isin(ks_)) & (byk.method == name)]
            rec[name] = round(float(np.sqrt(np.average(q.rmse ** 2, weights=q.n))), 3) if len(q) else np.nan
            if name == 'persist':
                rec['n'] = int(q.n.sum()) if len(q) else 0
        binned.append(rec)
    binned = pd.DataFrame(binned)[['box', 'n'] + keep]
    binned.to_csv(os.path.join(out_dir, 'gate_exact_binned.csv'), index=False, encoding='utf-8-sig')

    # ---------- 配对 bootstrap（按站-日分块）----------
    blk = (te.sid + '_' + te.hour.astype(str).str[:10]).values
    ublk = pd.unique(blk)
    idx_by = {b: np.where(blk == b)[0] for b in ublk}
    rr = np.random.default_rng(SEED)
    pairs = [('rf14', 'rf14+gaw(exp)'), ('gbdt14', 'gbdt14+gaw(exp)'),
             ('persist', 'rf14+gaw(exp)')]
    # 每个方法独立的绝对 CI
    boots = {nm: [] for nm in PRED}
    dlist = {pair: [] for pair in pairs}
    for _ in range(300):
        pick = rr.choice(ublk, size=len(ublk), replace=True)
        ii = np.concatenate([idx_by[b] for b in pick])
        for nm, pp in PRED.items():
            ok = np.isfinite(pp[ii]).all(1)
            if ok.sum() < 200:
                continue
            boots[nm].append(score(y[ii][ok], pp[ii][ok])['rmse'])
        for pair in pairs:
            pa, pb = PRED[pair[0]], PRED[pair[1]]
            ok = np.isfinite(pa[ii]).all(1) & np.isfinite(pb[ii]).all(1)
            if ok.sum() < 200:
                continue
            dlist[pair].append(score(y[ii][ok], pb[ii][ok])['rmse'] -
                               score(y[ii][ok], pa[ii][ok])['rmse'])

    abs_ci = pd.DataFrame([dict(method=nm,
                                rmse=round(float(np.mean(boots[nm])), 3),
                                lo=round(float(np.percentile(boots[nm], 2.5)), 3),
                                hi=round(float(np.percentile(boots[nm], 97.5)), 3))
                           for nm in PRED if boots[nm]])
    abs_ci.to_csv(os.path.join(out_dir, 'gate_exact_abscI.csv'), index=False, encoding='utf-8-sig')

    ci_rows = []
    for pair in pairs:
        d = np.array(dlist[pair])
        if len(d) < 50:
            continue
        ci_rows.append(dict(a=pair[0], b=pair[1],
                            diff=round(float(d.mean()), 3),
                            lo=round(float(np.percentile(d, 2.5)), 3),
                            hi=round(float(np.percentile(d, 97.5)), 3),
                            P_improve=round(float((d < 0).mean()), 3)))
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(os.path.join(out_dir, 'gate_exact_ci.csv'), index=False, encoding='utf-8-sig')

    lines = ['精确 k 标定与分箱（测试 %d 样本 / %d 段）' % (len(te), te.block.nunique()), '',
             out.round(3).to_string(index=False), '',
             '逐档权重（精确 k）', '', wk.round(3).to_string(index=False), '',
             '分箱 RMSE（供图 2 副图）', '', binned.to_string(index=False), '',
             '各方法绝对 RMSE 的 95% CI（站-日分块，300 次）', '', abs_ci.to_string(index=False), '',
             '配对差值（P_improve = 重采样中 b 优于 a 的比例，非 p 值）', '', ci.to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'gate_exact.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
