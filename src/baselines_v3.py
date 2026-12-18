#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基线对比 v3：预处理统一、信息集分层、缺口三行拆解

相对 v2 的修正：
  1) Ridge / RF 用 Pipeline(median 填补 + 缺失指示 + 标准化)，与 GBDT 统一预处理；
     另跑 gbdt_imputed 作为"填补后 GBDT"的敏感性，隔离预处理差异。
  2) 幂律改为在 [0.05,0.65] 上网格搜索最小化 RMSE（原实现用了 log|v10|，v 分量会炸）。
  3) 气候态改为 (站, 月, 时次, 高度)，只用训练段（原为月×高度，丢了日变化）。
  4) 风向误差只统计观测风速 > 2 m/s 的样本，并报占比。
  5) 变差函数只用训练段的小时拟合（避免统计量泄漏）。
  6) 建表结果缓存，重跑跳过约 4 分钟的开销。
  7) 打印各特征 NaN 率；标签打乱检验 --leak-check；十行样本数对齐断言。

方法：
  零训练：persist / clim / loglaw / powerlaw / idw / kriging / oi
  学习器：ridge_enriched / rf_enriched / gbdt_native / gbdt_imputed / gated_constw / gated

用法：
  python3 baselines_v3.py --data . --segments 600 --all --leak-check
  python3 baselines_v3.py --data . --gate-only --leak-check

输出：out/baselines_v3.csv、baselines_v3_bylead.csv、baselines_v3.txt
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse      # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

from train_lowlevel import score, loglaw, SEED, ITERS, LR   # noqa: E402
from ablation_lowlevel import build_table                     # noqa: E402
from gap_nested import build_nested, LAGS                     # noqa: E402

warnings.filterwarnings('ignore')

GEN = ['u10', 'v10', 'spd10', 'lapse', 'z', 'logz', 'h', 'mon', 'alt']
ENR = GEN + ['nb_u', 'nb_v', 'nb_spd', 'nb_pu', 'nb_pv', 'last_u', 'last_v', 'gap']
assert not ({'u', 'v'} & set(GEN)), '目标分量混入 GEN'
assert not ({'u', 'v'} & set(ENR)), '目标分量混入 ENR'

MIN_SPD = 2.0


def dir_on(y, p, min_spd=MIN_SPD):
    """只在观测风速 > 阈值时统计风向误差"""
    sp = np.linalg.norm(y, axis=1)
    sel = sp > min_spd
    if sel.sum() < 10:
        return float('nan'), 0.0
    a = np.arctan2(y[sel, 0], y[sel, 1])
    b = np.arctan2(p[sel, 0], p[sel, 1])
    d = np.abs(a - b) % (2 * np.pi)
    d = np.minimum(d, 2 * np.pi - d)
    return float(np.degrees(d).mean()), float(sel.mean())


def fit_variogram(m, xy, n_slice=1500, seed=SEED, hours=None):
    rng = np.random.default_rng(seed)
    keys = m.groupby(['hour', 'z']).size()
    keys = keys[keys >= 6].index.tolist()
    if hours is not None:
        keys = [k for k in keys if k[0] in hours]
    if len(keys) > n_slice:
        keys = [keys[i] for i in rng.choice(len(keys), n_slice, replace=False)]
    obs = {(r.sid, r.hour, r.z): (r.u, r.v) for r in m.itertuples()}
    sids = list(xy.index)
    ds, gs = [], []
    for (h, z) in keys:
        pts = [(xy.loc[s, 'x'], xy.loc[s, 'y'], obs[(s, h, z)])
               for s in sids if (s, h, z) in obs]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                e = ((pts[i][2][0] - pts[j][2][0]) ** 2 + (pts[i][2][1] - pts[j][2][1]) ** 2) / 2
                ds.append(d)
                gs.append(e)
    ds, gs = np.array(ds), np.array(gs)
    bins = np.linspace(0, np.percentile(ds, 98), 16)
    cx, cy = [], []
    for k in range(len(bins) - 1):
        sel = (ds >= bins[k]) & (ds < bins[k + 1])
        if sel.sum() > 30:
            cx.append(ds[sel].mean())
            cy.append(gs[sel].mean())
    cx, cy = np.array(cx), np.array(cy)
    best = (450.0, 1e18, (0.0, 1.0))
    for L in np.arange(50, 801, 25):
        A = np.column_stack([np.ones_like(cx), 1 - np.exp(-cx / L)])
        coef, *_ = np.linalg.lstsq(A, cy, rcond=None)
        r = float(np.sum((A @ coef - cy) ** 2))
        if r < best[1]:
            best = (float(L), r, coef)
    L, _, coef = best
    c0, c1 = float(coef[0]), float(coef[1])
    print('变差函数：nugget %.3f  sill %.3f  range %.0f km  nugget/sill=%.1f%%  (n=%d 对)'
          % (c0, c1, L, 100 * c0 / max(c0 + c1, 1e-9), len(ds)), flush=True)
    return c0, c1, L


def krige_weights(xy, x0, c0, c1, L, ordinary=True):
    n = len(xy)
    d = np.hypot(xy[:, 0] - x0[0], xy[:, 1] - x0[1])
    D = np.hypot(xy[:, 0][:, None] - xy[:, 0][None, :], xy[:, 1][:, None] - xy[:, 1][None, :])
    C = c1 * np.exp(-D / L)
    np.fill_diagonal(C, c0 + c1)
    c = c1 * np.exp(-d / L)
    if ordinary:
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = C
        A[:n, n] = 1.0
        A[n, :n] = 1.0
        b = np.concatenate([c, [1.0]])
    else:
        A = C
        b = c
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w = np.concatenate([np.ones(n) / n, [0.0]])
    return w[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--iters', type=int, default=250)
    ap.add_argument('--B', type=int, default=300)
    ap.add_argument('--phase1', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--leak-check', action='store_true')
    ap.add_argument('--no-cache', action='store_true')
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')
    os.makedirs(out_dir, exist_ok=True)
    do_learn = args.all and not args.phase1

    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    cache_m = os.path.join(out_dir, '_cache_m.pkl')
    cache_d = os.path.join(out_dir, '_cache_nested_%d.pkl' % args.segments)
    if args.no_cache:
        for p in (cache_m, cache_d):
            if os.path.exists(p):
                os.remove(p)

    if os.path.exists(cache_m):
        m = pd.read_pickle(cache_m)
        print('读取缓存 m（%d 行）' % len(m), flush=True)
    else:
        m = build_table(args.data)
        m.to_pickle(cache_m)
    m = m.dropna(subset=['nb_pu', 'nb_pv']).reset_index(drop=True)

    if os.path.exists(cache_d):
        df = pd.read_pickle(cache_d)
        print('读取缓存嵌套表（%d 行）' % len(df), flush=True)
    else:
        df = build_nested(m, args.segments)
        df.to_pickle(cache_d)
    df['sid'] = df.sid.astype(str)
    df['dayblk'] = df.sid + '_' + df.hour.astype(str).str[:10]

    st = pd.read_csv(os.path.join(args.data, 'stations.csv'), encoding='utf-8-sig')
    st.columns = [c.strip() for c in st.columns]
    sidc = 'Station_Id_C' if 'Station_Id_C' in st.columns else st.columns[0]
    st[sidc] = st[sidc].astype(str)
    st['Lat'] = pd.to_numeric(st['Lat'], errors='coerce')
    st['Lon'] = pd.to_numeric(st['Lon'], errors='coerce')
    st = st.dropna(subset=['Lat', 'Lon']).set_index(sidc)
    st['x'] = st.Lon * 111.0 * np.cos(np.deg2rad(st.Lat))
    st['y'] = st.Lat * 111.0

    nan_rate = df[ENR].isna().mean().sort_values(ascending=False)
    print('特征 NaN 率（>0）：\n' + nan_rate[nan_rate > 0].round(4).to_string(), flush=True)

    blocks = df.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = df[df.block.isin(set(blocks[:int(n * .6)]))]
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))]
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    print('训练 %d / 验证 %d / 测试 %d（%d 段）'
          % (len(tr), len(va), len(te), te.block.nunique()), flush=True)

    y = te[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    res = {}

    def add(name, p, info):
        p = np.asarray(p, dtype='float64')
        ok = np.isfinite(p).all(1)
        r = score(y[ok], p[ok])
        dm, fr = dir_on(y[ok], p[ok])
        r.update(method=name, info=info, n=int(ok.sum()), dir_gt2=round(dm, 1), frac_gt2=round(fr, 3))
        res[name] = (r, ok, p)
        print('%-16s RMSE %.3f  风向(全) %5.1f°  风向(>2m/s) %5.1f°  n=%d'
              % (name, r['rmse'], r['dir_mae'], dm, ok.sum()), flush=True)

    add('persist', lte, '本站历史')

    # 气候态：站 × 月 × 时次 × 高度
    cl = tr.groupby(['sid', 'mon', 'h', 'z'])[['u', 'v']].mean().reset_index()
    cm = {(r.sid, r.mon, r.h, r.z): (r.u, r.v) for r in cl.itertuples()}
    fb = tr[['u', 'v']].mean().values
    add('clim', np.array([cm.get((s, mo, hh, z), fb)
                          for s, mo, hh, z in zip(te.sid, te.mon, te.h, te.z)]), '站×月×时次×高度')

    # z0 只在训练段上标定，避免用测试期
    Z0 = np.round(np.arange(0.005, 0.51, 0.005), 4)
    e = [np.mean((loglaw(tr.u10.values, tr.z.values, z) - tr.u.values) ** 2) +
         np.mean((loglaw(tr.v10.values, tr.z.values, z) - tr.v.values) ** 2) for z in Z0]
    z0 = Z0[int(np.argmin(e))]
    add('loglaw', np.column_stack([loglaw(te.u10.values, te.z.values, z0),
                                   loglaw(te.v10.values, te.z.values, z0)]), 'z0=%.3f' % z0)

    # 幂律：网格搜索最小化 RMSE
    best = (0.14, 1e18)
    for a in np.arange(0.05, 0.651, 0.01):
        pu = tr.u10.values * (tr.z.values / 10.0) ** a
        pv = tr.v10.values * (tr.z.values / 10.0) ** a
        err = float(np.mean((pu - tr.u.values) ** 2) + np.mean((pv - tr.v.values) ** 2))
        if err < best[1]:
            best = (float(a), err)
    alpha = best[0]
    print('幂律指数 alpha=%.2f（网格搜索，最小化 RMSE）' % alpha, flush=True)
    add('powerlaw', np.column_stack([te.u10.values * (te.z.values / 10.0) ** alpha,
                                     te.v10.values * (te.z.values / 10.0) ** alpha]), 'alpha=%.2f' % alpha)

    add('idw', te[['nb_pu', 'nb_pv']].values, '邻站同时刻')

    obs = {(r.sid, r.hour, r.z): (r.u, r.v) for r in m.itertuples()}
    msids = set(m.sid.astype(str))
    sxy = {s: (st.loc[s, 'x'], st.loc[s, 'y']) for s in st.index if s in msids}
    c0, c1, L = fit_variogram(m[['sid', 'hour', 'z', 'u', 'v']],
                              st.loc[list(sxy)], n_slice=800, hours=set(tr.hour))
    bgd = {(r.sid, r.mon, r.h, r.z): (r.u, r.v) for r in cl.itertuples()}
    kr = np.full((len(te), 2), np.nan)
    oi = np.full((len(te), 2), np.nan)
    for i, r in enumerate(te.itertuples()):
        pts = [(s, sxy[s], obs[(s, r.hour, r.z)]) for s in sxy
               if s != r.sid and (s, r.hour, r.z) in obs]
        if len(pts) < 3 or r.sid not in sxy:
            continue
        P = np.array([p[1] for p in pts])
        V = np.array([p[2] for p in pts])
        x0 = sxy[r.sid]
        kr[i] = krige_weights(P, x0, c0, c1, L, True) @ V
        b = np.array(bgd.get((r.sid, r.mon, r.h, r.z), fb))
        oi[i] = b + krige_weights(P, x0, c0, c1, L, False) @ (V - b)
    add('kriging', kr, '仅邻站同时刻')
    add('oi', oi, '仅邻站同时刻')

    if do_learn or args.gate_only:
        # 统一预处理：median + 缺失指示；Ridge 再加标准化
        imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[ENR].values)
        A_tr, A_va, A_te = (imp.transform(x[ENR].values)
                            for x in (tr, va, te))
        Xtr, Xva, Xte = tr[ENR].values.astype('float32'), va[ENR].values.astype('float32'), te[ENR].values.astype('float32')
        va_t = va.reset_index(drop=True)

        p_f = None
        p_fv = None
        if do_learn:
            p_r = np.zeros((len(te), 2))
            p_f = np.zeros((len(te), 2))
            p_fv = np.zeros((len(va_t), 2))
            for j, c in enumerate(['u', 'v']):
                pipe = Pipeline([('sc', StandardScaler()), ('rdg', Ridge(alpha=1.0))])
                pipe.fit(A_tr, tr[c].values)
                p_r[:, j] = pipe.predict(A_te)
                rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3,
                                           n_jobs=-1, random_state=SEED).fit(A_tr, tr[c].values)
                p_f[:, j] = rf.predict(A_te)
                p_fv[:, j] = rf.predict(A_va)
            add('ridge_enriched', p_r, 'median+ind+scale')
            add('rf_enriched', p_f, 'median+ind')

        p_g = np.zeros((len(te), 2))
        p_gi = np.zeros((len(te), 2))
        pv = np.zeros((len(va_t), 2))
        for j, c in enumerate(['u', 'v']):
            mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR, random_state=SEED)
            mdl.fit(Xtr, tr[c].values)
            p_g[:, j] = mdl.predict(Xte)
            pv[:, j] = mdl.predict(Xva)
            if do_learn:
                m2 = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR, random_state=SEED)
                m2.fit(A_tr, tr[c].values)
                p_gi[:, j] = m2.predict(A_te)

        GRID = np.round(np.arange(0, 1.001, 0.05), 2)
        yva = va_t[['u', 'v']].values
        lva = va_t[['last_u', 'last_v']].values

        add('gbdt_native', p_g, 'enriched，原生 NaN')
        if do_learn:
            add('gbdt_imputed', p_gi, 'enriched，同填补（敏感性）')
        add('gbdt_direct', p_g, 'w≡0')

        w_const = min(GRID, key=lambda x: score(yva, x * lva + (1 - x) * pv)['rmse'])
        add('gated_constw', w_const * lte + (1 - w_const) * p_g, '常量 w=%.2f' % w_const)

        w_by, wg = {}, np.zeros(len(te))
        for Lg in LAGS:
            s = (va_t.gap <= Lg).values
            if s.sum() < 200:
                continue
            w_by[Lg] = min(GRID, key=lambda x: score(yva[s], x * lva[s] + (1 - x) * pv[s])['rmse'])
        for i, k in enumerate(te.gap.values):
            Lg = min(w_by, key=lambda z: abs(z - k)) if w_by else 0.0
            wg[i] = w_by.get(Lg, 0.0)
        print('逐缺口权重 w(k)：' + '  '.join('%d h:%.3f' % (a, b) for a, b in sorted(w_by.items())), flush=True)
        add('gated', wg[:, None] * lte + (1 - wg[:, None]) * p_g, 'w(k) 按缺口标定')

        # 同一门控层套到 RF 上：检验 GAW 是否与学习器无关
        if do_learn and p_f is not None:
            w_by_rf, wg_rf = {}, np.zeros(len(te))
            for Lg in LAGS:
                s = (va_t.gap <= Lg).values
                if s.sum() < 200:
                    continue
                w_by_rf[Lg] = min(GRID, key=lambda x: score(yva[s], x * lva[s] + (1 - x) * p_fv[s])['rmse'])
            for i, k in enumerate(te.gap.values):
                Lg = min(w_by_rf, key=lambda z: abs(z - k)) if w_by_rf else 0.0
                wg_rf[i] = w_by_rf.get(Lg, 0.0)
            print('RF 的 w(k)：' + '  '.join('%d h:%.3f' % (a, b) for a, b in sorted(w_by_rf.items())), flush=True)
            add('rf_gated', wg_rf[:, None] * lte + (1 - wg_rf[:, None]) * p_f, 'RF + 同一门控层')

        if args.leak_check:
            perm = np.random.default_rng(SEED).permutation(len(tr))
            p_l = np.zeros((len(te), 2))
            for j, c in enumerate(['u', 'v']):
                mm = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR, random_state=SEED)
                mm.fit(Xtr, tr[c].values[perm])
                p_l[:, j] = mm.predict(Xte)
            r_l = score(y, p_l)['rmse']
            r_p = score(y, lte)['rmse']
            print('标签打乱检验：RMSE %.3f　持续性 %.3f　%s'
                  % (r_l, r_p, '正常' if r_l >= 0.9 * r_p else '!!! 疑似泄漏'), flush=True)

    ns_all = {k: v[0]['n'] for k, v in res.items()}
    print('各行样本数：' + '  '.join('%s=%d' % (k, v) for k, v in sorted(ns_all.items())), flush=True)
    core = [k for k in ns_all if k in ('persist', 'gbdt_direct', 'gated_constw', 'gated', 'rf_enriched')]
    if core:
        assert len({ns_all[k] for k in core}) == 1, '核心行样本数不一致：%s' % {k: ns_all[k] for k in core}

    rows = []
    for Lg in LAGS:
        s = (te.gap <= Lg).values
        if s.sum() < 100:
            continue
        for name, (r, ok, p) in res.items():
            sel = s & ok
            if sel.sum() < 100:
                continue
            rr = score(y[sel], p[sel])
            dm, _ = dir_on(y[sel], p[sel])
            rr.update(method=name, gap_h=Lg, n=int(sel.sum()), dir_gt2=round(dm, 1))
            rows.append(rr)
    bylead = pd.DataFrame(rows)[['gap_h', 'method', 'rmse', 'dir_gt2', 'n']]
    bylead.to_csv(os.path.join(out_dir, 'baselines_v3_bylead.csv'), index=False, encoding='utf-8-sig')

    # 精确 k 口径（断测恰为 k 小时），与累计口径并列
    rows_k = []
    for kk in sorted(te.gap.unique()):
        s = (te.gap == kk).values
        if s.sum() < 50:
            continue
        for name, (r, ok, p) in res.items():
            sel = s & ok
            if sel.sum() < 50:
                continue
            rr = score(y[sel], p[sel])
            dm, _ = dir_on(y[sel], p[sel])
            rr.update(method=name, k=int(kk), n=int(sel.sum()), dir_gt2=round(dm, 1))
            rows_k.append(rr)
    byk = pd.DataFrame(rows_k)[['k', 'method', 'rmse', 'dir_gt2', 'n']]
    byk.to_csv(os.path.join(out_dir, 'baselines_v3_byk.csv'), index=False, encoding='utf-8-sig')

    # 分站表：检验结论是否被个别站主导
    keep = [m_ for m_ in ('persist', 'rf_enriched', 'gated', 'rf_gated') if m_ in res]
    rows_s = []
    for sid_ in sorted(te.sid.unique()):
        s = (te.sid == sid_).values
        for name in keep:
            r, ok, p = res[name]
            sel = s & ok
            if sel.sum() < 50:
                continue
            rr = score(y[sel], p[sel])
            rr.update(method=name, sid=sid_, n=int(sel.sum()))
            rows_s.append(rr)
    byst = pd.DataFrame(rows_s)[['sid', 'method', 'rmse', 'dir_mae', 'n']]
    byst.to_csv(os.path.join(out_dir, 'baselines_v3_bystation.csv'), index=False, encoding='utf-8-sig')

    if 'gated' in res and 'gbdt_direct' in res:
        kk = int(max(LAGS))
        s = (te.gap == kk).values
        if s.sum() > 50:
            dmax = float(np.abs(res['gated'][2][s] - res['gbdt_direct'][2][s]).max())
            print('k=%d 处 |gated-direct|max = %.8f（w(k)=0 时应为 0）' % (kk, dmax), flush=True)
            assert dmax < 1e-6, 'w(k)=0 但两者不一致，检查门控实现'

    focus = [m_ for m_ in ('persist', 'rf_enriched', 'rf_gated', 'gbdt_direct', 'gated') if m_ in res]
    sub = bylead[bylead.method.isin(focus) & bylead.gap_h.isin([1, 3, 6, 12, 24])]
    focus_tbl = sub.pivot(index='gap_h', columns='method', values='rmse').round(3) if len(sub) else None
    if focus_tbl is not None:
        print('\n=== 三行拆解（RMSE）===\n' + focus_tbl.to_string(), flush=True)

    ref = 'gated' if 'gated' in res else 'idw'
    _, ok_ref, p_ref = res[ref]
    blk = te.dayblk.values
    ublk = pd.unique(blk)
    idx_by = {b: np.where(blk == b)[0] for b in ublk}
    rr_ = np.random.default_rng(SEED)
    ci = []
    for Lg in [1, 3, 6, 24]:
        s = (te.gap <= Lg).values & ok_ref
        if s.sum() < 200:
            continue
        for name, (r, ok, p) in res.items():
            if name == ref:
                continue
            sel = s & ok
            if sel.sum() < 200:
                continue
            diffs = []
            for _ in range(args.B):
                pick = rr_.choice(ublk, size=len(ublk), replace=True)
                ii = np.concatenate([idx_by[b] for b in pick])
                ii = ii[sel[ii]]
                if len(ii) < 100:
                    continue
                diffs.append(score(y[ii], p[ii])['rmse'] - score(y[ii], p_ref[ii])['rmse'])
            d = np.array(diffs)
            ci.append(dict(gap_h=Lg, method=name, rmse=round(r['rmse'], 3),
                           diff=round(float(d.mean()), 3),
                           lo=round(float(np.percentile(d, 2.5)), 3),
                           hi=round(float(np.percentile(d, 97.5)), 3),
                           p_better=round(float((d < 0).mean()), 3)))
    ci = pd.DataFrame(ci)
    if len(ci):
        ci.to_csv(os.path.join(out_dir, 'baselines_v3_ci.csv'), index=False, encoding='utf-8-sig')

    # 精确 k 的配对检验（k=1,2,3,4,6,8），基准 gated
    ci_k = []
    for kk in [1, 2, 3, 4, 6, 8]:
        s = (te.gap == kk).values & ok_ref
        if s.sum() < 100:
            continue
        base_k = score(y[s], p_ref[s])['rmse']
        for name in ('persist', 'rf_enriched', 'rf_gated', 'gbdt_direct'):
            if name not in res:
                continue
            r_, ok_, p_ = res[name]
            sel = s & ok_
            if sel.sum() < 100:
                continue
            diffs = []
            for _ in range(args.B):
                pick = rr_.choice(ublk, size=len(ublk), replace=True)
                ii = np.concatenate([idx_by[b] for b in pick])
                ii = ii[sel[ii]]
                if len(ii) < 50:
                    continue
                diffs.append(score(y[ii], p_[ii])['rmse'] - score(y[ii], p_ref[ii])['rmse'])
            d = np.array(diffs)
            ci_k.append(dict(k=kk, method=name,
                             rmse=round(score(y[sel], p_[sel])['rmse'], 3),
                             base=round(base_k, 3),
                             diff=round(float(d.mean()), 3),
                             lo=round(float(np.percentile(d, 2.5)), 3),
                             hi=round(float(np.percentile(d, 97.5)), 3),
                             p_better=round(float((d < 0).mean()), 3),
                             n=int(sel.sum())))
    ci_k = pd.DataFrame(ci_k)
    if len(ci_k):
        ci_k.to_csv(os.path.join(out_dir, 'baselines_v3_ci_byk.csv'), index=False, encoding='utf-8-sig')

    out = pd.DataFrame([v[0] for v in res.values()])[
        ['method', 'info', 'rmse', 'mae', 'dir_mae', 'dir_gt2', 'frac_gt2', 'bias', 'n']]
    out = out.sort_values('rmse')
    out.to_csv(os.path.join(out_dir, 'baselines_v3.csv'), index=False, encoding='utf-8-sig')

    lines = ['基线对比 v3（测试 %d 样本 / %d 段）' % (len(te), te.block.nunique()), '',
             out.to_string(index=False), '',
             '分 lead-time（累计口径：断测 ≤ L 小时，RMSE）：', '',
             bylead.pivot(index='gap_h', columns='method', values='rmse').round(3).to_string(),
             '', '分站 RMSE：', '', byst.pivot(index='sid', columns='method', values='rmse').round(3).to_string(),
             '', '精确 k 口径（断测恰为 k 小时，RMSE）：', '',
             byk.pivot(index='k', columns='method', values='rmse').round(3).to_string()]
    if focus_tbl is not None:
        lines += ['', '=== 三行拆解（1/3/6/12/24 h）===', '', focus_tbl.to_string()]
    if len(ci):
        lines += ['', '配对 bootstrap（累计口径，基准 %s）：' % ref, '', ci.to_string(index=False)]
    if len(ci_k):
        lines += ['', '配对 bootstrap（精确 k，基准 %s）：' % ref, '', ci_k.to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'baselines_v3.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
