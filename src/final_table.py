#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
表 4 最终版：14 维特征 + 指数式 2 参数门控（同一份缓存与划分）

方法：
  persist / clim / loglaw / idw / kriging / oi      （零训练，与特征集无关）
  ridge14 / rf14 / gbdt14                            （同信息学习器）
  gbdt14+gaw / rf14+gaw                              （指数式门控，a 与 τ 在验证集标定）

同时输出精确 k 的分档表（供图 2 使用）。

用法：
  python3 final_table.py --data data

输出：out/final_table.csv、out/final_table_byk.csv、out/final_table.txt
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from train_lowlevel import score, loglaw, SEED, ITERS, LR
from gap_nested import LAGS

warnings.filterwarnings('ignore')

TIME = ['z', 'logz', 'h', 'mon', 'alt']
OWN = ['u10', 'v10', 'spd10']
STAB = ['lapse']
NBS = ['nb_u', 'nb_v', 'nb_spd']
NBP = ['nb_pu', 'nb_pv']
F14 = OWN + TIME + STAB + NBS + NBP
MIN_SPD = 2.0


def dir_on(y, p, min_spd=MIN_SPD):
    sp = np.linalg.norm(y, axis=1)
    sel = sp > min_spd
    if sel.sum() < 10:
        return float('nan')
    a = np.arctan2(y[sel, 0], y[sel, 1])
    b = np.arctan2(p[sel, 0], p[sel, 1])
    d = np.abs(a - b) % (2 * np.pi)
    d = np.minimum(d, 2 * np.pi - d)
    return float(np.degrees(d).mean())


def fit_exp_gate(p_va, m_va, y_va, k_va):
    """在验证集上拟合 w(k)=a·exp(-(k-1)/τ)。

    口径：精确 k（mask 为 k_va == k），不是累计口径（k_va <= k）。
    累计 mask 会让 w(最大档) 退化成全集池化权重，使“长缺口仍需持续性”成为
    算术恒等式而非结论；此处按精确 k 分组，a 在 τ 固定时取闭式解。
    """
    masks = {}
    for k in np.sort(np.unique(k_va)):
        s = (k_va == k)
        if s.sum() >= 200:
            masks[float(k)] = s
    if not masks:
        raise RuntimeError('验证集样本不足，无法标定门控')
    ks = np.array(sorted(masks), dtype=float)
    D = {k: (p_va - m_va)[masks[k]] for k in masks}
    R = {k: (y_va - m_va)[masks[k]] for k in masks}
    n_k = {k: int(masks[k].sum()) for k in masks}

    best = (None, 1e18, 0.0)
    for tau in np.arange(0.5, 60.0, 0.1):
        e = np.exp(-(ks - 1.0) / tau)
        num = sum(float(np.sum(ei * D[k] * R[k])) for k, ei in zip(ks, e))
        den = sum(float(np.sum((ei * D[k]) ** 2)) for k, ei in zip(ks, e))
        if den < 1e-12:
            continue
        a = num / den
        err = sum(float(np.sum((a * ei * D[k] - R[k]) ** 2)) for k, ei in zip(ks, e))
        if err < best[1]:
            best = (tau, err, a)
    tau, _, a = best
    print('门控标定（精确 k）：a=%.4f  tau=%.2f  h  有效档 %d（n=200 起）'
          % (a, tau, len(ks)), flush=True)
    return a, tau


def fit_gate_exact(p_va, m_va, y_va, k_va):
    """逐档（精确 k）无约束 OLS 权重 + 保序（单调不增）+ 线性插值。

    作为“自由标定”的对照：若它与 2 参数指数式差距很小，说明 2 参数已够；
    若差距明显，说明指数式过强。同时用于检验 w 在长缺口处是否真的为正。
    """
    from sklearn.isotonic import IsotonicRegression

    ks, ws, ses = [], [], []
    for k in np.sort(np.unique(k_va)):
        s = (k_va == k)
        if s.sum() < 200:
            continue
        d = (p_va - m_va)[s]
        r = (y_va - m_va)[s]
        den = float(np.sum(d * d))
        if den < 1e-12:
            continue
        w = float(np.sum(d * r)) / den
        e = r - w * d
        s2 = float(np.sum(e * e)) / max(int(s.sum()) - 1, 1)
        ks.append(float(k)); ws.append(w); ses.append(float(np.sqrt(s2 / den)))
    ks, ws, ses = np.array(ks), np.array(ws), np.array(ses)
    w_iso = IsotonicRegression(increasing=False, out_of_bounds='clip').fit_transform(ks, ws)

    def f(k):
        return np.interp(np.asarray(k, dtype=float), ks, w_iso,
                         left=w_iso[0], right=w_iso[-1])

    table = pd.DataFrame({'k': ks, 'w_ols': ws.round(3), 'se': ses.round(3),
                          'w_iso': w_iso.round(3)})
    print('自由标定（精确 k，保序后）：')
    print(table.to_string(index=False), flush=True)
    return f, dict(zip(ks.tolist(), w_iso.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--iters', type=int, default=ITERS)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')

    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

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
    va = df[df.block.isin(set(blocks[int(n * .6):int(n * .8)]))].reset_index(drop=True)
    te = df[df.block.isin(set(blocks[int(n * .8):]))].reset_index(drop=True)
    y = te[['u', 'v']].values
    yva = va[['u', 'v']].values
    lte = te[['last_u', 'last_v']].values
    lva = va[['last_u', 'last_v']].values
    print('训练 %d / 验证 %d / 测试 %d（%d 段）'
          % (len(tr), len(va), len(te), te.block.nunique()), flush=True)

    res = {}

    def add(name, p, info=''):
        p = np.asarray(p, dtype='float64')
        ok = np.isfinite(p).all(1)
        r = score(y[ok], p[ok])
        r.update(method=name, info=info, n=int(ok.sum()), dir_gt2=round(dir_on(y[ok], p[ok]), 1))
        res[name] = (r, ok, p)
        print('%-16s RMSE %.3f  风向(>2m/s) %5.1f°  n=%d  %s'
              % (name, r['rmse'], r['dir_gt2'], ok.sum(), info), flush=True)

    # ---------- 零训练基线 ----------
    add('persist', lte, '业务现状')
    cl = tr.groupby(['sid', 'mon', 'h', 'z'])[['u', 'v']].mean().reset_index()
    cm = {(r.sid, r.mon, r.h, r.z): (r.u, r.v) for r in cl.itertuples()}
    fb = tr[['u', 'v']].mean().values
    add('clim', np.array([cm.get((s, mo, hh, z), fb)
                          for s, mo, hh, z in zip(te.sid, te.mon, te.h, te.z)]), '站×月×时次×高度')

    Z0 = np.round(np.arange(0.005, 0.51, 0.005), 4)
    e = [np.mean((loglaw(tr.u10.values, tr.z.values, z) - tr.u.values) ** 2) +
         np.mean((loglaw(tr.v10.values, tr.z.values, z) - tr.v.values) ** 2) for z in Z0]
    z0 = Z0[int(np.argmin(e))]
    add('loglaw', np.column_stack([loglaw(te.u10.values, te.z.values, z0),
                                   loglaw(te.v10.values, te.z.values, z0)]), 'z0=%.3f' % z0)
    add('idw', te[['nb_pu', 'nb_pv']].values, '邻站同高度廓线')

    # 克里金 / OI
    obs = {(r.sid, r.hour, r.z): (r.u, r.v) for r in m.itertuples()}
    sxy = {s: (st.loc[s, 'x'], st.loc[s, 'y']) for s in st.index if s in set(m.sid.astype(str))}
    bgd = {(r.sid, r.mon, r.h, r.z): (r.u, r.v) for r in cl.itertuples()}
    kr = np.full((len(te), 2), np.nan)
    oi = np.full((len(te), 2), np.nan)
    L0 = 450.0
    for i, r in enumerate(te.itertuples()):
        pts = [(s, sxy[s], obs[(s, r.hour, r.z)]) for s in sxy
               if s != r.sid and (s, r.hour, r.z) in obs]
        if len(pts) < 3 or r.sid not in sxy:
            continue
        P = np.array([q[1] for q in pts]); V = np.array([q[2] for q in pts])
        d = np.hypot(P[:, 0] - sxy[r.sid][0], P[:, 1] - sxy[r.sid][1])
        D = np.hypot(P[:, 0][:, None] - P[:, 0][None, :], P[:, 1][:, None] - P[:, 1][None, :])
        C = np.exp(-D / L0); np.fill_diagonal(C, 1.0)
        c = np.exp(-d / L0)
        A = np.zeros((len(P) + 1, len(P) + 1)); A[:-1, :-1] = C; A[:-1, -1] = 1; A[-1, :-1] = 1
        try:
            w = np.linalg.solve(A, np.concatenate([c, [1.0]]))[:-1]
            w2 = np.linalg.solve(C + 1e-6 * np.eye(len(P)), c)
        except np.linalg.LinAlgError:
            continue
        kr[i] = w @ V
        b = np.array(bgd.get((r.sid, r.mon, r.h, r.z), fb))
        oi[i] = b + w2 @ (V - b)
    add('kriging', kr, '指数协方差')
    add('oi', oi, '气候背景 + 协方差加权')

    # ---------- 学习器（14 维）----------
    imp = SimpleImputer(strategy='median', add_indicator=True).fit(tr[F14].values)
    A_tr, A_va, A_te = (imp.transform(x[F14].values) for x in (tr, va, te))
    X_tr = tr[F14].values.astype('float32')
    X_va = va[F14].values.astype('float32')
    X_te = te[F14].values.astype('float32')

    p_r = np.zeros((len(te), 2))
    for j, c in enumerate(['u', 'v']):
        pipe = Pipeline([('sc', StandardScaler()), ('rdg', Ridge(alpha=1.0))]).fit(A_tr, tr[c].values)
        p_r[:, j] = pipe.predict(A_te)
    add('ridge14', p_r, 'Ridge')

    p_f = np.zeros((len(te), 2)); p_fv = np.zeros((len(va), 2))
    for j, c in enumerate(['u', 'v']):
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, n_jobs=-1,
                                   random_state=SEED).fit(A_tr, tr[c].values)
        p_f[:, j] = rf.predict(A_te); p_fv[:, j] = rf.predict(A_va)
    add('rf14', p_f, 'RF')

    p_g = np.zeros((len(te), 2)); p_gv = np.zeros((len(va), 2))
    for j, c in enumerate(['u', 'v']):
        mdl = HistGradientBoostingRegressor(max_iter=args.iters, learning_rate=LR,
                                            random_state=SEED).fit(X_tr, tr[c].values)
        p_g[:, j] = mdl.predict(X_te); p_gv[:, j] = mdl.predict(X_va)
    add('gbdt14', p_g, 'GBDT，w≡0')

    # ---------- 门控（精确 k 标定，指数 2 参 + 自由标定对照）----------
    for tag, pm_te, pm_va in (('gbdt14', p_g, p_gv), ('rf14', p_f, p_fv)):
        a, tau = fit_exp_gate(lva, pm_va, yva, va.gap.values)
        w = a * np.exp(-(te.gap.values - 1.0) / tau)
        add(tag + '+gaw', pm_te + w[:, None] * (lte - pm_te), 'a=%.3f tau=%.1f' % (a, tau))
        fex, _ = fit_gate_exact(lva, pm_va, yva, va.gap.values)
        w2 = fex(te.gap.values)
        add(tag + '+gaw_free', pm_te + w2[:, None] * (lte - pm_te), '精确k自由标定+保序')

    out = pd.DataFrame([v[0] for v in res.values()])
    # 去偏诊断：bias = mean(||y|| - ||p||)，正号=低估；扣掉常数偏差后的 RMSE 下界
    out['rmse_db'] = np.sqrt(np.maximum(out.rmse ** 2 - out.bias ** 2, 0.0))
    out = out[['method', 'info', 'rmse', 'rmse_db', 'mae', 'dir_gt2', 'bias', 'n']].sort_values('rmse')
    out.to_csv(os.path.join(out_dir, 'final_table.csv'), index=False, encoding='utf-8-sig')

    ns = sorted(set(int(x) for x in out.n))
    if len(ns) > 1:
        print('\n[警告] 各行样本数不一致 %s，表 4 不可直接比较' % ns, flush=True)
        print(out[['method', 'n']].to_string(index=False), flush=True)
    else:
        print('\n样本数对齐：全部 %d' % ns[0], flush=True)

    # ---------- 精确 k 分档 ----------
    rows = []
    for k in sorted(te.gap.unique()):
        s = (te.gap == k).values
        if s.sum() < 50:
            continue
        for name, (r, ok, p) in res.items():
            sel = s & ok
            if sel.sum() < 50:
                continue
            rr = score(y[sel], p[sel])
            rr.update(method=name, k=int(k), n=int(sel.sum()))
            rows.append(rr)
    byk = pd.DataFrame(rows)[['k', 'method', 'rmse', 'n']]
    byk.to_csv(os.path.join(out_dir, 'final_table_byk.csv'), index=False, encoding='utf-8-sig')

    keep = ['persist', 'gbdt14', 'gbdt14+gaw', 'rf14', 'rf14+gaw']
    piv = byk[byk.method.isin(keep)].pivot(index='k', columns='method', values='rmse').round(3)
    bins = {'k=1': [1], 'k=2': [2], 'k=3': [3], 'k=4~7': [4, 5, 6, 7],
            'k=8~12': [8, 9, 10, 11, 12], 'k=13~24': list(range(13, 25))}
    brow = []
    for nm, ks in bins.items():
        sel = byk.k.isin(ks) & byk.method.isin(keep)
        d = byk[sel]
        rec = {'box': nm, 'n': int(d[d.method == 'persist'].n.sum() if len(d) else 0)}
        for mth in keep:
            q = d[d.method == mth]
            rec[mth] = round(float(np.sqrt(np.average(q.rmse ** 2, weights=q.n))), 3) if len(q) else np.nan
        brow.append(rec)
    binned = pd.DataFrame(brow)

    lines = ['表 4（14 维 + 指数门控，测试 %d 样本）' % len(te), '', out.round(3).to_string(index=False),
             '', '分箱精确 k（供图 2）：', '', binned.to_string(index=False)]
    txt = '\n'.join(lines)
    print('\n' + txt)
    with open(os.path.join(out_dir, 'final_table.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n耗时 %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
