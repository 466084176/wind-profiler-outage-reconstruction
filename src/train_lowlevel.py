#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
低空风廓线重建 · 建模与评估（服务器单文件版）

输入（与下载脚本同一目录）：
  wpr.csv        风廓线（10 站，150~990 m）
  surf.csv       地面自动站逐小时观测
  stations.csv   站点经纬度/海拔

输出：
  out/metrics_all.csv        全部指标（method × split × 高度）
  out/metrics_by_height.csv  分高度 RMSE

用法：
  python3 train_lowlevel.py                 # 全量
  python3 train_lowlevel.py --quick         # 抽样 20%，验证流程
  python3 train_lowlevel.py --data data --out data/out
"""
import argparse
import gc
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

K_NB = 8          # 邻站地面风个数
K_PROF = 5        # 邻站廓线个数
SEED = 42
ITERS = 350
LR = 0.06
TEST_MONTH = 10   # 时间外推的测试月
RNG = np.random.default_rng(SEED)


def uv(spd, dr):
    spd = pd.to_numeric(spd, errors='coerce').astype('float32')
    dr = pd.to_numeric(dr, errors='coerce').astype('float32')
    spd = spd.where((spd >= 0) & (spd <= 80))
    dr = dr.where((dr >= 0) & (dr <= 360))
    th = np.deg2rad(dr)
    return -spd * np.sin(th), -spd * np.cos(th)


def project(lat, lon):
    lat0 = np.deg2rad(42.0)
    return lon * 111.32 * np.cos(lat0), lat * 110.57


def load(data_dir):
    w = pd.read_csv(os.path.join(data_dir, 'wpr.csv'), dtype={'Station_Id_C': str},
                    parse_dates=['Datetime'],
                    usecols=['Station_Id_C', 'Datetime', 'Heigh_Alti', 'WIN_S', 'WIN_D'])
    w['u'], w['v'] = uv(w['WIN_S'], w['WIN_D'])
    w['z'] = pd.to_numeric(w['Heigh_Alti'], errors='coerce')
    w = w.dropna(subset=['u', 'v', 'z'])
    w = w[(w.z >= 100) & (w.z <= 1000)]
    w['hour'] = w['Datetime'].dt.floor('h')
    w['z'] = w.z.round().astype('int16')
    # 逐小时聚合：取小时内全部 6 min 扫描的均值（与论文口径一致）
    w = w.groupby(['Station_Id_C', 'hour', 'z'], as_index=False).agg(
        u=('u', 'mean'), v=('v', 'mean'))
    w['mon'] = w['hour'].dt.month.astype('int8')
    w['hh'] = w['hour'].dt.hour.astype('int8')
    w['u'] = w.u.astype('float32')
    w['v'] = w.v.astype('float32')

    s = pd.read_csv(os.path.join(data_dir, 'surf.csv'), dtype={'Station_Id_C': str},
                    parse_dates=['Datetime'],
                    usecols=['Station_Id_C', 'Datetime', 'WIN_S_Avg_10mi',
                             'WIN_D_Avg_10mi', 'TEM'])
    s['u10'], s['v10'] = uv(s['WIN_S_Avg_10mi'], s['WIN_D_Avg_10mi'])
    s['T'] = pd.to_numeric(s['TEM'], errors='coerce').astype('float32')
    s['T'] = s['T'].where((s['T'] > -60) & (s['T'] < 60))
    s = s.dropna(subset=['u10', 'v10'])
    s['hour'] = s['Datetime'].dt.floor('h')
    s = s.drop_duplicates(['Station_Id_C', 'hour'])

    st = pd.read_csv(os.path.join(data_dir, 'stations.csv'), dtype={'Station_Id_C': str})
    st = st.drop_duplicates('Station_Id_C')[['Station_Id_C', 'Lat', 'Lon', 'Alti']]
    s = s.merge(st, on='Station_Id_C', how='left').dropna(subset=['Lat', 'Lon'])
    s['x'], s['y'] = project(s['Lat'], s['Lon'])
    print('廓线 %d 行，地面 %d 行，廓线站 %d 个'
          % (len(w), len(s), w.Station_Id_C.nunique()), flush=True)
    return w, s, st


def surface_feats(w, s):
    by_hour = {h: g for h, g in s.groupby('hour')}
    out = {}
    for (sid, hour), _ in w.groupby(['Station_Id_C', 'hour']):
        gg = by_hour.get(hour)
        if gg is None or len(gg) < 10:
            continue
        row = gg[gg.Station_Id_C == sid]
        if row.empty:
            continue
        x0, y0 = project(row.Lat.values[0], row.Lon.values[0])
        d = np.hypot(gg.x.values - x0, gg.y.values - y0)
        order = np.argsort(d)
        order = order[gg.Station_Id_C.values[order] != sid][:K_NB]
        if len(order) < 4:
            continue
        dd = np.maximum(d[order], 1.0)
        wt = 1.0 / dd ** 2
        wt /= wt.sum()
        t = gg['T'].values[order]
        a = gg.Alti.values[order] / 1000.0
        ok = np.isfinite(t)
        lapse = np.nan
        if ok.sum() >= 4 and np.ptp(a[ok]) > 0.1:
            lapse = float(np.polyfit(a[ok], t[ok], 1)[0])
        out[(sid, hour)] = (row.u10.values[0], row.v10.values[0],
                            float(np.hypot(row.u10.values[0], row.v10.values[0])),
                            float(row.Alti.values[0]),
                            float(row['T'].values[0]) if np.isfinite(row['T'].values[0]) else np.nan,
                            float(np.sum(wt * gg.u10.values[order])),
                            float(np.sum(wt * gg.v10.values[order])),
                            float(np.sum(wt * np.hypot(gg.u10.values[order], gg.v10.values[order]))),
                            float(np.mean(gg.Alti.values[order])),
                            float(np.mean(dd)), lapse)
    return out


def profile_feats(w, st):
    pos = st.set_index('Station_Id_C')
    ids = sorted(w.Station_Id_C.unique())
    xy = {sid: project(pos.loc[sid, 'Lat'], pos.loc[sid, 'Lon']) for sid in ids}
    pivot = {}
    for (h, z), g in w.groupby(['hour', 'z']):
        pivot[(h, z)] = {r.Station_Id_C: (r.u, r.v, xy[r.Station_Id_C]) for r in g.itertuples()}
    keys = sorted(set(w.hour))
    prev = {k: keys[i - 3] if i >= 3 else None for i, k in enumerate(keys)}
    out = {}
    for row in w.itertuples():
        pool = pivot.get((row.hour, row.z), {})
        x0, y0 = xy[row.Station_Id_C]
        others = []
        for k, v in pool.items():
            if k == row.Station_Id_C:
                continue
            if np.isfinite(v[0]) and np.isfinite(v[1]):
                others.append((v[0], v[1], np.hypot(v[2][0] - x0, v[2][1] - y0)))
        if others:
            others.sort(key=lambda o: o[2])
            sel = others[:K_PROF]
            d = np.array([max(o[2], 1.0) for o in sel])
            wt = 1.0 / d ** 2
            wt /= wt.sum()
            nbu = float(np.sum(wt * np.array([o[0] for o in sel])))
            nbv = float(np.sum(wt * np.array([o[1] for o in sel])))
            npd, nn = float(np.mean(d)), len(sel)
        else:
            nbu = nbv = npd = np.nan
            nn = 0
        ph = prev.get(row.hour)
        pp = pivot.get((ph, row.z), {}) if ph is not None else {}
        if row.Station_Id_C in pp:
            pu, pv = pp[row.Station_Id_C][0], pp[row.Station_Id_C][1]
        else:
            pu = pv = np.nan
        out[(row.Station_Id_C, row.hour, row.z)] = (nbu, nbv, npd, nn, pu, pv)
    return out


def loglaw(u10, z, z0):
    return u10 * np.log(z / z0) / np.log(10 / z0)


def score(y, p):
    e = np.sqrt(np.sum((p - y) ** 2, 1))
    ang = np.rad2deg(np.arctan2(-y[:, 0], -y[:, 1]))
    angp = np.rad2deg(np.arctan2(-p[:, 0], -p[:, 1]))
    da = np.abs((ang - angp + 180) % 360 - 180)
    spd = np.linalg.norm(y, axis=1)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(e)),
                dir_mae=float(np.mean(da[spd > 2])) if (spd > 2).any() else np.nan,
                bias=float(np.mean(spd - np.linalg.norm(p, axis=1))), n=int(len(y)))


def feat(d, lv):
    cols = [d.u10.values, d.v10.values, d.spd10.values, d.z.values.astype('float32'),
            np.log(d.z.values), np.sin(2 * np.pi * d.hh.values / 24),
            np.cos(2 * np.pi * d.hh.values / 24), np.sin(2 * np.pi * d.mon.values / 12),
            np.cos(2 * np.pi * d.mon.values / 12)]
    if lv >= 2:
        cols += [d.nb_u.values, d.nb_v.values, d.nb_spd.values, d.nb_alt.values,
                 d.alt.values, d.alt.values - d.nb_alt.values, d.nb_dist.values,
                 d.lapse.values, d['T'].values, d.nb_spd.values - d.spd10.values]
    if lv >= 3:
        cols += [d.nb_pu.values, d.nb_pv.values, d.nb_pd.values, d.nb_n.values,
                 d.pu.values, d.pv.values]
    return np.column_stack(cols).astype('float32')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--test-month', type=int, default=TEST_MONTH)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.data, 'out')
    os.makedirs(out_dir, exist_ok=True)

    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    w, s, st = load(args.data)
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
    print('基础样本 %d' % len(m), flush=True)

    wr = pd.read_csv(os.path.join(args.data, 'wpr.csv'), dtype={'Station_Id_C': str},
                     parse_dates=['Datetime'],
                     usecols=['Station_Id_C', 'Datetime', 'Heigh_Alti', 'WIN_S', 'WIN_D'])
    wr['u'], wr['v'] = uv(wr['WIN_S'], wr['WIN_D'])
    wr['z'] = pd.to_numeric(wr['Heigh_Alti'], errors='coerce').round().astype('int16')
    wr['hour'] = wr['Datetime'].dt.floor('h')
    wr = wr.dropna(subset=['u', 'v', 'z']).drop_duplicates(['Station_Id_C', 'hour', 'z'])
    pf = profile_feats(wr, st)
    m[['nb_pu', 'nb_pv', 'nb_pd', 'nb_n', 'pu', 'pv']] = m['idx'].map(pf).apply(pd.Series)
    del wr, pf
    gc.collect()
    print('含邻站廓线 %d' % int((m.nb_n.fillna(0) > 0).sum()), flush=True)

    if args.quick:
        keep = RNG.choice(len(m), size=max(2000, int(len(m) * 0.2)), replace=False)
        m = m.iloc[keep].reset_index(drop=True)
        print('快速模式：%d 样本' % len(m), flush=True)

    Z0 = np.round(np.arange(0.005, 0.51, 0.005), 4)

    def fit_eval(tr, te, tag):
        errs = [np.mean((loglaw(tr.u10.values, tr.z.values, z) - tr.u.values) ** 2) +
                np.mean((loglaw(tr.v10.values, tr.z.values, z) - tr.v.values) ** 2) for z in Z0]
        z0 = Z0[int(np.argmin(errs))]
        y = te[['u', 'v']].values
        P = {'loglaw': np.column_stack([loglaw(te.u10.values, te.z.values, z0),
                                        loglaw(te.v10.values, te.z.values, z0)])}
        for lv, nm in ((2, 'v2'), (3, 'v3')):
            Xtr, Xte = feat(tr, lv), feat(te, lv)
            p = np.zeros((len(te), 2), dtype='float32')
            for j, c in enumerate(['u', 'v']):
                mdl = HistGradientBoostingRegressor(max_iter=ITERS, learning_rate=LR,
                                                    random_state=SEED)
                mdl.fit(Xtr, tr[c].values)
                p[:, j] = mdl.predict(Xte)
            P[nm] = p
            del Xtr, Xte
        out = []
        for nm, p in P.items():
            r = score(y, p)
            r.update(method=nm, split=tag, z=0, z0=z0)
            out.append(r)
            for zz in sorted(te.z.unique()):
                sel = (te.z == zz).values
                if sel.sum() < 30:
                    continue
                rz = score(y[sel], p[sel])
                rz.update(method=nm, split=tag, z=int(zz), z0=z0)
                out.append(rz)
        return out

    recs = []
    for sid in sorted(m.sid.unique()):
        tr, te = m[m.sid != sid], m[m.sid == sid]
        if len(te) < 100:
            continue
        recs += fit_eval(tr, te, 'loso')
        print('  留出 %s 完成' % sid, flush=True)

    tr = m[m.mon != args.test_month]
    te = m[m.mon == args.test_month]
    if len(te) > 100:
        recs += fit_eval(tr, te, 'time')
        print('  时间外推完成', flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_dir, 'metrics_all.csv'), index=False, encoding='utf-8-sig')
    for sp in df.split.unique():
        g = df[(df.split == sp) & (df.z == 0)].groupby('method')[['rmse', 'dir_mae', 'bias', 'n']].mean()
        print('\n=== %s 平均 ===' % sp)
        print(g.to_string(float_format=lambda v: '%.3f' % v))
    hz = df[(df.split == 'loso') & (df.z > 0)].groupby(['z', 'method'])['rmse'].mean().unstack()
    if len(hz):
        print('\n=== 分高度（留一站）===')
        print(hz.to_string(float_format=lambda v: '%.2f' % v))
        hz.to_csv(os.path.join(out_dir, 'metrics_by_height.csv'), encoding='utf-8-sig')
    print('\n结果已写入 %s   耗时 %.0f s' % (out_dir, time.time() - t0))


if __name__ == '__main__':
    main()
