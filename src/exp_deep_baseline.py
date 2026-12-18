#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E6：深度学习时序插补基线（GRU / Transformer，3.2.1 节）——断测重建口径

与主实验对齐：
  · 同样的 600 段嵌套样本与 60/20/20 划分（SEED 42）
  · 同样的 13 维多源特征（与 RF 的信息集一致）
  · 额外输入：断测前 12 h 本站廓线异常序列（严格单侧，不用缺口内观测）
  · 同样的矢量 RMSE 指标、同一测试集（23040 样本）

用法：
  python3 exp_deep_baseline.py --data data --hist 12 --epochs 15
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

SEED = 42
FEAT_COLS = ['u10', 'v10', 'spd10', 'lapse', 'nb_u', 'nb_v', 'nb_spd',
             'nb_pu', 'nb_pv', 'alt', 'h', 'mon', 'logz']


def rmse(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, axis=1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--segments', type=int, default=600)
    ap.add_argument('--hist', type=int, default=12)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--bs', type=int, default=4096)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, 'out')

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        raise SystemExit('未安装 torch')

    nd = pd.read_pickle(os.path.join(out, '_cache_nested_%d.pkl' % args.segments))
    nd['sid'] = nd.sid.astype(str)
    blocks = nd.block.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    n = len(blocks)
    tr = nd[nd.block.isin(set(blocks[:int(n * .6)]))]
    va = nd[nd.block.isin(set(blocks[int(n * .6):int(n * .8)]))]
    te = nd[nd.block.isin(set(blocks[int(n * .8):]))]
    print('训练 %d / 验证 %d / 测试 %d' % (len(tr), len(va), len(te)), flush=True)

    # 本站廓线历史：来自 _cache_m 的 (sid, z) 小时序列
    m = pd.read_pickle(os.path.join(out, '_cache_m.pkl'))
    m['sid'] = m.sid.astype(str)
    m = m.sort_values(['sid', 'z', 'hour'])
    seq_map = {}
    for (sid, z), g in m.groupby(['sid', 'z']):
        uu = g.u.values
        vv = g.v.values
        hours = pd.to_datetime(g.hour.values).to_numpy().astype('datetime64[ns]')
        seq_map[(sid, z)] = (hours, uu - uu.mean(), vv - vv.mean())
    print('历史序列站-层组合 %d' % len(seq_map), flush=True)

    H = args.hist

    def build(rows):
        X = np.zeros((len(rows), H, 2), dtype=np.float32)
        F = np.zeros((len(rows), len(FEAT_COLS)), dtype=np.float32)
        Y = np.zeros((len(rows), 2), dtype=np.float32)
        valid = np.ones(len(rows), dtype=bool)
        for i, r in enumerate(rows.itertuples()):
            key = (r.sid, r.z)
            if key not in seq_map:
                valid[i] = False
                continue
            hours, ua, va = seq_map[key]
            t0 = np.datetime64(pd.Timestamp(r.hour) - pd.Timedelta(hours=int(r.gap)))
            idx = int(np.searchsorted(hours, t0, side='left'))
            if idx < H:
                valid[i] = False
                continue
            X[i] = np.stack([ua[idx - H:idx], va[idx - H:idx]], axis=1)
            F[i] = rows[FEAT_COLS].values[i]
            Y[i] = (r.u, r.v)
        return X, F, Y, valid

    Xtr, Ftr, Ytr, vtr = build(tr)
    Xva, Fva, Yva, vva = build(va)
    Xte, Fte, Yte, vte = build(te)
    print('有效样本：训练 %d / 验证 %d / 测试 %d'
          % (vtr.sum(), vva.sum(), vte.sum()), flush=True)

    mu = np.nanmean(Ftr[vtr], axis=0)
    sd = np.nanstd(Ftr[vtr], axis=0)
    Ftr = np.nan_to_num((Ftr - mu) / np.maximum(sd, 1e-8), nan=0.0)
    Fva = np.nan_to_num((Fva - mu) / np.maximum(sd, 1e-8), nan=0.0)
    Fte = np.nan_to_num((Fte - mu) / np.maximum(sd, 1e-8), nan=0.0)

    class Deep(nn.Module):
        def __init__(self, nf, hidden=64, kind='gru'):
            super().__init__()
            self.kind = kind
            if kind == 'gru':
                self.enc = nn.GRU(2, hidden, batch_first=True)
            else:
                self.proj = nn.Linear(2, hidden)
                self.enc = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(d_model=hidden, nhead=8,
                                               dim_feedforward=hidden * 2,
                                               batch_first=True), num_layers=1)
            self.head = nn.Sequential(nn.Linear(hidden + nf, 64), nn.ReLU(),
                                      nn.Linear(64, 2))

        def forward(self, seq, feat):
            if self.kind == 'gru':
                _, h = self.enc(seq)
                h = h.squeeze(0)
            else:
                h = self.enc(self.proj(seq)).mean(dim=1)
            return self.head(torch.cat([h, feat], dim=1))

    results = {}
    for kind in ('gru', 'transformer'):
        torch.manual_seed(0)
        model = Deep(len(FEAT_COLS), args.hidden, kind)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        Xt = torch.tensor(Xtr[vtr]); Ft = torch.tensor(Ftr[vtr]); Yt = torch.tensor(Ytr[vtr])
        Xv = torch.tensor(Xva[vva]); Fv = torch.tensor(Fva[vva]); Yv = torch.tensor(Yva[vva])
        best = 1e9
        for ep in range(args.epochs):
            model.train()
            for b in range(0, len(Xt), args.bs):
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(Xt[b:b + args.bs], Ft[b:b + args.bs]),
                                              Yt[b:b + args.bs])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = nn.functional.mse_loss(model(Xv, Fv), Yv).item()
            if vl < best:
                best = vl
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(Xte[vte]), torch.tensor(Fte[vte])).numpy()
        r = rmse(pred, Yte[vte])
        results[kind] = r
        print('%-12s 测试RMSE=%.3f m/s（n=%d）' % (kind, r, vte.sum()), flush=True)

    pd.DataFrame([results]).to_csv(os.path.join(out, 'exp_deep_baseline.csv'),
                                   index=False, encoding='utf-8-sig')
    print('\nsaved out/exp_deep_baseline.csv')
    print('信息集：13 维多源特征 + 断测前 %d h 本站廓线历史（缺口内无观测）。' % H)
    print('同信息集的 RF 基线为 3.956 m/s（表3）；深度模型属“扩展时序输入”组。')


if __name__ == '__main__':
    main()
