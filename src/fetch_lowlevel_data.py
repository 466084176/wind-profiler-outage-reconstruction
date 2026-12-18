#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
低空风廓线重建 · 数据下载（单文件版）

下载内容：
  1) 站点元数据（内蒙古，用于取经纬度/海拔）
  2) 10 部风廓线雷达廓线（150~1200 m）
  3) 全区地面自动站逐小时观测

默认输出：data/

用法：
  python3 fetch_lowlevel_data.py                  # 四季抽样（约 30 分钟）
  python3 fetch_lowlevel_data.py --smoke          # 冒烟：1 天 1 个时次
  python3 fetch_lowlevel_data.py --continuous 1 2 3   # 连续 1、2、3 月逐小时
  nohup python3 fetch_lowlevel_data.py > dl.log 2>&1 &

断点续跑：已存在的月度分片自动跳过，中断后重跑同一条命令即可。
"""
import argparse
import datetime as dt
import gc
import hashlib
import io
import os
import time
import uuid

import pandas as pd
import requests

# ============================ 配置 ============================
USER = os.environ.get('TQ_USER', '')   # 天擎账号，从环境变量读取
PWD = os.environ.get('TQ_PWD', '')     # 天擎口令，从环境变量读取
HOST = os.environ.get('TQ_HOST', '')   # 内网天擎接口地址，如 http://<ip>/music-ws/api?
NODE = 'NMIC_MUSIC_CMADAAS'

OUT_BASE = 'data'
YEAR = 2026
ADMIN = '150000'              # 内蒙古
MAX_HEIGHT = 1200             # 只保留 1200 m 以下的廓线层

# 内蒙古 10 部风廓线雷达
WPR_IDS = ['50527', '54234', '53336', '52495', '54218',
           '53543', '50834', '53195', '53481', '53513']

# 抽样：四季代表月 × 每月 10 天 × 每天 8 个时次
MONTHS = [1, 4, 7, 10]
DAYS = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

WPR_CODE = 'UPAR_WPR_RTIME_ELE'
SURF_CODE = 'SURF_CHN_MUL_HOR'
WPR_ELEMENTS = 'Station_Id_C,Datetime,Heigh_Alti,WIN_S,WIN_D,Q_WIN_S,Q_WIN_D,Hori_DaRel'
SURF_ELEMENTS = 'Station_Id_C,Datetime,WIN_S_Avg_10mi,WIN_D_Avg_10mi,WIN_S_Sensor_Heigh,TEM,PRS,RHU'
STA_ELEMENTS = ('Station_Id_C,Station_Name,City,Cnty,Lat,Lon,Alti,'
                'Station_Type,Station_levl,WIN_S_Sensor_Heigh')
# =============================================================


def make_url(params):
    """按天擎规则生成带签名的 URL（参数排序 -> MD5 -> 去掉 pwd）"""
    dic = dict(params)
    dic['serviceNodeId'] = NODE
    dic['userId'] = USER
    dic['pwd'] = PWD
    dic['timestamp'] = str(int(round(time.time() * 1000)))
    dic['nonce'] = str(uuid.uuid1())

    url, pwd_part = '', ''
    for k in sorted(dic):
        if k == 'pwd':
            pwd_part = '&' + k + '=' + dic[k]
        url += k + '=' + dic[k] + '&'
    sign = hashlib.md5(url[:-1].encode('utf-8')).hexdigest().upper()
    return HOST + url.replace(pwd_part, '') + 'sign=' + sign


def fetch(interface_id, data_code, elements, t0, t1,
          admin_code=None, limit='800000', tries=3, timeout=600):
    """取数，返回 DataFrame；无记录返回 None"""
    params = {
        'interfaceId': interface_id,
        'dataCode': data_code,
        'elements': elements,
        'timeRange': '[%s,%s]' % (t0, t1),
        'dataFormat': 'csv',
        'limitCnt': limit,
    }
    if admin_code:
        params['adminCodes'] = admin_code
    for k in range(tries):
        try:
            r = requests.get(make_url(params), timeout=timeout)
            r.raise_for_status()
            if r.text.startswith('returnCode') or not r.text.strip():
                return None
            return pd.read_csv(io.StringIO(r.text), dtype={'Station_Id_C': str})
        except Exception as e:
            if k == tries - 1:
                log('  取数失败 %s~%s: %s' % (t0, t1, str(e)[:70]))
                return None
            time.sleep(2 * (k + 1))


def log(msg):
    line = '[%s] %s' % (dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(os.path.join(OUT_BASE, 'download.log'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def day_range(year, month):
    if month == 12:
        nxt = dt.date(year + 1, 1, 1)
    else:
        nxt = dt.date(year, month + 1, 1)
    return (nxt - dt.date(year, month, 1)).days


def download_stations():
    path = os.path.join(OUT_BASE, 'stations.csv')
    if os.path.exists(path):
        log('stations.csv 已存在，跳过')
        return
    df = fetch('getSurfEleInRegionByTimeRange', SURF_CODE, STA_ELEMENTS,
               '%d0101000000' % YEAR, '%d0101000000' % YEAR,
               admin_code=ADMIN, limit='100000')
    if df is None or not len(df):
        log('站点表下载失败')
        return
    df = df.drop_duplicates('Station_Id_C')
    df.to_csv(path, index=False, encoding='utf-8-sig')
    log('站点表 %d 站' % len(df))


def download_wpr(months, days, hours):
    for mo in months:
        part = os.path.join(OUT_BASE, 'wpr_%04d%02d.csv' % (YEAR, mo))
        if os.path.exists(part):
            log('wpr %04d-%02d 已存在，跳过' % (YEAR, mo))
            continue
        frames, ok, miss = [], 0, 0
        for d in days:
            for h in hours:
                t0 = '%04d%02d%02d%02d0000' % (YEAR, mo, d, h)
                t1 = '%04d%02d%02d%02d5900' % (YEAR, mo, d, h)
                df = fetch('getUparEleByTimeRange', WPR_CODE, WPR_ELEMENTS, t0, t1)
                if df is None or not len(df):
                    miss += 1
                    continue
                ok += 1
                z = pd.to_numeric(df['Heigh_Alti'], errors='coerce')
                sub = df[df['Station_Id_C'].isin(WPR_IDS) & (z <= MAX_HEIGHT)]
                if len(sub):
                    frames.append(sub)
                del df
            log('wpr %04d-%02d %d/%d 天（成功 %d，空 %d）'
                % (YEAR, mo, days.index(d) + 1, len(days), ok, miss))
        if frames:
            out = pd.concat(frames, ignore_index=True)
            del frames
            out = out.drop_duplicates(['Station_Id_C', 'Datetime', 'Heigh_Alti'])
            out = out.replace(999999, pd.NA)
            out.to_csv(part, index=False, encoding='utf-8-sig')
            log('wpr %04d-%02d 保存 %d 行' % (YEAR, mo, len(out)))
            del out
        gc.collect()


def download_surf(months, days):
    for mo in months:
        part = os.path.join(OUT_BASE, 'surf_%04d%02d.csv' % (YEAR, mo))
        if os.path.exists(part):
            log('surf %04d-%02d 已存在，跳过' % (YEAR, mo))
            continue
        frames = []
        for d in days:
            t0 = '%04d%02d%02d000000' % (YEAR, mo, d)
            t1 = '%04d%02d%02d230000' % (YEAR, mo, d)
            df = fetch('getSurfEleInRegionByTimeRange', SURF_CODE, SURF_ELEMENTS,
                       t0, t1, admin_code=ADMIN, limit='200000')
            if df is not None and len(df):
                frames.append(df)
        if frames:
            out = pd.concat(frames, ignore_index=True)
            del frames
            out = out.drop_duplicates(['Station_Id_C', 'Datetime'])
            out = out.replace(999999, pd.NA)
            out.to_csv(part, index=False, encoding='utf-8-sig')
            log('surf %04d-%02d 保存 %d 行' % (YEAR, mo, len(out)))
            del out
        gc.collect()


def merge_parts(prefix, target, keys):
    path = os.path.join(OUT_BASE, target)
    parts = sorted(f for f in os.listdir(OUT_BASE)
                   if f.startswith(prefix + '_') and f.endswith('.csv'))
    if not parts:
        return
    if os.path.exists(path):
        os.remove(path)
    total, first = 0, True
    for p in parts:
        df = pd.read_csv(os.path.join(OUT_BASE, p), dtype={'Station_Id_C': str})
        df.to_csv(path, mode='w' if first else 'a', header=first,
                  index=False, encoding='utf-8-sig')
        total += len(df)
        first = False
        del df
        gc.collect()
    log('%s 合并 %d 行（%d 个分片）' % (target, total, len(parts)))


def main():
    global OUT_BASE
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT_BASE, help='输出目录')
    ap.add_argument('--smoke', action='store_true', help='冒烟测试：1 天 1 时次')
    ap.add_argument('--continuous', nargs='+', type=int, default=None,
                    help='连续月份，逐小时，例如 --continuous 1 2 3')
    args = ap.parse_args()

    OUT_BASE = args.out
    os.makedirs(OUT_BASE, exist_ok=True)

    if args.smoke:
        months, days, hours = [MONTHS[0]], [DAYS[0]], [HOURS[0]]
    elif args.continuous:
        months = args.continuous
        days = None
        hours = list(range(24))
    else:
        months, days, hours = MONTHS, DAYS, HOURS

    log('==== 开始 ====  输出 %s' % OUT_BASE)
    download_stations()
    for mo in months:
        d_list = days if days else list(range(1, day_range(YEAR, mo) + 1))
        download_wpr([mo], d_list, hours)
        download_surf([mo], d_list)
    merge_parts('wpr', 'wpr.csv', ['Station_Id_C', 'Datetime', 'Heigh_Alti'])
    merge_parts('surf', 'surf.csv', ['Station_Id_C', 'Datetime'])
    log('==== 完成 ====')


if __name__ == '__main__':
    main()
