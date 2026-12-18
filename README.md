# 面向低空风廓线雷达断测的多源基准重建与时间自适应融合方法

代码与复现材料，配套论文：

> 郑淼, 王英. 面向低空风廓线雷达断测的多源基准重建与时间自适应融合方法. 《计算机应用研究》(投稿/录用).

## 方法概述（与论文对应）

- **多源基准重建**：14 维多源特征（不含缺口长度 k 与断测前廓线 yp）→ 随机森林（60 棵树、叶节点最小样本 3）→ 目标风矢量，u、v 分量分别回归。
- **时间自适应门控**：ŷ(k) = w(k)·yp + [1 − w(k)]·f(X)，w(k) = clip(a·exp(−(k−1)/τ), 0, 1)，a = 0.755、τ = 3.25 h（RF 口径，验证集 1/SE² 加权对数线性拟合）。
- **标定**：验证集逐档闭式解（论文式(10)）+ 双参数指数压缩；见 `src/gate_exact.py`、`src/final_table.py` 与算法1（GAW）。
- **评估**：600 个模拟断测段（360/120/120 训练/验证/测试），测试 120 段 × 24 缺口 × 8 高度层 = 23040 样本；站—日分块 Bootstrap 300 次。
- **可分离结构**：2.3 节命题 1（一维门控最优性）与 3.4 节分层门控检验（3.846 对 3.848，不显著）由 `src/exp_layer_gate.py` 复现。

## 目录结构

```
.
├─ src/                    实验代码（均为 --data <数据目录> 的 CLI）
│  ├─ fetch_lowlevel_data.py   数据下载（内网天擎接口；账号走环境变量）
│  ├─ train_lowlevel.py        数据读取 / 特征 / 评分（公共函数）
│  ├─ ablation_lowlevel.py     build_table（构建中间表）
│  ├─ gap_nested.py            build_nested（构建嵌套缺口缓存 600 段）
│  ├─ baselines_v3.py          表2 基线对比（并生成缓存）
│  ├─ gate_exact.py            逐档 w / SE 标定、分箱 RMSE（表3、图3 数据源）
│  ├─ final_table.py           主结果（表2）
│  ├─ exp_cumulative.py        表4 b)–e) 累积特征消融
│  ├─ ablation_v4.py           表4 f)–i)（14/15/16/17 维 + 门控对照）
│  ├─ exp_stability.py         表5（分组标定）、表6（留一雷达）
│  ├─ exp_layers_weather.py    表7（分高度 / 分风况）
│  ├─ sensitivity.py           表8（参数敏感性）
│  ├─ exp_learning_curve.py    图4（学习曲线）
│  ├─ exp_layer_gate.py        3.4 节分层门控查表检验（3.846 对 3.848）
│  ├─ exp_autocorr.py          3.3 节 OU 自相关对照
│  ├─ exp_deep_baseline.py     GRU / Transformer 深度基线（3.2.1 节）
│  ├─ exp_leak.py              泄漏检验 / 测试段代表性
│  └─ exp_neighbor_missing.py  邻站缺测鲁棒性
├─ figures/                图 1–图 4 单栏版绘图脚本（600 dpi PNG + PDF）
├─ results/logs/           最终实验运行日志（12.8 归档；数值与论文一致）
├─ requirements.txt
├─ .gitignore
└─ LICENSE
```

> 脚本内注释沿用投稿前旧版表号（如 `exp_cumulative.py` 写“表5 累积消融”），**以论文最终版的表/图编号为准**（对应关系见上表与下方说明）。

## 环境

- Python 3.12（3.8+ 一般可用）
- numpy、pandas、scikit-learn、matplotlib；数据下载另需 requests、lxml
- 深度学习基线需 PyTorch

```bash
pip install -r requirements.txt
```

## 数据（不随仓库分发）

原始观测资料由内蒙古自治区气象数据中心提供（10 部风廓线雷达 150~990 m、8 层；2922 个地面站；2026 年 1、4、7 月抽样与 8—10 月连续观测）。**受业务资料管理要求限制，原始数据不能公开共享**，需在履行审批手续后向该中心申请获取。

仓库**不包含**数据文件。要复现：

1. 若已有数据，把 `wpr.csv`、`surf.csv`、`stations.csv` 放进 `data/`（或任意目录，用 `--data` 指过去）。
2. 若需自行下载（需内蒙古气象大数据云平台内网访问）：
   ```bash
   export TQ_USER=<天擎账号>           # 必填
   export TQ_PWD=<天擎口令>            # 必填
   export TQ_HOST=<天擎接口地址>       # 如 http://<ip>/music-ws/api?
   python src/fetch_lowlevel_data.py --out data
   ```
   下载脚本会生成 `wpr_YYYYMM.csv` / `surf_YYYYMM.csv` 并合并为 `wpr.csv` / `surf.csv`。
3. 缓存 `data/out/_cache_m.pkl` 与 `data/out/_cache_nested_600.pkl` 在第一次运行 `src/baselines_v3.py` 时自动生成（耗时较长），之后的实验脚本都读它。

> 数据缺口：资料中 2—3 月、5—6 月、11—12 月无观测；论文已说明。

## 复现步骤

```bash
# 1) 构建缓存 + 表2 基线（首次运行较慢）
python src/baselines_v3.py --data data

# 2) 主结果表
python src/final_table.py --data data

# 3) 逐档权重与分箱（表3 / 图3 数据）
python src/gate_exact.py --data data

# 4) 消融（表4）
python src/exp_cumulative.py --data data
python src/ablation_v4.py --data data

# 5) 参数稳定性、跨站（表5 / 表6）
python src/exp_stability.py --data data

# 6) 分高度 / 分风况（表7）、参数敏感性（表8）
python src/exp_layers_weather.py --data data
python src/sensitivity.py --data data

# 7) 学习曲线（图4）、分层门控检验（3.4节）、自相关（3.3节）
python src/exp_learning_curve.py --data data
python src/exp_layer_gate.py --data data
python src/exp_autocorr.py --data data

# 8) 深度基线、泄漏检验、邻站缺测
python src/exp_deep_baseline.py --data data
python src/exp_leak.py --data data
python src/exp_neighbor_missing.py --data data
```

### 图

```bash
python figures/fig1_singlecol.py    # 图1 总体架构（单栏，a=0.755, τ=3.25 h）
python figures/fig2_singlecol.py    # 图2 典型断测对比
python figures/fig3_refit.py        # 图3 门控权重与分区间精度
python figures/fig4_learning_curve.py
```

输出在 `figures/figures_out/`（PNG 600 dpi + PDF）。绘图需系统中安装 Times New Roman、SimSun、SimHei（可在脚本里改字体名）；图 1–图 3 的脚本使用单栏版式（8.0~8.3 cm 宽）。

## 复现要点

- 划分固定 `SEED = 42`：block 打乱 60%/20%/20%，训练/验证/测试 = 360/120/120 段，段间互不重叠；测试集 23040 样本。
- 关键数值（`results/logs/ft.log` 可对）：持续性外推 8.461、RF 3.956、GBDT 4.012、RF+GAW **3.848**（较持续性 −54.5%、较 IDW −40.1%）；GBDT+GAW 3.911。
- 分层门控检验（`exp_layer_gate.py`）：池化 3.846 对全局 3.848，站—日分块 Bootstrap 95% 置信区间 [−0.010, 0.006]，无显著增益（对应论文“可选工作模式”的结论）。
- 随机性、训练参数与特征列定义见各脚本顶部常量（`F14`、`SEED`、`ITERS`、`LR`）。
- `results/logs/` 是最终实验运行日志（含 `ft.log`、`st.log`、`lc.log`、`lw.log` 等），用于逐项核对论文表/图数值（已去掉本地路径与用户名，日志中的目录记为 `data`）。

## 引用

如使用本代码，请引用论文：

```
郑淼, 王英. 面向低空风廓线雷达断测的多源基准重建与时间自适应融合方法[J]. 计算机应用研究, 2026.
```

## 许可

代码以 MIT 许可证发布（见 LICENSE）；数据不在许可范围内，按数据提供方要求使用。

## 联系

通信作者：王英（联系方式见论文首页）。
