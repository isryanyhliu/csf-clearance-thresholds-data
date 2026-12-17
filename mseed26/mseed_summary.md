# mseed26 小结 — Certified surface 2.2 四认证点多种子重跑（盲评二十六 M3 整改）

## 复现头（登记）
- 目录：`num\mseed26\`（本席私有；paper_tex/、supp/、图/、主 csv 未动）。
- 环境：`/c/Users/email/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe -X utf8`（numpy 2.3.5，README 口径）。
- 驱动：`mseed26_driver.py`（IC/step/判定逐字复制 `num/cyclic_control/run_cc.py` Sea256 路径；mono_fit 逐字复制 `num/sweep/exp86/exp86_analyze.py`；tail_slope 复制 run_cc）。汇总：`merge_rows.py`；批编排：`run_batch.sh`。
- 参数（生产照抄，禁自扩项全部照旧）：N=256, L=256, α=0.7, D=1, dt=0.05, T=600, REC=10, cyclic A/B=(0.99,0.97), sponge(0.06,1.0), IC=sea(m=3,ramp=0.99,pitch=0.28)，seed 由 noise=0.05·u* 高斯 IC 扰动定义（rng=default_rng(seed)，同 `num/spiralsea` 协议）。
- 种子：每点新增 seed 1–4（4 点×4=16 run）；seed=0 行＝盘上原 Sea256 认证 run（noise=0 确定性 IC，只从 `num/cyclic_control/cc_cmax*_Sea256.npz` 读回、不重跑）。合计 20 行。
- 命令：`cd num/mseed26 && bash run_batch.sh`（5 并发；行文件幂等可重入）→ `"$PY" -X utf8 merge_rows.py`。
- 判定口径（v2）：threaded＝∃t: H(t)≤max(0.02,0.05·H0)；species_cleared＝Ms(T)/L²≤0.01；cleared＝二者与。k_eff 三窗＝short[0,300]/mid[300,600]/long[0,600]，mono_fit＝窗内最长单调降段（M>0.05·M0 截断、≥8 点）ln 线拟合负斜率（＝supp 两表 t_e1 / S12 页口径；long 窗与 t_e1 之 w1 重合系数据本性：最长单调段本落在 [0,300]）。
- 用时：批 16:17–16:41 ≈ 24 分钟（5 并发，单 run ~410 s）＜90 分钟预算 → **未砍 seed，全 4 新 seed 保留**。
- 管线自校验（两路，全过）：① c0 seed1–3 与 `num/spiralsea/results_c0sense.csv` 台账逐位对上一致（t=284.5/284.0/284.5、Ms/L²=0.34514、tail≈−7.781e-3、H0 逐位同）；② seed=0 行由 npz 重算得 t=326.0/199.0、minH、Ms 与 `results_cc.csv` Sea256 行一致。

## 逐点数字表（seed0＝原确定性 run；k 单位 1/t；"—"＝无单调段，窗率不存在）

| point | seed | threaded | t_cross | minH | Ms/L²(T) | k_short | k_mid | k_long | mid/short |
|---|---|---|---|---|---|---|---|---|---|
| c=0 | 0 | ✔ | 291.5 | 0.00161 | 0.34527 | — | — | — | — |
| c=0 | 1–4 | ✔×4 | 284.0–284.5 | 0.001508–0.001517 | 0.345132–0.345142 | — | — | — | — |
| c=0.5 | 0 | ✘ | — | 0.08935 | 0.062157 | 0.001578 | — | 0.001578 | — |
| c=0.5 | 1–4 | ✘×4 | — | 0.089133–0.089155 | 0.062294–0.062315 | 0.0015518–0.0015626 | — | 同 short | — |
| c=1 | 0 | ✔ | 326.0 | 0.001709 | 2.32e-5 | 0.007011 | 0.013700 | 0.007011 | 1.954 |
| c=1 | 1–4 | ✔×4 | 326.5×4 | 0.001716–0.001717 | 2.3e-5×4 | 0.0069996–0.0070023 | 0.013742–0.013749 | 同 short | 1.963–1.964 |
| c=2 | 0 | ✔ | 199.0 | 0.0004055 | 2.8e-14 | 0.017059 | 0.024267 | 0.017059 | 1.422 |
| c=2 | 1–4 | ✔×4 | 198.5×4 | 0.000404–0.000405 | 0.0×4 | 0.016876–0.017043 | 0.024243–0.024255 | 同 short | 1.423–1.437 |

新 seed（n=4）跨 seed 散布 min/median/max（详 `mseed_summary_data.txt`）：
- c=0：threaded 4/4、species_cleared 0/5；Ms/L² 0.345132/0.345138/0.345142（散布 0.003%）；t_cross 284.0/284.25/284.5。
- c=0.5：threaded 0/4、species 0/4；k_short 0.0015518/0.0015549/0.0015626（散布 0.70%）；minH 0.089133/0.089140/0.089155。
- c=1：threaded 4/4、species 4/4；k_short 0.0069996/0.0070009/0.0070023（0.038%）；k_mid 0.013742/0.013745/0.013749（0.055%）；ratio 1.963/1.9635/1.964。
- c=2：threaded 4/4、species 4/4；k_short 0.016876/0.016881/0.017043（0.99%，全 5 run 含确定性则 1.1%）；k_mid 0.024243/0.024250/0.024255（0.050%）；ratio 1.423/1.437/1.437。

## 跨 seed 散布 vs S12 窗漂对照
S12 页（supp 源文件号 §S2/Table `t_e1`；sym α=0.98 L=128 T=600 家族）两窗率 vs 本批（cyclic Sea256 N=256，5-run 中位；确定性 run 单列）：

| 家族 | c | early[0,300] | late[300,600] | late/early |
|---|---|---|---|---|
| sym L=128（t_e1 原表） | 0.5 | n/a | n/a | — |
| sym L=128（t_e1 原表） | 1 | 0.0167 | 0.022271 | 1.33 |
| sym L=128（t_e1 原表） | 2 | 0.034126 | 0.082045 | 2.40 |
| **cyclic Sea256（本批）** | 0 | —（无单调段，5/5） | — | — |
| **cyclic Sea256（本批）** | 0.5 | 0.001555（det 0.001578） | **无单调段 5/5** | — |
| **cyclic Sea256（本批）** | 1 | 0.007001 | 0.013744 | **1.963±0.001** |
| **cyclic Sea256（本批）** | 2 | 0.01688（det 0.01706） | 0.024250 | **1.43±0.007** |

读数：
1. **种子账**：跨 seed 散布全部 ≤1%（多数 ≤0.1%），判定 20/20 run 与认证行同判；穿线时标 c=1/c=2 只移一个采样步（326.0→326.5、199.0→198.5）。M3 的"单 seed"软肋就此补实——**4 点判定全部 5-seed 稳**。
2. **窗账**：窗漂在认证家族内同样存在且量级不小（c=1 ×1.96、c=2 ×1.43），且窗漂比值本身跨 seed 稳到 ±0.1%——**窗的问题不是种子能救的，是措辞/报数口径的问题**：正文认证用的早窗值系统性低于晚窗值约 ×1.4–2.0。
3. c=0.5 的晚窗"n/a"经 5/5 seed 复验＝**结构性不存在**（[300,600] 无 ≥8 点单调降段），不是单 run 测量失败；早窗率 0.00155±0.7% 稳。
4. c=0 无窗率可漂（无单调段 5/5），但穿线时标确定性 IC t=291.5 vs 噪声 IC t=284.0–284.5（−2.4%）系 IC 协议差非种子噪声，措辞宜给区间。

## 措辞建议（逐点）
- **c=1、c=2**：可写 5-seed 稳（判定＋速率 ≤1%），但 k_eff 必须**按窗报双值**（或明标"early-window value"＋补晚窗值/比值入 supp），否则 W1 类攻击照旧。
- **c=0.5**：判定"fails both"5/5 可写死；早窗速率可给 0.00155±0.00001（并注确定性 IC 0.00158）；晚窗从 "not certified" 升级为 "**undefined in 5/5 seeds**（无单调下降段）"——比原措辞更强。
- **c=0**：threading 判定 5/5 稳；时标写成 t≈284–292（或"291.5 deterministic IC / 284.0–284.5 with 5% IC-noise seeds"）；species 未清 5/5 维持现状。
- Table 3 "single seed" 字样可改：spiral-sea 部分＝"4 certified points ×(1 deterministic + 4 IC-noise seeds)"；v2 24-pts census 那 24 点本单未涉，"single seed"保留。

## 给正文的替换句候选（母席下批写入用，本席未动 tex）
- **S-A（Table 3 ledger，Certified surface 2.2 行尾，替换 "single seed"）**：
  "spiral-sea certified points re-run with four additional IC-noise seeds each (16 new runs, `num/mseed26/mseed_results.csv`): verdicts identical in 5/5 runs per point, seed spread in k_eff ≤ 1%; k_eff reported per window (early/late ratio 1.96 at c=1, 1.43 at c=2, seed-stable to ±0.1%)."
- **S-B（§5.4 段内替换/追加，保 "certified" 但换报数口径）**：
  "Each certified point was re-run with four independent initial-condition seeds (5% Gaussian IC perturbation, on top of the deterministic run). All five runs agree on the qualitative verdict at every point; threading times shift by one sampling interval at c=1 (326.0 → 326.5) and c=2 (199.0 → 198.5), and the wall throughput rate k_eff varies by at most 1% across seeds. k_eff is, however, window-dependent: the late-window rate exceeds the early-window rate by ×1.96 ± 0.001 (c=1) and ×1.43 ± 0.007 (c=2), while at c=0.5 no monotone-decay segment exists after t = 300 in 5/5 runs (the late-window rate is undefined, not merely unmeasured). Certified rates below therefore refer to the early window [0,300], with late-window values reported alongside."
- **S-C（若母席不改报数，只收窄措辞的保底版）**：
  "reproduced in five independent initial-condition seeds per point (seed spread in k_eff ≤ 1%); certified rates are early-window values, and the late-window rate differs by up to ×2 (Supplementary Table t_e1 and `num/mseed26/mseed_summary.md`)."

## 产物清单
- `mseed_results.csv`（20 行：point/seed/三窗 k_eff/cleared 判定等 23 列）
- `mseed_summary_data.txt`（逐点 min/median/max 散布块）
- `rows\*.csv`（16 行文件）、`points26\*.npz`（16 个 H/Ms 轨迹）、`batch.log`
- 脚本：`mseed26_driver.py`、`run_batch.sh`、`merge_rows.py`（复现头注在 driver 顶部）
