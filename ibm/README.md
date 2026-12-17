# num\ibm — 个体随机粒子模型（IBM）批次台账（1204）

工单正源：`..\..\调研_游戏作训练场可行性_1204.md` 第四节。目的＝检验连续场
（有限体积/谱方法，见 `num\sweep\README.md`、`num\cyclic_control\`）的图案/控制结论
在**个体随机粒子模型**（有限群体、 Langevin 粒子）里是否复现。本席只交数据与结论，
不出图（图族另有席位）。红线照调研件第五节：本目录及交账不出现游戏名、
不写"验证游戏行为"表述。

## 1. 模型规格（与 PDE 侧对齐项标注）
- 域：L=128 周期方域（工单指定）。三物种 r/p/s 各 N₀ 个粒子，N₀∈{200,500,1000,2000}；
  RPS 环 r→p→s→r（g 追 (g+1)%3、逃 (g−1)%3）。
- 运动（每步 dt=0.05，Euler–Maruyama）：
  `v = v_chase·ê(朝最近猎物) − v_flee·ê(朝最近捕食者) [+ c·e_x 仅 s 粒子]`，
  `dx = v dt + √(2D) dW`；缺省 v_chase=v_flee=1.0，D=1.0（＝PDE 侧扩散系数口径）。
- 目标重选：每 τ_ret=5.0 重锁最近敌手（感知半径 R=10 内；半径外该方向项=0）。
- 同化（相遇转化）：捕食者距猎物 r_a=1.2 内 → 概率 1−exp(−γdt) 猎物转捕食者种，
  γ=0.5。出生/死亡项关闭（工单：可选闭合本版不开）。
- 控制（c 的 IBM 对应物，仿 PDE 侧 rps_control.py:247-262 实现）：
  ① s 粒子整体 +c·e_x 偏置漂移；② 清除带 x∈[0,0.06L)：s 粒子按速率
  bnd_amp·|c|·((wb−x)/wb)² 被移除（bnd_amp=1.0，与 PDE 海绵只作用于 s 一致）。
  c 单位＝粒子漂移速度（无量纲，同 PDE c 同数值域：{0, 0.3, 0.6, 1.2}，
  覆盖 PDE 阈值口径 c*≈0.4–0.75 的上下侧）。
- 密度换算：kap=u*·L²/N₀，u*=1/(1+A+B)=0.3367（A,B=0.99/0.97＝PDE cyclic 参数），
  使均匀态粒子密度↔PDE 共存密度 u*。

## 2. 观测量与判据（对齐正文三线口径 main.tex:997-1000，只读）
- H_ded(t)：G=16 网格计数密度 u（kap 换算后）逐物种空间 std，**扣泊松散粒地板**
  （var_ded=max(0,var−ū/ΔA)），每物种；H 线取三物种最大。
  与 PDE H(t)=max_i std_Ω(u_i) 同构。
  **判据 v3**：H_formed＝median(H_ded, t∈[60,140])＝图案成型参考值。
  （v2 曾用 H0=前10s均值，量到 t=0 散粒底退化值、跨 c 同值，作废——见 §6。）
- ε-table：t_eps(ε)＝t≥60 后 H_ded 首破 ε·H_formed（ε∈{0.05,0.02,0.01}）且持续
  ≥2 记录帧；未达记 −1。三档同报，不用单一地板阈宣布征服。
- 灭种线：M_s(t)/N₀（s 计数分数）；灭种判据 M_s_frac_end<0.05；报 Ms_frac_end/min、
  t_Ms_half。总群 M_tot/M_tot(0) 同报（c>0 清除带会真减员，c=0 严格守恒）。
- 图案闸（工单①专用，三选二）：(a) H_ded 峰>3×早期中位（t∈[20,60]）且尾段>2×；
  (b) 同种对关联 g(r<8)>1.5；(c) 两点手性 χ＝<Ux(r)Uy(r+d)−Uy(r)Ux(r+d)>
  （EMA 位移速度场 β=0.98，格均 16×16；不同格噪声相消）max|χ|>5×(v=0 对照噪声底)。
  实测 N0=200 s1 T=400：g=2.51、χ=238.8（底 22.8，10.5×）→ 2/3 PASS，
  图案自发出现（H 上冲 2.8× 差 3× 线 0.2，T=400 尚短）。

## 3. 随机种子与复跑
- 每 (N₀,c) 组合 seed=1..5 五连；seed 只进 `np.random.default_rng(seed)`。
- 缺省参数全在 run_ibm.py `DEF`；CLI：
  ```bash
  cd num/ibm
  PY=/c/Users/email/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe
  $PY -X utf8 run_ibm.py pattern --n0 200 --seed 1 --t 400      # 图案闸
  $PY -X utf8 run_ibm.py sweep --n0 2000 --seeds 1,2,3,4,5 \
      --cs 0,0.3,0.6,1.2 --t 600 --tag v3n2000 --rec 5          # 单批扫描
  $PY -X utf8 switch_test.py 500,1000 1,2,3,4,5                 # 两线分离直测
  $PY -X utf8 analyze_ibm.py                                    # 合并+汇总
  ```
- 冒烟：`run_ibm.py smoke-brown`（MSD=4Dt 校验，实测 +2.0% PASS）；
  `smoke-ctrl --t 600`（控制生效性：c=0 守恒 vs c=2 灭 s）。

## 4. 产物
| 文件 | 内容 |
|---|---|
| ibm_core.py | 模型核心（Grid/IBM/observe/chirality/pair_g） |
| run_ibm.py | 驱动（smoke/pattern/sweep）＋缺省参数 |
| switch_test.py | 两线分离直测：c=0 跑 T1 图案成型→接通 c=1.2 跑 T2 |
| analyze_ibm.py | 合并 results_ibm_v3n*.csv → results_ibm.csv＋summary_ibm.csv |
| results_ibm_v3n{200,500,1000,2000}.csv | v3 分批原始行（正表，tag＝批次） |
| results_ibm.csv / summary_ibm.csv | 全表 80 run / (N₀,c) 均值±sd |
| v2/results_ibm_n*.csv | v2 判据旧表（minH 退化，留档不引用） |
| results_switch.csv / results_switch_s123.csv | 两线分离直测（seeds1-5 / 旧 seeds1-3） |
| trk/trk_*.npz | 每 run 全轨迹（ts,H_ded,counts,chi） |
| pat_N200_c0_s1.npz / switch_N*_s*.npz | 图案闸 / 开关实验轨迹 |
| 收工账.md / 交账_1204.md | 断线收工账 / 交卷件 |

## 5. 规模与耗时（实测，results_ibm.csv wall_s 列求和）
- 正表 v3：4×4×5＝**80 run**，T=600 模型时、rec=5 记录；4 进程并行（每 N₀ 一进程），
  wall_s 合计 **2324.4 s ≈ 0.65 核·时**；switch 直测 10 run 合计 357.9 s；
  v2 废判据轮 80 run 2145.1 s（v2\ 留档）；全部合计 ≈1.34 核·时。
  单 run wall 中位数：N0=200＝17.3 s、500＝22.6 s、1000＝30.1 s、2000＝41.8 s。
- 优化史：同化查询用细网格（cell=2·r_a）、粗网格仅 τ_ret 帧重建 →
  N0=2000 从 41 ms/步降到 7.4 ms/步（5.5×）。

## 6. 失败模式与坑（复现者先读）
- **粒子系统不起旋**＝本工单最重要失败模式：已排除（闸①PASS，见 §2）。
- **v2 判据作废教训**：minH/t_cross 若从 t=0 起量，量到的是均匀随机初始化的
  散粒噪声底（H0_shot 列），同一 seed 跨 c 完全同值——不是物理，是判据退化。
  v3 一律 t≥60、参考值用 H_formed。
- 移除粒子时 pos/sp/dir_prey/dir_pred/ema 五数组必须同步过滤，漏一个就 shape 崩。
- 涡量单点旋度噪声底大（每格均值≈1–2 粒子），旋转判据必须用两点 χ，
  单点 ω_rms 只作粗看。
- pair_g 归一化＝密度假设（理想气 g≈1.0 已对拍）；错写 shell·dens 会得 g≈0.01。
- H_ded 全 0＝物种粒子塌进单格（强聚团），t_cross 判据此时可能给 −1
  （持续 2 帧条件差一帧），解读看 Ms 线＋H_ded_max 侧证。
- 多进程写同一 CSV 会撞——分批分 tag 文件，analyze 再合并。
