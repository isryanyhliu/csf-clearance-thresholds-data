#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ============================================================================
# mseed26_driver.py — 盲评二十六 M3 整改：Certified surface 2.2 的 4 个认证点
# （cyclic(0.99,0.97) 螺旋海 N=L=256, T=600，c∈{0,0.5,1,2}；(c,T) 组合照抄
#  main.tex §5.4 spiral-sea census 与 num/cyclic_control/results_cc.csv 的
#  Sea256 四行，禁自造）补多种子重跑，并把 k_eff 按 S12/表 t_e1 口径报三窗。
#
# 设定逐参数照抄 num/cyclic_control/run_cc.py 的 Sea256 task + c0sense 种子协议
# （seed 由 IC 高斯扰动 noise=0.05*u* 定义，README L278-283  precedent：
#  "Sea256 原行是 noise=0 确定性 IC 无 seed——以 noise=0.05·u* 高斯扰动定义 seed"；
#  rng=default_rng(seed) 调用顺序与 run_cc.ic_spiral_sea 逐位同）。
#   N=256 L=256.0 T=600 dt=0.05 REC=10 alpha=0.7 AB=(0.99,0.97) sponge=(0.06,1.0)
#   ic=sea: m=3 涡心棋盘手性, ramp=0.99, pitch=0.28, noise=0.05
#   ctrl: cmax=0 → control_fn("none",0.0)；否则 control_fn("const",cmax,(1,0),0.0)
#   判据 v2：H(t)=max_i std_Ω(u_i)，征服(H 线/穿线)=∃t: H≤max(0.02,0.05·H0)；
#   物种线清除(cleared 之外的 species_cleared)：Ms(T)/L² ≤ 0.01（E3 口径）。
#
# k_eff 三窗＝exp86_analyze.mono_fit 逐位同法（窗内 M_s 最长单调降段、M>0.05·M0
# 截断、≥8 点、ln 线拟合取负斜率）。窗定义映射（S12/表 t_e1 只有两窗 [0,300]/
# [300,600]，本单要求三窗 short/mid/long）：
#   short = [0,300]   ＝ t_e1 的 w1（论文正文认证所用早期窗）
#   mid   = [300,600] ＝ t_e1 的 w2（S12 晚期窗，窗漂对照对象）
#   long  = [0,600]   ＝ 全程窗（全文单率口径，供 ratio 与正文 k_eff 对照）
#   ratio_mid_over_short ＝ t_e1 的 ratioB_A（1.33/2.4 那列）同构。
#
# 种子登记：每点新增 seed 1..5（noise 协议）。c0 点 seed1..3 与已盘上
# num/spiralsea/results_c0sense.csv（t=284.5/284.0/284.5）同 rng 定义 → 本批
# 兼作管线自校验（逐位可复现性检查，交账如实报偏差）。
# 原 Sea256 认证行（noise=0 确定性）不属这 5 seed，交账时单列对照。
#
# 复现命令（单 run 单进程；批量见 run_batch.sh）：
#   PY=/c/Users/email/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe
#   cd /d/AgentWork/20261203_paper博弈论/num/mseed26
#   "$PY" -X utf8 mseed26_driver.py --point c1 --seed 3
# 产物：points26/sea256_c{tag}_seed{s}.npz + rows/{point}_seed{s}.csv（行文件，
# 免并发争写；merge_rows.py 汇总成 mseed_results.csv）。
# 输出目录全部在本席私有 num/mseed26/ 下；禁写 paper_tex/、supp/、图/、主 csv。
# ============================================================================
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = os.path.dirname(HERE)
sys.path.insert(0, NUM)
import rps_control as R  # noqa: E402

N, L = 256, 256.0
AB = (0.99, 0.97)
ALPHA, D, DT = 0.7, 1.0, 0.05
T_END, REC = 600.0, 10
NOISE = 0.05
POINTS = {"c0": 0.0, "c0p5": 0.5, "c1": 1.0, "c2": 2.0}
OUT_NPZ = os.path.join(HERE, "points26")
OUT_ROWS = os.path.join(HERE, "rows")
COLS = ["point", "c_max", "seed", "noise", "H0", "minH", "thr", "t_cross",
        "threaded", "Ms_over_L2", "species_cleared",
        "k_eff_short", "k_eff_mid", "k_eff_long",
        "npts_short", "npts_mid", "npts_long", "ratio_mid_over_short",
        "tail_slope", "maxN_dt", "wall_s"]


def ic_spiral_sea(n, l, ab, m=3, ramp=0.99, pitch=0.28, alpha=None,
                  seed=None, noise=0.0):
    """逐字复制 run_cc.py L79-107（Sea256 生产 IC；rng 调用顺序保持逐位同）。"""
    us = R._us_for(ALPHA if alpha is None else alpha, ab)
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, l, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    p = math.tan(pitch)
    theta = np.zeros((n, n))
    wsum = np.zeros((n, n))
    for kx in range(m):
        for ky in range(m):
            x0, y0 = (kx + 0.5) * l / m, (ky + 0.5) * l / m
            dx, dy = X - x0, Y - y0
            r2 = np.maximum(dx * dx + dy * dy, (l / n) ** 2)
            ch = 1.0 if (kx + ky) % 2 == 0 else -1.0
            tm = ch * np.arctan2(dy, dx) + p * 0.5 * np.log(r2 / (2.0 * l))
            w = 1.0 / np.sqrt(r2)
            theta += w * tm
            wsum += w
    theta /= np.maximum(wsum, 1e-12)
    u = np.empty((3, n, n))
    for i in range(3):
        u[i] = us * (1.0 + ramp * np.cos(theta - i * 2.0 * math.pi / 3.0))
    if noise > 0.0:
        u += (noise * us) * rng.standard_normal(u.shape)
        u = np.clip(u, 0.0, 1.0)
    return u


def run_point(cmax, seed):
    """复刻 run_cc.run_point 的 Sea256 路径（去 snap/centroid/J 记录：不进判定，
    数值路径 solver.step 不受影响；REC/记录序/H、Ms 定义逐位同）。"""
    solver = R.RPSSolver(N, L, ALPHA, D, DT, 0.06, 1.0, False, Ab=AB)
    u0 = ic_spiral_sea(N, L, AB, alpha=None, seed=seed, noise=NOISE)
    ctrl = R.control_fn("none", 0.0) if cmax == 0.0 else \
        R.control_fn("const", cmax, (1.0, 0.0), 0.0)
    nsteps = int(round(T_END / DT))
    uh = solver._to_spec(u0, N)
    u = u0.copy()
    t = 0.0
    t0 = time.time()
    Hs, ts, Ms, maxN = [], [], [], 0.0
    for k in range(nsteps + 1):
        if k % REC == 0:
            H = float(max(np.std(u[i]) for i in range(3)))
            Hs.append(H)
            ts.append(t)
            Ms.append(float(u[2].sum()) * (L / N) ** 2)
            maxN = max(maxN, float(np.abs(solver.reaction(u)).max()))
        if k == nsteps:
            break
        uh, u = solver.step(uh, u, t, ctrl)
        t += DT
    return dict(t=np.array(ts), H=np.array(Hs), Ms=np.array(Ms),
                maxN_dt=maxN * DT, wall=time.time() - t0)


def mono_fit(ts, Ms, t0, t1):
    """逐字复制 exp86_analyze.mono_fit（S12/表 t_e1 口径）。"""
    m = (ts >= t0) & (ts <= t1)
    t, M = ts[m], Ms[m]
    if len(t) < 8 or np.any(M <= 0):
        return float("nan"), 0
    i0 = bi = bj = 0
    j = 1
    while j < len(M):
        if M[j] < M[j - 1] and M[j] > 0.05 * M[0]:
            j += 1
            continue
        if j - i0 > bj - bi:
            bi, bj = i0, j
        j += 1
        i0 = j
    if bj - bi < 8:
        return float("nan"), 0
    p = np.polyfit(t[bi:bj], np.log(M[bi:bj]), 1)
    return -float(p[0]), bj - bi


def tail_slope(t, H, frac=0.4):
    """逐字复制 run_cc.tail_slope（c0 点与 c0sense 台账对照用）。"""
    k = max(int(len(t) * frac), 4)
    tt, hh = t[-k:], H[-k:]
    msk = hh > 0
    if msk.sum() < 4:
        return float("nan")
    return float(np.polyfit(tt[msk], np.log(hh[msk]), 1)[0])


def main():
    global T_END
    args = sys.argv[1:]

    def argval(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    point = argval("--point")
    seed = int(argval("--seed"))
    t_override = float(argval("--t", T_END))  # 仅烟测（--t 20）；正式跑不传＝600
    smoke = t_override != T_END
    if point not in POINTS:
        raise SystemExit(f"unknown point {point}, use one of {sorted(POINTS)}")
    cmax = POINTS[point]
    out_npz = os.path.join(HERE, "points26_smoke") if smoke else OUT_NPZ
    out_rows = os.path.join(HERE, "rows_smoke") if smoke else OUT_ROWS
    os.makedirs(out_npz, exist_ok=True)
    os.makedirs(out_rows, exist_ok=True)
    rowp = os.path.join(out_rows, f"{point}_seed{seed}.csv")
    if os.path.exists(rowp):
        print(f"SKIP existing {rowp}", flush=True)
        return
    if smoke:
        T_END = t_override
    res = run_point(cmax, seed)
    t, H, Ms = res["t"], res["H"], res["Ms"]
    H0 = float(H[0])
    minH = float(H.min())
    thr = max(0.02, 0.05 * H0)
    below = np.where(H <= thr)[0]
    t_cross = float(t[below[0]]) if len(below) else ""
    threaded = 1 if len(below) else 0
    Ms_end = float(Ms[-1]) / L ** 2
    ks, ns = mono_fit(t, Ms, 0.0, 300.0)
    km, nm = mono_fit(t, Ms, 300.0, 600.0)
    kl, nl = mono_fit(t, Ms, 0.0, 600.0)
    ratio = (km / ks) if (ks == ks and ks and km == km) else float("nan")
    np.savez_compressed(os.path.join(out_npz, f"sea256_{point}_seed{seed}.npz"),
                        t=t, H=H, Ms=Ms, c_max=cmax, seed=seed)
    row = dict(point=f"sea256_{point}", c_max=cmax, seed=seed, noise=NOISE,
               H0=round(H0, 6), minH=round(minH, 6), thr=round(thr, 6),
               t_cross=t_cross, threaded=threaded,
               Ms_over_L2=round(Ms_end, 6),
               species_cleared=1 if Ms_end <= 0.01 else 0,
               k_eff_short=("%.6g" % ks), k_eff_mid=("%.6g" % km),
               k_eff_long=("%.6g" % kl), npts_short=ns, npts_mid=nm,
               npts_long=nl, ratio_mid_over_short=("%.4g" % ratio),
               tail_slope="%.4e" % tail_slope(t, H),
               maxN_dt=round(float(res["maxN_dt"]), 3),
               wall_s=round(float(res["wall"]), 1))
    with open(rowp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerow([row[c] for c in COLS])
    print(f"DONE {row['point']} seed={seed} H0={H0:.4f} minH={minH:.4f} "
          f"cross={t_cross} Ms/L2={row['Ms_over_L2']} "
          f"k(short/mid/long)={row['k_eff_short']}/{row['k_eff_mid']}/"
          f"{row['k_eff_long']} wall={row['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
