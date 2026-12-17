#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_ibm.py — IBM 粒子模型驱动（工单①冒烟＝自发图案闸，最重要失败模式）

用法（python -X utf8 run_ibm.py <mode> [opts]）：
  smoke-brown              纯扩散校验：MSD=4Dt（查积分器）
  smoke-ctrl  [--t 600]    控制生效性：c=0 vs c=2 的 M_s 轨迹
  pattern [--n0 500 --seed 1 --t 800]  图案闸（H_ded 上冲＋g(r) 聚团＋涡量）
  sweep ...                全表扫描（闸①过后启用，见文件尾）

图案闸判据（本席自定、写 README）：三选二过即为"图案起"：
  (a) 空间方差线：H_ded 峰值 > 3× 早期(t∈[20,60])中位数，且末段仍 >2×；
  (b) 聚团线：同种对关联 g(r<8) 峰值 > 1.5；
  (c) 旋转线：涡量 rms > 2×（v_chase=v_flee=0 纯扩散对照同 seed）。
三闸全灭＝粒子系统不起旋 → 按工单停手如实交账。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ibm_core import IBM  # noqa: E402

# 缺省模型参数（README 同步；工单规格 ∪ PDE 侧口径对齐项）
DEF = dict(L=128.0, v_chase=1.0, v_flee=1.0, D=1.0, gamma=0.5, r_a=1.2,
           R=10.0, tau_ret=5.0, dt=0.05, bnd_frac=0.06, bnd_amp=1.0,
           G=16)


def run(N0, seed, c_ctrl, T, rec=5.0, out_npz=None, gprobes=(),
        **over):
    """跑一条轨迹；gprobes=时刻元组，在这些时刻加测 g(r)/涡量。"""
    kw = dict(DEF)
    kw.update(over)
    sim = IBM(N0=N0, seed=seed, c_ctrl=c_ctrl, **kw)
    nrec = int(round(T / rec)) + 1
    H_raw = np.zeros((nrec, 3))
    H_ded = np.zeros((nrec, 3))
    counts = np.zeros((nrec, 3), dtype=np.int64)
    ts = np.zeros(nrec)
    vort = np.zeros(nrec)
    chi = np.zeros(nrec)
    gpick = {min(int(round(tp / rec)), nrec - 1) for tp in gprobes} \
        if gprobes else set()
    gdata = {}
    t0 = time.time()
    nsteps = int(round(T / kw["dt"]))
    spr = max(int(round(rec / kw["dt"])), 1)
    for it in range(nsteps + 1):
        if it % spr == 0:
            k = it // spr
            if k < nrec:
                hr, hd, bars = sim.observe()
                H_raw[k], H_ded[k], counts[k], ts[k] = hr, hd, bars, sim.t
                vort[k] = sim.vorticity_stats()[0]
                chi[k] = sim.chirality()
                if k in gpick:
                    gdata[int(round(ts[k]))] = sim.pair_g()
        if it < nsteps:
            sim.step()
    wall = time.time() - t0
    res = dict(H_raw=H_raw, H_ded=H_ded, counts=counts, ts=ts, vort=vort,
               chi=chi, gdata=gdata, wall=wall)
    if out_npz:
        extra = {f"g_{k}rc": v[0] for k, v in gdata.items()}
        extra.update({f"g_{k}v": v[1] for k, v in gdata.items()})
        np.savez_compressed(out_npz, H_raw=H_raw, H_ded=H_ded,
                            counts=counts, ts=ts, vort=vort, chi=chi,
                            meta=json.dumps(dict(N0=N0, seed=seed,
                                                 c=c_ctrl, T=T, **kw)),
                            **extra)
    return res


# ------------------------------------------------------------- ①a 布朗
def smoke_brown():
    kw = dict(DEF)
    kw.update(v_chase=0.0, v_flee=0.0)
    sim = IBM(N0=50, seed=99, **kw)
    sim.gamma = 0.0
    p0 = sim.pos.copy()
    T = 50.0
    for _ in range(int(round(T / sim.dt))):
        noise = math.sqrt(2.0 * sim.D * sim.dt) * sim.rng.standard_normal(
            (sim.n, 2))
        sim.pos = (sim.pos + noise) % sim.L
        sim.t += sim.dt
    disp = sim.pos - p0
    disp -= sim.L * np.round(disp / sim.L)
    msd = float((disp ** 2).sum(1).mean())
    theo = 4.0 * sim.D * T
    err = msd / theo - 1.0
    print(f"[smoke-brown] MSD={msd:.3f} theory={theo:.3f} "
          f"err={err:+.1%} -> {'PASS' if abs(err) < 0.15 else 'FAIL'}")
    return abs(err) < 0.15


# ------------------------------------------------------------- ①c 控制
def smoke_control(T=600.0):
    for c in (0.0, 2.0):
        r = run(200, 7, c, T, rec=20.0)
        ms, tot = r["counts"][:, 2], r["counts"].sum(1)
        print(f"[smoke-ctrl] c={c}: M_s/N0 {ms[0]/200:.3f} -> "
              f"{ms[-1]/200:.3f}; M_tot/M_tot0 {tot[-1]/tot[0]:.3f} "
              f"(wall {r['wall']:.0f}s)")


# ------------------------------------------------------------- ①b 图案
def pattern(N0=500, seed=1, T=800.0, c=0.0):
    r = run(N0, seed, c, T, rec=5.0, gprobes=(60.0, T * 0.4, T * 0.8),
            out_npz=os.path.join(HERE,
                                 f"pat_N{N0}_c{c:g}_s{seed}.npz"))
    hd, ts, cnt, chi = r["H_ded"], r["ts"], r["counts"], r["chi"]
    hd1 = hd[:, :].max(1)
    kmax = int(np.argmax(hd1))
    early = np.median(hd1[4:12])              # t∈[20,60] 中位数
    mx, k = float(hd1.max()), kmax
    tail = float(hd1[len(ts) // 2:].max())
    print(f"[pattern] N0={N0} seed={seed} c={c} T={T:g} "
          f"wall={r['wall']:.0f}s")
    step = max(len(ts) // 20, 1)
    for k in range(0, len(ts), step):
        print(f"  t={ts[k]:6.0f} H_ded={hd1[k]:.4f} "
              f"chi={chi[k]:+.4f} M/N0={cnt[k].sum()/(3*N0):.3f} r,p,s="
              f"{cnt[k,0]/N0:.2f},{cnt[k,1]/N0:.2f},{cnt[k,2]/N0:.2f}")
    print(f"  H_ded: early={early:.4f} max={mx:.4f}@t={ts[kmax]:.0f} "
          f"({mx/early:.1f}x) tail={tail:.4f} ({tail/early:.1f}x)")
    gmax = 0.0
    for tkey, (rc, g) in sorted(r["gdata"].items()):
        gm = float(np.nanmax(g[rc < 8])) if len(rc) else 0.0
        gmax = max(gmax, gm)
        print(f"  g(r)@t={tkey}: max g(r<8)={gm:.2f}")
    # 对照：纯扩散 v=0（同 seed）——chirality 噪声底应为 0 附近
    rc0 = run(N0, seed, 0.0, min(120.0, T), rec=5.0, v_chase=0.0,
              v_flee=0.0)
    chi0 = float(np.median(np.abs(rc0["chi"][8:])))
    chi_end = float(np.median(chi[-8:]))
    chi_max = float(np.max(np.abs(chi)))
    print(f"  chi: noise-floor(v=0)={chi0:.4f} model_end={chi_end:+.4f} "
          f"max|chi|={chi_max:.4f}")
    a = (mx / early > 3.0) and (tail / early > 2.0)
    b = gmax > 1.5
    cc = chi_max > max(0.02, 5 * chi0)
    npass = sum([a, b, cc])
    print(f"  gates: H-upsurge={a} clustering={b} rotation(chi)={cc} "
          f"-> {npass}/3  "
          f"{'PASS 图案起' if npass >= 2 else 'FAIL 不起旋(停手交账)'}")
    return npass


# ------------------------------------------------------------- sweep
COLS = ["N0", "c", "seed", "T", "H0_shot", "H_formed", "minH_late",
        "minH_late_ratio", "t_eps05", "t_eps02", "t_eps01",
        "H_ded_max", "t_Hmax", "Ms_frac_end", "Ms_frac_min", "t_Ms_half",
        "Mtot_frac_end", "chi_end", "wall_s", "tag"]


def cross_after(ts, series, h0, eps, k0=0):
    """t≥k0 后 H 首破 eps·h0 持续 2 记录帧；未破→-1。"""
    thr = eps * h0
    hit = 0
    for k in range(k0, len(ts)):
        if series[k] <= thr:
            hit += 1
            if hit >= 2:
                return float(ts[k - hit + 1])
        else:
            hit = 0
    return -1.0


def sweep(n0s, seeds, cs, T, tag, rec=5.0):
    # 按 tag 分文件，多进程并行安全；跑完由 analyze 拼成 results_ibm.csv
    # 判据修订 v3（v2 的 minH 量到 t=0 散粒底退化值，跨 c 同 seed 同值暴露）：
    #   H_formed＝t∈[60,140] 中位（图案成型参考）；minH_late/t_eps 只量 t≥60。
    path = os.path.join(HERE, f"results_ibm_{tag}.csv")
    new = not os.path.exists(path)
    f = open(path, "a", encoding="utf-8", newline="")
    if new:
        f.write(",".join(COLS) + "\n")
    import csv as _csv
    w = _csv.writer(f)
    t00 = time.time()
    nrun = 0
    k60 = int(round(60.0 / rec))
    for N0 in n0s:
        for c in cs:
            for s in seeds:
                fn = os.path.join(HERE, "trk",
                                  f"trk_{tag}_N{N0}_c{c:g}_s{s}.npz")
                os.makedirs(os.path.join(HERE, "trk"), exist_ok=True)
                r = run(N0, s, c, T, rec=rec, out_npz=fn)
                hd = r["H_ded"][:, :].max(1)
                ts = r["ts"]
                cnt = r["counts"]
                h0 = float(hd[:max(3, int(10 / rec))].mean())  # t=0 散粒底
                hf = float(np.median(hd[k60:k60 + 16]))        # t∈[60,140]
                if hf <= 0:
                    hf = 1e-9
                hl = hd[k60:]
                kmin = k60 + int(np.argmin(hl))
                ms = cnt[:, 2] / N0
                tot = cnt.sum(1) / (3 * N0)
                th = -1.0
                below = np.nonzero(ms < 0.5)[0]
                if len(below):
                    th = float(ts[below[0]])
                row = [N0, c, s, T, h0, hf, float(hl.min()),
                       float(hl.min() / hf),
                       cross_after(ts, hd, hf, 0.05, k60),
                       cross_after(ts, hd, hf, 0.02, k60),
                       cross_after(ts, hd, hf, 0.01, k60),
                       float(hd.max()), float(ts[int(np.argmax(hd))]),
                       float(ms[-1]), float(ms.min()), th,
                       float(tot[-1]), float(np.median(r["chi"][-8:])),
                       round(r["wall"], 1), tag]
                w.writerow(row)
                f.flush()
                nrun += 1
                print(f"[{nrun}] N0={N0} c={c} s={s}: Hf={hf:.4f} "
                      f"minH_late={row[6]:.4f} ratio={row[7]:.3f} "
                      f"t_eps05={row[8]:.0f} Ms_end={row[13]:.3f} "
                      f"Ms_min={row[14]:.3f} Mtot_end={row[16]:.3f} "
                      f"chi_end={row[17]:.2f} wall={r['wall']:.0f}s "
                      f"tot={time.time()-t00:.0f}s", flush=True)
    f.close()
    print(f"[sweep] {nrun} runs, {time.time()-t00:.0f}s -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke-brown", "smoke-ctrl",
                                     "pattern", "sweep"])
    ap.add_argument("--n0", type=int, default=500)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--cs", default="0")
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rec", type=float, default=5.0)
    a = ap.parse_args()
    if a.mode == "smoke-brown":
        sys.exit(0 if smoke_brown() else 1)
    elif a.mode == "smoke-ctrl":
        smoke_control(T=a.t or 600.0)
    elif a.mode == "pattern":
        pattern(N0=a.n0, seed=int(a.seeds.split(",")[0]), T=a.t or 800.0)
    else:
        sweep([int(x) for x in str(a.n0).split(",")],
              [int(x) for x in a.seeds.split(",")],
              [float(x) for x in a.cs.split(",")], a.t or 600.0,
              a.tag or "main", rec=a.rec)
