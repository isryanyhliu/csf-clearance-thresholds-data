#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_pareto.py — 定理③数值支柱·开环能耗-时间 Pareto 初探（optimal3 席）。

口径（写死，与 results_v2.csv sym 系同族）：
  几何 sym alpha=0.98, D=1, N=128, L=128, dt=0.05, T_end=400, IC=ic_spiral_pair
  (nspir=2, ramp=0.18, seed=1)，控制=单轴 e_x，海绵 bnd 0.06/1.0。
  H(t)=max_i std(u_i)；H0=H(0)≈0.0423738（v2 同族应一致，偏离即警告）。
  T_reach(eps) = minH/H0 口径：H(t) 首次 <= eps*H0（eps∈{0.05,0.02,0.01}，
  主档 0.02；采样网格上线性插值）。
  E := ∫_0^{T_reach} |c(t)|^2 dt（干预跑到 T_reach 即停的口径；解析分段积分：
  const/rev/bangbang 恒幅 = c^2·T；square 占空比50% = c_pk^2·(ON总时长)）。
  E_full := 同样积分取到 T_end（不停机的备选列）。
  灭种标尺 = M_s/L^2 <= 0.01（SENSE_c0：单看 H 会把自然老死算成征服，c=0 行
  必须用 M_s 线甄别）。

控制族（求解器 rps_control.py 零改动，方波=驱动脚本里自定义 ctrl 闭包喂
solver.step，前席 run_cc.py 同款手法）：
  zero   c=0 基线（mode none，预期不征服，只配 M_s 灭种线读数）
  const  c ∈ {0.6,0.8,1.0,1.25,1.5,2,3,4}
  square 方波 {+c_pk,0} 占空比50%：c_pk∈{1.2,2,3} × T_p∈{100,200}
  rev    （加餐，对照"反向push"替代"停"）{+c,-c} 方波：c=2 × T_p∈{100,200}
  bang   （第三层＝求解器自带 make_bangbang_control 反馈：c=-c_max·d/|d|，
          d=s质心-(r,p)合质心，最短向量绕回）c∈{2,4}

增量落盘：每点算完立即 append results_p3.csv + points/p_<key>.npz(t,H,M_*)，
pareto_TvE.png 每点重画（双面板 eps=0.05/0.02，按族分色 Okabe-Ito 色盲友好，
族内按 E 排序连线）。全部点完成后写 DONE_P3.txt。
冒烟：--only <key> [--tend 60]（quick 时 csv/png 落 *_smoke 隔离，不污染正本）。
续跑：已在 results_p3.csv 的 tag 自动跳过。
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_DIR = os.path.dirname(HERE)
sys.path.insert(0, NUM_DIR)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rps_control import (RPSSolver, control_fn, ic_spiral_pair,  # noqa: E402
                         make_bangbang_control)

ALPHA, D, N, L = 0.98, 1.0, 128, 128.0
DT, REC, T_END, RAMP, NSPIR, SEED = 0.05, 10, 400.0, 0.18, 2, 1
EPS_MAIN = 0.02
EPS_LIST = (0.05, 0.02, 0.01)
MS_EXTINCT = 0.01
H0_REF = 0.0423738  # v2 sym 同族参考值

CSV_MAIN = os.path.join(HERE, "results_p3.csv")
PNG_MAIN = os.path.join(HERE, "pareto_TvE.png")
LOG = os.path.join(HERE, "log_p3.txt")
POINTS = os.path.join(HERE, "points")

COLS = ["tag", "family", "c_pk", "T_p", "duty", "c_dir", "alpha", "D", "N", "L",
        "T_end", "dt", "seed", "H0", "minH", "minH_ratio",
        "t_reach05", "t_reach02", "t_reach01",
        "E05", "E02", "E01", "E_full",
        "Ms_final_L2", "Ms_min_L2", "Ms_extinct", "crossed",
        "inb_end", "maxN_dt", "wall_s", "outdir"]

FAMILY_STYLE = {  # Okabe-Ito 色盲友好
    "const": ("#0072B2", "o", "const c (steady e_x)"),
    "square": ("#E69F00", "s", "square 50% duty {+c_pk,0}"),
    "rev": ("#009E73", "^", "rev {+c,-c} 50/50"),
    "bang": ("#CC79A7", "D", "bang-bang feedback"),
}


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- 控制律
def make_ctrl(family, cpk, Tp):
    cdir = (1.0, 0.0)
    if family == "zero":
        return control_fn("none", 0.0)
    if family == "const":
        return control_fn("const", cpk, cdir)
    if family == "rev":
        return control_fn("rev", cpk, cdir, 2.0 * math.pi / Tp)
    if family == "bang":
        return make_bangbang_control(L, cpk)
    if family == "square":
        half = 0.5 * Tp

        def ctrl(t, u=None):
            ph = t % Tp
            return (cpk, 0.0) if ph < half - 1e-12 else (0.0, 0.0)
        ctrl.needs_u = False
        return ctrl
    raise ValueError(family)


def energy_at(family, cpk, Tp, t):
    """∫_0^t |c|^2 dt 解析式（bangbang |c|≡c_max，质心退化瞬间除外，近似）。"""
    if family == "zero":
        return 0.0
    if family in ("const", "rev", "bang"):
        return cpk * cpk * t
    if family == "square":
        nfull = math.floor(t / Tp)
        rem = t - nfull * Tp
        on = nfull * 0.5 * Tp + min(rem, 0.5 * Tp)
        return cpk * cpk * on
    raise ValueError(family)


# ---------------------------------------------------------------- 实验点
def point_list(tend):
    pts = [("zero", "zero", 0.0, 0.0)]
    for c in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        pts.append(("const_%g" % c, "const", c, 0.0))
    for cpk in (1.2, 2.0, 3.0):
        for Tp in (100.0, 200.0):
            pts.append(("square_%g_Tp%g" % (cpk, Tp), "square", cpk, Tp))
    for Tp in (100.0, 200.0):
        pts.append(("rev_2_Tp%g" % Tp, "rev", 2.0, Tp))
    for c in (2.0, 4.0):
        pts.append(("bang_%g" % c, "bang", c, 0.0))
    return pts


def run_point(key, family, cpk, Tp, tend):
    os.makedirs(POINTS, exist_ok=True)
    solver = RPSSolver(N, L, ALPHA, D, DT, 0.06, 1.0)
    u0 = ic_spiral_pair(N, L, alpha=ALPHA, nspir=NSPIR, seed=SEED, ramp=RAMP)
    ctrl = make_ctrl(family, cpk, Tp)
    nsteps = int(round(tend / DT))
    uh = solver._to_spec(u0, N)
    u = u0.copy()
    t = 0.0
    t0 = time.time()
    ts, Hs, Ms, Mr, Mp, Js, inbs = [], [], [], [], [], [], []
    maxN = 0.0
    for k in range(nsteps + 1):
        if k % REC == 0:
            H = float(max(u[i].std() for i in range(3)))
            h2 = (L / N) ** 2
            ts.append(t)
            Hs.append(H)
            Ms.append(float(u[2].sum()) * h2)
            Mr.append(float(u[0].sum()) * h2)
            Mp.append(float(u[1].sum()) * h2)
            Js.append(max(float(u[0].max()), float(u[1].max())))
            cx, cy, _ = solver._centroid(np.clip(u[2], 0.0, None))
            inbs.append(int(np.isfinite(cx) and 0 <= cx <= L and 0 <= cy <= L))
            maxN = max(maxN, float(np.abs(solver.reaction(u)).max()))
        if k == nsteps:
            break
        uh, u = solver.step(uh, u, t, ctrl)
        t += DT
    ts, Hs, Ms = np.array(ts), np.array(Hs), np.array(Ms)
    H0 = float(Hs[0])
    outdir = os.path.join(POINTS, "p_%s" % key)
    np.savez_compressed(outdir + ".npz", t=ts, H=Hs, M_s=Ms, M_r=np.array(Mr),
                        M_p=np.array(Mp), J=np.array(Js), inb=np.array(inbs),
                        maxN_dt=maxN * DT, wall=time.time() - t0)

    row = dict(tag=key, family=family, c_pk="%g" % cpk,
               T_p="%g" % Tp if Tp > 0 else "", duty="0.5" if family in ("square", "rev") else "1.0",
               c_dir="1,0", alpha=ALPHA, D=D, N=N, L=L, T_end="%g" % tend,
               dt=DT, seed=SEED, H0="%.6g" % H0,
               minH="%.6g" % float(Hs.min()),
               minH_ratio="%.5g" % (float(Hs.min()) / H0),
               Ms_final_L2="%.4g" % (float(Ms[-1]) / (L * L)),
               Ms_min_L2="%.4g" % (float(Ms.min()) / (L * L)),
               Ms_extinct=int(float(Ms[-1]) / (L * L) <= MS_EXTINCT),
               inb_end=inbs[-1], maxN_dt="%.3g" % (maxN * DT),
               wall_s="%.0f" % (time.time() - t0), outdir="points/p_%s.npz" % key)

    crossed = 0
    for eps in EPS_LIST:
        thr = eps * H0
        hit = np.where(Hs <= thr)[0]
        col = "t_reach%02d" % int(eps * 100)
        ecol = "E%02d" % int(eps * 100)
        if len(hit) == 0:
            row[col] = ""
            row[ecol] = ""
            continue
        crossed = 1
        i = int(hit[0])
        if i == 0:
            tr = 0.0
        else:
            h0_, h1_ = Hs[i - 1], Hs[i]
            tr = float(ts[i - 1] + (h0_ - thr) / max(h0_ - h1_, 1e-300) * (ts[i] - ts[i - 1]))
        row[col] = "%.1f" % tr
        row[ecol] = "%.1f" % energy_at(family, cpk, Tp, tr)
    row["crossed"] = crossed
    row["E_full"] = "%.1f" % energy_at(family, cpk, Tp, tend)
    if abs(H0 - H0_REF) > 5e-4:
        log("WARN H0=%.6g 偏离 v2 同族参考 %.6g（IC 口径漂移？）" % (H0, H0_REF))
    return row


# ---------------------------------------------------------------- 落盘/画图
def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_csv(row, path):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLS})


def plot_pareto(path_png, csv_path=None):
    rows = read_rows(csv_path or CSV_MAIN)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=140)
    for ax, eps, ecol, tcol in ((axes[0], 0.05, "E05", "t_reach05"),
                                (axes[1], 0.02, "E02", "t_reach02")):
        for fam, (col, mk, lab) in FAMILY_STYLE.items():
            sel = [r for r in rows if r["family"] == fam and r[ecol] and r[tcol]]
            if not sel:
                continue
            sel.sort(key=lambda r: float(r[ecol]))
            xs = [float(r[ecol]) for r in sel]
            ys = [float(r[tcol]) for r in sel]
            ax.plot(xs, ys, "-", color=col, lw=1.1, alpha=0.6)
            ax.plot(xs, ys, mk, color=col, ms=6.5, mec="k", mew=0.4, label=lab)
            for r in sel:
                ax.annotate(r["c_pk"] + ("T" + r["T_p"] if r["T_p"] else ""),
                            (float(r[ecol]), float(r[tcol])),
                            fontsize=6, xytext=(3, 3), textcoords="offset points")
        # 等能耗竖线：E* = const c=1.5 主档能耗
        ref = [r for r in rows if r["tag"] == "const_1.5" and r[ecol]]
        if ref:
            ex = float(ref[0][ecol])
            ax.axvline(ex, ls="--", color="gray", lw=1.0)
            ax.annotate("E* (const 1.5) = %.0f" % ex, (ex, ax.get_ylim()[1] * 0.98),
                        fontsize=7, ha="right", va="top", color="gray", rotation=90)
        ax.set_xlabel(r"$E=\int_0^{T_{\rm reach}}|c|^2\,dt$")
        ax.set_ylabel(r"$T_{\rm reach}$  ($H\leq %.2f\,H_0$)" % eps)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    ms0 = next((float(r["Ms_final_L2"]) for r in rows if r["family"] == "zero"),
               float("nan"))
    axes[0].set_title("open-loop Pareto  sym a=0.98 N=128 L=128 T=400\n"
                      "c=0 baseline: no crossing, M_s/L2=%.3g (natural death, "
                      "not conquest)" % ms0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path_png)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
LOCK = os.path.join(HERE, ".p3lock")


def acquire_lock():
    """单写者锁：锁存在且 900s 内更新过＝另一实例在写，直接退出（防双写事故复发）。"""
    if os.path.exists(LOCK):
        age = time.time() - os.path.getmtime(LOCK)
        if age < 900:
            print("LOCK held (age %.0fs) by another run_pareto instance; exit." % age,
                  flush=True)
            sys.exit(3)
        log("stale lock (age %.0fs) -> take over" % age)
    with open(LOCK, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))


def touch_lock():
    with open(LOCK, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="单点 key（冒烟）")
    ap.add_argument("--tend", type=float, default=None, help="覆盖 T_end（冒烟用）")
    ap.add_argument("--redo", action="store_true", help="不跳过 csv 已有 tag")
    args = ap.parse_args()

    quick = args.only is not None or (args.tend is not None and args.tend < T_END)
    csv_path = os.path.join(HERE, "results_p3_smoke.csv") if quick else CSV_MAIN
    png_path = os.path.join(HERE, "pareto_TvE_smoke.png") if quick else PNG_MAIN
    tend = args.tend or T_END
    if quick and os.path.exists(csv_path):
        os.remove(csv_path)

    done = set() if (args.redo or quick) else {r["tag"] for r in read_rows(csv_path)}
    pts = point_list(tend)
    if args.only:
        pts = [p for p in pts if p[0] == args.only]
        if not pts:
            raise SystemExit("unknown key %s" % args.only)

    log("START n=%d tend=%g quick=%s done_skip=%d" % (len(pts), tend, quick, len(done)))
    if not quick:
        acquire_lock()
    t_all = time.time()
    for key, family, cpk, Tp in pts:
        if key in done:
            log("skip %s (already in csv)" % key)
            continue
        if not quick:
            touch_lock()
        try:
            row = run_point(key, family, cpk, Tp, tend)
        except Exception as e:  # 单点失败不拖垮批次
            log("FAIL %s: %r" % (key, e))
            continue
        append_csv(row, csv_path)
        plot_pareto(png_path, csv_path)
        log("done %s family=%s cpk=%g Tp=%g t05=%s t02=%s E05=%s E02=%s "
            "Ms_f=%s wall=%ss (all %ds)"
            % (key, family, cpk, Tp, row["t_reach05"] or "-", row["t_reach02"] or "-",
               row["E05"] or "-", row["E02"] or "-", row["Ms_final_L2"],
               row["wall_s"], int(time.time() - t_all)))
    if not quick:
        plot_pareto(png_path, csv_path)
        with open(os.path.join(HERE, "DONE_P3.txt"), "w", encoding="utf-8") as f:
            f.write("ALL POINTS DONE at %s  n=%d  total_wall=%ds\n"
                    % (time.strftime("%Y-%m-%d %H:%M:%S"), len(pts), int(time.time() - t_all)))
    log("FINISH all (%d pts) in %ds" % (len(pts), int(time.time() - t_all)))


if __name__ == "__main__":
    main()
