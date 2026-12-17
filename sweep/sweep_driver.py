#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""c_max 扫参驱动（num-sweep 席；只写 num/sweep/）。

接口对齐 num/rps_control.py 真实 CLI（2026-12-03 18:41 按其 --help 校正）：
  python rps_control.py --mode const --c-max C --c-dir 1,0 --alpha A --D D
      --N N --L L --dt DT --T-end T --ic spiral --nspir 2 --ramp 0.18
      --seed 1 --record-every 20 --save-snaps 4 --out PREFIX --quiet
  产物 <out>.npz 键：t,J,M_r,M_p,M_s,cx,cy,inbounds,cvec,(snaps,tsnap)。
  求解器 metrics 里 J = max(|u_r|inf, |u_p|inf)，与本席判据同式，直接取用。

判定：J(t) 曾 <= 0.05 记征服；J 采样间隔 = record_every*dt = 1.0 时间单位。
产物：points/cmax*/(run.npz, final.png, Jtraj.csv, Jtraj.png)、results.csv、
sweep_phase.png。
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
import traceback

import numpy as np

import matplotlib
matplotlib.use("Agg")  # 禁弹可见窗
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_DIR = os.path.dirname(HERE)
MODULE_PATH = os.path.join(NUM_DIR, "rps_control.py")
POINTS_DIR = os.path.join(HERE, "points")
CSV_PATH = os.path.join(HERE, "results.csv")
PHASE_PNG = os.path.join(HERE, "sweep_phase.png")

CSV_COLS = ["c_max", "mode", "alpha", "D", "N", "T_end", "minJ",
            "conquered", "time_to_conquer"]
EXTRA_COLS = ["J0", "finalJ", "wall_s", "dt", "c_dir", "seed", "outdir"]
CONQUER_TOL = 0.05
PY = sys.executable


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def point_dir(cmax, alpha, D, n, tag=""):
    d = os.path.join(POINTS_DIR, "cmax%s_a%s_D%s_N%s%s" % (
        cmax, alpha, D, n, ("_" + tag) if tag else ""))
    os.makedirs(d, exist_ok=True)
    return d


def run_point(cmax, mode="const", alpha=0.7, D=1.0, n=128, L=128.0,
              tend=200.0, dt=0.05, cdir="1,0", seed=1, tag="", tmo=1200):
    d = point_dir(cmax, alpha, D, n, tag)
    out = os.path.join(d, "run")
    cmd = [PY, MODULE_PATH, "--mode", mode, "--c-max", str(cmax),
           "--c-dir", cdir, "--alpha", str(alpha), "--D", str(D),
           "--N", str(n), "--L", str(L), "--dt", str(dt),
           "--T-end", str(tend), "--ic", "spiral", "--nspir", "2",
           "--ramp", "0.18", "--seed", str(seed), "--record-every", "20",
           "--save-snaps", "4", "--out", out, "--quiet"]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=tmo,
                       cwd=NUM_DIR,
                       env=dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8"))
    if r.returncode != 0 or not os.path.exists(out + ".npz"):
        raise RuntimeError("solver rc=%s\nCMD=%s\nSTDOUT=%s\nSTDERR=%s" % (
            r.returncode, " ".join(cmd), (r.stdout or "")[-800:], (r.stderr or "")[-1600:]))
    z = np.load(out + ".npz", allow_pickle=False)
    t, J = np.asarray(z["t"]), np.asarray(z["J"], dtype=float)
    minJ = float(J.min())
    hit = np.where(J <= CONQUER_TOL)[0]
    conquered = bool(hit.size > 0)
    ttc = float(t[hit[0]]) if conquered else ""

    np.savetxt(os.path.join(d, "Jtraj.csv"), np.column_stack([t, J]),
               delimiter=",", header="t,J", comments="")
    # 末态 png（snap 最后一帧≈T_end）
    if "snaps" in z:
        b = np.asarray(z["snaps"])[-1]
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), dpi=130)
        for i, (ax, nm) in enumerate(zip(axes, ("rock r", "paper p", "scissors s"))):
            im = ax.imshow(b[i], origin="lower", cmap="viridis")
            ax.set_title("%s  t=%.1f" % (nm, float(z["tsnap"][-1])), fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("final state  c_max=%s α=%s D=%s N=%d" % (cmax, alpha, D, n), fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "final.png"))
        plt.close(fig)
    # J(t) 轨迹 png
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=120)
    ax.plot(t, J, lw=1.2)
    ax.axhline(CONQUER_TOL, color="crimson", ls="--", lw=0.8)
    ax.set_xlabel("t"); ax.set_ylabel(r"$J(t)$")
    ax.set_title(r"$c_{\max}=%s$  minJ=%.4g" % (cmax, minJ), fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(d, "Jtraj.png")); plt.close(fig)

    row = {"c_max": cmax, "mode": mode, "alpha": alpha, "D": D, "N": n * n,
           "T_end": tend, "minJ": "%.6g" % minJ, "conquered": int(conquered),
           "time_to_conquer": ttc, "J0": "%.6g" % J[0], "finalJ": "%.6g" % J[-1],
           "wall_s": "%.0f" % (time.time() - t0), "dt": dt, "c_dir": cdir,
           "seed": seed, "outdir": os.path.relpath(d, HERE)}
    return row


def write_csv(rows):
    exists = os.path.exists(CSV_PATH)
    cols = CSV_COLS + EXTRA_COLS
    with open(CSV_PATH, "a" if exists else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def plot_phase():
    import pandas as pd
    df = pd.read_csv(CSV_PATH)
    df = df[df["D"] == 1.0]
    df = df[df["c_dir"] == "1,0"]
    df = df[df["N"] == 16384]
    df = df[df["T_end"] == 200]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    for (al, conv), (col, mk, lab) in zip(
            [(0.7, 1), (0.7, 0), (0.98, 1), (0.98, 0)],
            [("#1f77b4", "o", r"$\alpha$=0.7 conquered"),
             ("#d62728", "o", r"$\alpha$=0.7 escaped"),
             ("#2ca02c", "^", r"$\alpha$=0.98 conquered"),
             ("#9467bd", "^", r"$\alpha$=0.98 escaped")]):
        d = df[(df["alpha"] == al) & (df["conquered"] == conv)]
        if len(d):
            ax.scatter(d["c_max"], d["minJ"].clip(lower=1e-6), s=52, c=col,
                       marker=mk, label=lab, zorder=3, edgecolors="k",
                       linewidths=0.4)
    ax.set_yscale("log")
    ax.axhline(CONQUER_TOL, color="k", ls="--", lw=0.9)
    co = 1.0 / (1.0 + float(df["alpha"].iloc[0]))
    ax.axhline(co, color="gray", ls=":", lw=1.0)
    ax.text(0.98, co, r"s-free r–p coexistence $1/(1{+}\alpha)$=%.3f" % co,
            fontsize=8, color="gray", ha="right", va="bottom")
    ax.text(0.02, 0, "")
    ax.set_xlabel(r"$c_{\max}$  (constant open-loop, $c\parallel e_x$)")
    ax.set_ylabel(r"$\min_t J(t)$   ($J=\max(\|u_r\|_\infty,\|u_p\|_\infty)$)")
    ax.set_title(r"Threshold scan: const open-loop $c\parallel e_x$, $D$=1,"
                 r" 128$^2$ grid $L$=128, $T$=200" "\n"
                 r"circles: $\alpha$=0.7 (spirals self-decay)   "
                 r"triangles: $\alpha$=0.98 (persistent spirals)", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PHASE_PNG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmax", default="0,0.25,0.5,1,1.5,2,3,4,6,8")
    ap.add_argument("--mode", default="const")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--D", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--l", type=float, default=128.0)
    ap.add_argument("--tend", type=float, default=200.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--cdir", default="1,0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tmo", type=int, default=1200)
    a = ap.parse_args()
    grid = [float(x) for x in a.cmax.split(",")]
    ok = 0
    for c in grid:
        try:
            row = run_point(c, a.mode, a.alpha, a.D, a.n, a.l, a.tend,
                            a.dt, a.cdir, a.seed, a.tag, a.tmo)
            write_csv([row])
            plot_phase()
            ok += 1
            log("c=%s minJ=%s conv=%s ttc=%s wall=%ss" % (
                c, row["minJ"], row["conquered"], row["time_to_conquer"], row["wall_s"]))
        except Exception as e:  # noqa: BLE001
            log("c=%s FAIL %s" % (c, repr(e)[:300]))
            with open(os.path.join(HERE, "failures.log"), "a", encoding="utf-8") as f:
                f.write("c=%s\n%s\n" % (c, traceback.format_exc()))
    log("done %d/%d" % (ok, len(grid)))


if __name__ == "__main__":
    main()
