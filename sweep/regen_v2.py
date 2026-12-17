# -*- coding: utf-8 -*-
"""regen_v2.py — 判据呈报修订（母席 m00321）：不重跑计算，从已有 npz 重算新列、
重渲 14+N 点末态图、重写 results_v2.csv（新 schema 含 minH_ratio 与 ε 三档时刻）、
重生成 sweep_phase_v2.png（纵轴 minH/H0 对数，颜色=conquered_v2，点形=Ms 清除态）。
用法：python regen_v2.py [--skip-render]
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sweep_driver_v2 import (CSV2, PHASE2, MS_EXTINCT, eta_and_kexp,  # noqa: E402
                             delta_layer)

NEW_COLS = ["tag", "c_max", "mode", "alpha", "D", "N", "L", "T_end", "dt",
            "c_dir", "seed", "J0", "H0", "minH", "minH_ratio", "t_minH",
            "t_eps05", "t_eps02", "t_eps01", "conquered_v2", "time_to_conquer",
            "Ms_final", "Ms_extinct", "k_exp", "eta_est", "delta_s", "inb_end",
            "maxN_dt", "wall_s", "outdir"]
EPS = (0.05, 0.02, 0.01)


def render(d, uf, snaps, snap_t, ts, H, Ms, c, alpha, D, n, L, tend, Ms_fin,
           thr, minH):
    frames = [(np.asarray(s)[2], float(tt)) for s, tt in zip(snaps, snap_t)
              if float(tt) > 0]
    frames = frames or [(uf[2], float(ts[-1]))]
    if frames[-1][1] < float(ts[-1]) - 1e-9:
        frames.append((uf[2], float(ts[-1])))
    fig, axes = plt.subplots(1, len(frames), figsize=(2.5 * len(frames), 2.7),
                             dpi=130)
    vmax = float(max(uf.max(), 1e-9))
    for ax, (s, st) in zip(np.atleast_1d(axes), frames):
        im = ax.imshow(s, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title("$t$=%.0f  $u_s$" % st, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(r"$\alpha$=%s $D$=%g $N$=%d $L$=%g $T$=%g  $c_{\max}$=%s"
                 "   $M_s/L^2$=%.3g" % (alpha, D, n, L, tend, c, Ms_fin),
                 fontsize=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04,
                        wspace=0.08)
    fig.savefig(os.path.join(d, "frames_s.png"))
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), dpi=130)
    for ax, sp, nm in zip(axes, range(3), ("rock $u_r$", "paper $u_p$",
                                           "scissors $u_s$")):
        im = ax.imshow(uf[sp], origin="lower", cmap="viridis",
                       vmin=float(uf.min()), vmax=vmax)
        ax.set_title(nm + "  $t$=%.0f" % ts[-1], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(r"final state  $c_{\max}$=%s $\alpha$=%s $D$=%g $N$=%d "
                 r"$H(T)$=%.3g" % (c, alpha, D, n, float(H[-1])), fontsize=10)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.05,
                        wspace=0.1)
    fig.savefig(os.path.join(d, "final_state.png"))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3.5), dpi=130)
    ax.plot(ts, H, lw=1.3, color="tab:blue")
    ax.axhline(thr, color="k", ls="--", lw=0.8)
    ax2 = ax.twinx()
    ax2.plot(ts, np.clip(Ms, 1e-12, None) / (L * L), color="tab:orange", lw=0.9)
    ax2.set_yscale("log"); ax2.set_ylabel(r"$M_s/L^2$", color="tab:orange")
    ax.set_xlabel("t"); ax.set_ylabel("H"); ax.set_yscale("log")
    ax.set_title(r"$c_{\max}$=%s  thr=%.3f  minH=%.3g" % (c, thr, minH),
                 fontsize=9)
    fig.subplots_adjust(left=0.1, right=0.88, top=0.9, bottom=0.14)
    fig.savefig(os.path.join(d, "Htraj.png"))
    plt.close(fig)


def recompute(rows, skip_render=False):
    out = []
    for r in rows:
        d = os.path.join(HERE, r["outdir"].replace("\\", os.sep))
        z = dict(np.load(os.path.join(d, "run.npz")))
        ts, H, Ms = z["t"], z["H"], z["M_s"]
        c, L = float(r["c_max"]), float(r["L"])
        H0, minH = float(H[0]), float(H.min())
        thr = max(0.02, 0.05 * H0)
        teps = []
        for e in EPS:
            hit = np.where(H <= e * H0)[0]
            teps.append("%.0f" % ts[hit[0]] if len(hit) else "")
        hitv = np.where(H <= thr)[0]
        kexp, eta = eta_and_kexp(ts, Ms, c, L)
        uf = z["uf"]
        dx = float(z["cx"][-1]) if np.isfinite(z["cx"][-1]) else L / 2
        dy = float(z["cy"][-1]) if np.isfinite(z["cy"][-1]) else L / 2
        cd = np.array([float(x) for x in r["c_dir"].split(",")])
        dl = delta_layer(uf[2], L, dx, dy, cd)
        Ms_fin = float(Ms[-1]) / (L * L)
        nr = dict(r)
        nr.update(minH="%.6g" % minH, minH_ratio="%.4g" % (minH / H0),
                  t_minH="%.0f" % ts[int(np.argmin(H))],
                  t_eps05=teps[0], t_eps02=teps[1], t_eps01=teps[2],
                  conquered_v2=int(len(hitv) > 0),
                  time_to_conquer="%.0f" % ts[hitv[0]] if len(hitv) else "",
                  Ms_final="%.4g" % Ms_fin, Ms_extinct=int(Ms_fin <= MS_EXTINCT),
                  k_exp="%.4g" % kexp if np.isfinite(kexp) else "nan",
                  eta_est="%.3g" % eta if np.isfinite(eta) else "nan",
                  delta_s="%.3g" % dl if np.isfinite(dl) else "nan")
        if not skip_render:
            render(d, uf, z["snaps"], z["snap_t"], ts, H, Ms, c,
                   float(r["alpha"]), float(r["D"]), int(round(np.sqrt(
                       float(r["N"])))), L, float(r["T_end"]), Ms_fin, thr,
                   minH)
        out.append(nr)
    return out


def plot_phase(rows):
    sel = [r for r in rows if r["mode"] == "const" and r["c_dir"] == "1,0"
           and float(r["alpha"]) == 0.98 and float(r["L"]) == 128.0
           and float(r["T_end"]) == 300.0
           and r["tag"] in ("main", "refine")]
    if not sel:
        return
    cs = np.array([float(r["c_max"]) for r in sel])
    rt = np.array([float(r["minH_ratio"]) for r in sel])
    cv = np.array([int(r["conquered_v2"]) for r in sel])
    ex = np.array([int(r["Ms_extinct"]) for r in sel])
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    import itertools
    for k_c, col, labc in ((1, "#1f77b4", "$H\\leq\\max(0.02,0.05H_0)$ (v2 col)"),
                           (0, "#d62728", "v2 not reached")):
        for k_e, mk, labe in ((1, "^", r"$M_s$ cleared ($\leq 0.01$)"),
                              (0, "o", r"$M_s$ alive")):
            s = (cv == k_c) & (ex == k_e)
            if s.any():
                ax.scatter(cs[s], rt[s], s=70, c=col, marker=mk,
                           edgecolors="k", linewidths=0.5, zorder=3,
                           label=labc + ", " + labe)
    for e, ls in ((0.05, "--"), (0.02, ":"), (0.01, "-.")):
        ax.axhline(e, color="grey", ls=ls, lw=0.8)
        ax.text(12.6, e, r"$%s H_0$" % e, fontsize=7, va="center",
                color="grey")
    ax.axvline(0.4, color="#7f7f7f", ls="-", lw=0.6, alpha=0.5)
    ax.annotate("c=0: natural-decay\nbaseline (no control)",
                xy=(0.0, rt[0]), xytext=(1.1, 0.30), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#555"))
    ax.set_yscale("log"); ax.grid(True, which="both", alpha=0.25)
    ax.set_xlim(-0.7, 14.2)
    ax.set_xlabel(r"$c_{\max}$   (constant open-loop, $\mathbf{c}\parallel e_x$,"
                  r"  $\alpha$=0.98, $D$=1, 128$^2$/$L$=128, $T$=300)")
    ax.set_ylabel(r"$\min_t H(t)\,/\,H(0)$   (log)")
    ax.set_title("threshold scan v2: relative heterogeneity floor",
                 fontsize=10.5)
    ax.legend(frameon=True, fontsize=7, loc="lower left", ncol=2,
              handletextpad=0.3, borderpad=0.4)
    fig.subplots_adjust(left=0.115, right=0.905, top=0.94, bottom=0.145)
    fig.savefig(PHASE2)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-render", action="store_true")
    a = ap.parse_args()
    with open(CSV2, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = recompute(rows, a.skip_render)
    bak = CSV2.replace(".csv", "_pre_regen.csv")
    if not os.path.exists(bak):
        import shutil
        shutil.copy2(CSV2, bak)
    with open(CSV2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=NEW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in NEW_COLS})
    plot_phase(rows)
    print("regen done: %d rows, phase -> %s" % (len(rows), PHASE2))


if __name__ == "__main__":
    main()
