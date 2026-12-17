# -*- coding: utf-8 -*-
"""sweep_driver_v2.py — 判据 v2 扫参驱动（import rps_control 底层件自跑循环）。

判据 v2（母席拍板）：
  H(t) := max_i std_Ω(u_i(·,t))；征服 := ∃t≤T_end: H(t) ≤ max(0.02, 0.05·H(0))。
  次指标：s 灭绝 M_s(T)/L² ≤ 0.01；末态渲图目视螺旋存活。
理论席标定件：
  eta_est：取 M_s 单调下降最长窗，k_exp:=-(1/M_s)dM_s/dt（ln-线拟合），
           对照 k=η·4c/L ⇒ η = k_exp·L/(4c)（c=0 → NaN）。
  delta_s：末态沿控制方向过 s 质心切 u_s 剖面，壁堆积峰半高全宽（对照 δ≈D/c）。

不用 solve()：其 run() 记录键固定、无 std 通道，且 save_snaps 有 round→0 缺陷；
这里用同一 RPSSolver.step / ic_spiral_pair / control_fn 复刻循环，每 rec_every
一采 (t,J,H,M,cx,cy)，自管 snap 帧渲图。求解器文件零改动。
增量落盘：每点即时 append results_v2.csv + 刷新 sweep_phase_v2.png。
"""
import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_DIR = os.path.dirname(HERE)
sys.path.insert(0, NUM_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rps_control import (RPSSolver, control_fn, ic_spiral_pair,  # noqa: E402
                         make_bangbang_control)

CSV2 = os.path.join(HERE, "results_v2.csv")
PHASE2 = os.path.join(HERE, "sweep_phase_v2.png")
POINTS_DIR = os.path.join(HERE, "points")
CONQ_H_FLOOR, CONQ_H_FRAC, MS_EXTINCT = 0.02, 0.05, 0.01
COLS = ["tag", "c_max", "mode", "alpha", "D", "N", "L", "T_end", "dt", "c_dir",
        "seed", "J0", "H0", "minH", "minH_ratio", "t_minH",
        "t_eps05", "t_eps02", "t_eps01", "conquered_v2", "time_to_conquer",
        "Ms_final", "Ms_extinct",
        "k_exp", "eta_est", "delta_s", "inb_end", "maxN_dt", "wall_s", "outdir"]


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(HERE, "v2_run.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def eta_and_kexp(ts, Ms, c, L):
    """最长单调下降窗上 ln M_s 对 t 线拟合 → k_exp；η = k_exp·L/(4c)。"""
    i0 = best_i = best_j = 0
    j = 1
    while j < len(Ms):
        if Ms[j] < Ms[j - 1] and Ms[j] > 0.05 * Ms[0]:
            j += 1
            continue
        if j - i0 > best_j - best_i:
            best_i, best_j = i0, j
        j += 1
        i0 = j
    if best_j - best_i < 8:
        return float("nan"), float("nan")
    seg_t, seg_M = ts[best_i:best_j], Ms[best_i:best_j]
    if np.any(seg_M <= 0):
        return float("nan"), float("nan")
    p = np.polyfit(seg_t, np.log(seg_M), 1)
    kexp = -float(p[0])
    eta = kexp * L / (4.0 * c) if c > 0 else float("nan")
    return kexp, eta


def delta_layer(u_s, L, cx, cy, cdir):
    """末态沿控制方向、过 s 质心切剖面，壁堆积峰半高全宽（物理长度）。"""
    N = u_s.shape[0]
    h = L / N
    ex = abs(cdir[1]) < 0.5
    i_fix = int(np.clip((cy if ex else cx) / h, 0, N - 1))
    prof = u_s[i_fix, :] if ex else u_s[:, i_fix]
    bulk = float(np.median(prof))
    peak = float(prof.max())
    if peak <= bulk + 1e-9:
        return float("nan")
    ip = int(np.argmax(prof))
    half = bulk + 0.5 * (peak - bulk)
    step = -1 if ip >= N // 2 else 1   # 从峰朝域内方向走
    i, w = ip, 0
    while 0 <= i < N and prof[i] >= half:
        i += step
        w += 1
    return 2.0 * w * h  # 半高全宽


def run_point(c, mode="const", alpha=0.98, D=1.0, n=128, L=128.0, tend=300.0,
              dt=0.05, cdir=(1.0, 0.0), seed=1, tag="", rec_every=20,
              nspir=2, ramp=0.18, tmo=900):
    d = os.path.join(POINTS_DIR, "v2_c%s_a%s_D%s_N%s_%s" % (
        str(c).replace(".", "p"), alpha, D, n, tag or "main"))
    os.makedirs(d, exist_ok=True)
    cd = np.asarray(cdir, float)
    npz = os.path.join(d, "run.npz")
    if os.path.exists(npz):          # 断点续跑：已有直接读回
        z = dict(np.load(npz))
    else:
        solver = RPSSolver(n, L, alpha, D, dt, 0.06, 1.0)
        u0 = ic_spiral_pair(n, L, alpha=alpha, nspir=nspir, seed=seed, ramp=ramp)
        ctrl = (control_fn(mode, c, cd) if mode != "bangbang"
                else make_bangbang_control(L, c))
        nsteps = int(round(tend / dt))
        uh = solver._to_spec(u0, n)
        u = u0.copy()
        t = 0.0
        hist, snaps, snap_t = [], [], []
        t0 = time.time()
        maxN = 0.0
        for k in range(nsteps + 1):
            if k % rec_every == 0:
                m = solver.metrics(u)
                hist.append((t, m["J"],
                             float(np.max([u[i].std() for i in range(3)])),
                             m["M"][0], m["M"][1], m["M"][2], m["cx"], m["cy"],
                             float(m["inb"])))
                if k % max(nsteps // 4, 1) == 0 and len(snaps) < 6:
                    snaps.append(u.copy())
                    snap_t.append(t)
                maxN = max(maxN, float(np.abs(solver.reaction(u)).max()))
            if k == nsteps:
                break
            uh, u = solver.step(uh, u, t, ctrl)
            t += dt
            if time.time() - t0 > tmo:
                log("c=%s TIMEOUT at t=%.0f, keep partial" % (c, t))
                break
        arr = np.array(hist)
        z = dict(t=arr[:, 0], J=arr[:, 1], H=arr[:, 2], M_r=arr[:, 3],
                 M_p=arr[:, 4], M_s=arr[:, 5], cx=arr[:, 6], cy=arr[:, 7],
                 inb=arr[:, 8], snaps=np.array(snaps), snap_t=np.array(snap_t),
                 uf=u, wall=time.time() - t0, maxN_dt=maxN * dt)
        np.savez_compressed(npz, **z)

    ts, H, Ms = z["t"], z["H"], z["M_s"]
    H0, minH = float(H[0]), float(H.min())
    thr = max(CONQ_H_FLOOR, CONQ_H_FRAC * H0)
    hit = np.where(H <= thr)[0]
    conv = len(hit) > 0
    ttc = "%.0f" % ts[hit[0]] if conv else ""
    kexp, eta = eta_and_kexp(ts, Ms, c, L)
    uf = z["uf"]
    dx = float(z["cx"][-1]) if np.isfinite(z["cx"][-1]) else L / 2
    dy = float(z["cy"][-1]) if np.isfinite(z["cy"][-1]) else L / 2
    dl = delta_layer(uf[2], L, dx, dy, np.asarray(cdir, float))
    Ms_fin = float(Ms[-1]) / (L * L)

    os.makedirs(d, exist_ok=True)
    # 图 1：u_s 时间序列帧（看螺旋被推向边界/消灭）
    frames = [(np.asarray(s)[2], float(tt)) for s, tt in
              zip(z["snaps"], z["snap_t"]) if float(tt) > 0]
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
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(d, "frames_s.png"))
    plt.close(fig)
    # 图 2：末态三物种（螺旋存活目视）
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
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(d, "final_state.png"))
    plt.close(fig)
    # H / M_s 轨迹
    fig, ax = plt.subplots(figsize=(5.2, 3.5), dpi=130)
    ax.plot(ts, H, lw=1.3, label="H(t)")
    ax.axhline(thr, color="k", ls="--", lw=0.8)
    ax2 = ax.twinx()
    ax2.plot(ts, Ms / (L * L), color="tab:orange", lw=0.9, label=r"$M_s/L^2$")
    ax2.set_yscale("log"); ax2.set_ylabel(r"$M_s/L^2$", color="tab:orange")
    ax.set_xlabel("t"); ax.set_ylabel("H"); ax.set_yscale("log")
    ax.set_title(r"$c_{\max}$=%s  thr=%.3f  minH=%.3f  conv=%d" % (
        c, thr, minH, int(conv)), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(d, "Htraj.png"))
    plt.close(fig)

    row = dict(tag=tag or "main", c_max=c, mode=mode, alpha=alpha, D=D, N=n * n,
               L=L, T_end=tend, dt=dt,
               c_dir=",".join("%.4g" % float(v) for v in cd), seed=seed,
               J0="%.6g" % z["J"][0], H0="%.6g" % H0, minH="%.6g" % minH,
               minH_ratio="%.4g" % (minH / H0),
               t_eps05=next(("%.0f" % ts[i] for i in range(len(ts))
                             if H[i] <= 0.05 * H0), ""),
               t_eps02=next(("%.0f" % ts[i] for i in range(len(ts))
                             if H[i] <= 0.02 * H0), ""),
               t_eps01=next(("%.0f" % ts[i] for i in range(len(ts))
                             if H[i] <= 0.01 * H0), ""),
               t_minH="%.0f" % ts[int(np.argmin(H))], conquered_v2=int(conv),
               time_to_conquer=ttc, Ms_final="%.4g" % Ms_fin,
               Ms_extinct=int(Ms_fin <= MS_EXTINCT),
               k_exp="%.4g" % kexp if np.isfinite(kexp) else "nan",
               eta_est="%.3g" % eta if np.isfinite(eta) else "nan",
               delta_s="%.3g" % dl if np.isfinite(dl) else "nan",
               inb_end=int(z["inb"][-1]), maxN_dt="%.3g" % z["maxN_dt"],
               wall_s="%.0f" % z["wall"], outdir=os.path.relpath(d, HERE))
    return row


def append_csv(row):
    new = not os.path.exists(CSV2)
    with open(CSV2, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLS})


def plot_phase2():
    m = []
    if not os.path.exists(CSV2):
        return
    with open(CSV2, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m.append(r)
    sel = [r for r in m if r["mode"] == "const" and r["c_dir"] == "1,0"
           and float(r["alpha"]) == 0.98 and float(r["L"]) == 128.0
           and float(r["T_end"]) == 300.0 and r["tag"] in ("main", "refine")]
    if not sel:
        return
    cs = np.array([float(r["c_max"]) for r in sel])
    mh = np.array([float(r["minH"]) for r in sel])
    cv = np.array([int(r["conquered_v2"]) for r in sel])
    mf = np.array([float(r["Ms_final"]) for r in sel])
    ex = np.array([int(r["Ms_extinct"]) for r in sel])
    h0 = float(sel[0]["H0"])
    thr = max(CONQ_H_FLOOR, CONQ_H_FRAC * h0)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=150)
    for k, col, lab in ((1, "#1f77b4", "conquered  (H<=thr)"),
                        (0, "#d62728", "escaped")):
        s = cv == k
        if s.any():
            ax.scatter(cs[s], np.clip(mh[s], 1e-6, None), s=55, c=col,
                       edgecolors="k", linewidths=0.4, zorder=3, label=lab)
    ax.axhline(thr, color="k", ls="--", lw=0.9)
    ax.text(0.02, thr * 1.06, r"thr = max(0.02, 0.05*H0) = %.3f" % thr,
            fontsize=7.5)
    ax.set_yscale("log"); ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel(r"$c_{\max}$   (constant open-loop, $\mathbf{c}\parallel e_x$)")
    ax.set_ylabel(r"$\min_t H(t),\;\; H=\max_i\,\mathrm{std}_\Omega(u_i)$")
    ax.set_title(r"jud. v2   $\alpha$=0.98, $D$=1, $N$=128$^2$/$L$=128, $T$=300",
                 fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for k, col, lab, mk in ((1, "#2ca02c", r"$M_s$ extinct ($\leq 0.01$)", "^"),
                            (0, "#9467bd", r"$M_s$ alive", "v")):
        s = ex == k
        if s.any():
            ax2.scatter(cs[s], np.clip(mf[s], 1e-9, None), s=55, c=col, marker=mk,
                        edgecolors="k", linewidths=0.4, zorder=3, label=lab)
    ax2.axhline(MS_EXTINCT, color="k", ls="--", lw=0.9)
    ax2.set_yscale("log"); ax2.grid(True, which="both", alpha=0.3)
    ax2.set_xlabel(r"$c_{\max}$")
    ax2.set_ylabel(r"$M_s(T)/L^2$")
    ax2.set_title(r"secondary: $s$ extinction   (theory: $c^*\approx 0.32/\eta$)",
                  fontsize=9.5)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.subplots_adjust(left=0.08, right=0.92, top=0.9, bottom=0.13)
    fig.savefig(PHASE2)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmax", required=True)
    ap.add_argument("--mode", default="const")
    ap.add_argument("--alpha", type=float, default=0.98)
    ap.add_argument("--D", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--l", dest="L", type=float, default=128.0)
    ap.add_argument("--tend", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--cdir", default="1,0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--tmo", type=int, default=900)
    a = ap.parse_args()
    cdir = tuple(float(x) for x in a.cdir.split(","))
    for c in [float(x) for x in a.cmax.split(",")]:
        t0 = time.time()
        try:
            row = run_point(c, a.mode, a.alpha, a.D, a.n, a.L, a.tend, a.dt,
                            cdir, a.seed, a.tag, 20, 2, 0.18, a.tmo)
            append_csv(row)
            try:
                plot_phase2()
            except Exception as pe:  # noqa: BLE001
                log("phase-plot warn: %r" % pe)
            log("OK c=%s tag=%s N=%s T=%s H0=%s minH=%s conv2=%s ttc=%s "
                "Ms=%s ext=%s kexp=%s eta=%s d=%s wall=%ss" % (
                    c, a.tag, a.n, a.tend, row["H0"], row["minH"],
                    row["conquered_v2"], row["time_to_conquer"], row["Ms_final"],
                    row["Ms_extinct"], row["k_exp"], row["eta_est"],
                    row["delta_s"], row["wall_s"]))
        except Exception:  # noqa: BLE001
            log("FAIL c=%s tag=%s (wall %.0fs)" % (c, a.tag, time.time() - t0))
            with open(os.path.join(HERE, "failures_v2.log"), "a",
                      encoding="utf-8") as f:
                f.write("c=%s tag=%s argv=%s\n%s\n" % (
                    c, a.tag, " ".join(sys.argv), traceback.format_exc()))
    log("BATCH DONE cmax=%s tag=%s" % (a.cmax, a.tag))


if __name__ == "__main__":
    main()
