# -*- coding: utf-8 -*-
"""r2b_all.py — R2b 加密点跑单（dense-r2b 席位，母席拍板）。

目的：R2 三点拟合 T_ext=B/(c-c**) 得 B=112.63, c**=0.2832, R2=0.99997，
3 点 2 参数有过拟合嫌疑 → c∈{0.6,0.7,0.75} 加密钉死。

口径：逐参数复刻 num/sweep/points/v2_c0p*_E3T1200 的 run 参数
（results_v2.csv 行 42-44 + v2_run.log 行 59-62 留痕）：
  mode=const, alpha=0.98(sym, Ab=None), D=1.0, n=128, L=128.0,
  T_end=1200.0, dt=0.05, c_dir=(1,0), seed=1, rec_every=20, nspir=2,
  ramp=0.18, bnd_frac=0.06, bnd_amp=1.0, tmo=900。
数值循环 = sweep_driver_v2.run_point 原样复刻（含 snaps/maxN 记录），求解器
rps_control.RPSSolver 零改动。T_ext = M_s/L^2 首穿 0.01（1 TU 网格+线性插值），
方法照抄 r2345_resample.py: t_ext() / fit_B_cinf()。

安全闸：正式长跑前先跑 c=0.5 T=20 短程，与盘上 E3T1200 c=0.5 npz 前 21 记录
逐位对比（bitwise），不过即中止不落 DONE。

产物（num/thmres/）：points_r2b/c0p6|c0p7|c0p75/{run.npz,params.json}、
R2b_fit.csv、R2b_curve.png、R2b.md、DONE_R2B.txt（最后落）、r2b_run.log、
r2b_results.json。
"""
import json
import math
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

from rps_control import RPSSolver, control_fn, ic_spiral_pair  # noqa: E402

POINTS_R2B = os.path.join(HERE, "points_r2b")
SWEEP_POINTS = os.path.join(NUM_DIR, "sweep", "points")
L = 128.0
EXT = 0.01
LOG = os.path.join(HERE, "r2b_run.log")


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- 复刻循环
def run_point(c, outdir, alpha=0.98, D=1.0, n=128, L=128.0, tend=1200.0,
              dt=0.05, cdir=(1.0, 0.0), seed=1, rec_every=20, nspir=2,
              ramp=0.18, tmo=900):
    """sweep_driver_v2.run_point 的数值循环原样复刻（去绘图，npz 键名不变）。"""
    os.makedirs(outdir, exist_ok=True)
    cd = np.asarray(cdir, float)
    solver = RPSSolver(n, L, alpha, D, dt, 0.06, 1.0)
    u0 = ic_spiral_pair(n, L, alpha=alpha, nspir=nspir, seed=seed, ramp=ramp)
    ctrl = control_fn("const", c, cd)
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
    return z


# ---------------------------------------------------------------- T_ext / 拟合（照抄 r2345_resample.py）
def t_ext(t, Ms, L):
    m = Ms / (L * L)
    idx = np.nonzero(m <= EXT)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if i == 0:
        return float(t[0])
    t0, t1, y0, y1 = t[i - 1], t[i], m[i - 1], m[i]
    if y1 == y0:
        return float(t[i])
    return float(t0 + (EXT - y0) * (t1 - t0) / (y1 - y0))


def fit_B_cinf(cs, Ts):
    """网格 c** ∈ (0, cmin-1e-3)，B 线性回归闭式；最小化 SSE（同 R2）。"""
    best = (np.inf, None, None)
    for ci in np.linspace(1e-4, cs.min() - 1e-3, 200001):
        x = 1.0 / (cs - ci)
        B = float(np.dot(Ts, x) / np.dot(x, x))
        res = Ts - B * x
        ss = float(np.dot(res, res))
        if ss < best[0]:
            best = (ss, float(ci), B)
    return best


def do_fit(cvals, tvals):
    cs_ = np.array([float(v) for v in cvals])
    Ts_ = np.array([float(v) for v in tvals])
    ss_min, cstar, _ = fit_B_cinf(cs_, Ts_)
    x = 1.0 / (cs_ - cstar)
    B = float(np.dot(Ts_, x) / np.dot(x, x))
    pred = B * x
    resid = Ts_ - pred
    sstot = float(np.sum((Ts_ - Ts_.mean()) ** 2))
    R2 = 1.0 - float(np.dot(resid, resid)) / sstot if sstot > 0 else float("nan")
    return dict(B=B, c_starstar=cstar, R2=R2,
                resid=[float(v) for v in resid], ss_min=ss_min)


# ---------------------------------------------------------------- 主流程
def main():
    t_start = time.time()
    log("R2B start pid=%s" % os.getpid())

    # ---- 0) 逐位复刻闸：c=0.5 短程 T=20 vs 盘上 E3T1200 c=0.5 npz ----
    ref_npz = os.path.join(SWEEP_POINTS, "v2_c0p5_a0.98_D1.0_N128_E3T1200",
                           "run.npz")
    zref = np.load(ref_npz, allow_pickle=False)
    zchk = run_point(0.5, os.path.join(HERE, "_reprocheck_tmp"), tend=20.0)
    bit_ok = True
    for key in ("t", "J", "H", "M_r", "M_p", "M_s"):
        a, b = zchk[key], zref[key][:len(zchk[key])]
        if a.shape != b.shape or not np.array_equal(a, b):
            bit_ok = False
            log("REPRO-CHECK MISMATCH key=%s maxdiff=%.3g" %
                (key, float(np.max(np.abs(a - b)))))
    log("REPRO-CHECK(c=0.5 T=20 vs E3T1200 npz 前21记录 bitwise): %s" %
        ("PASS" if bit_ok else "FAIL"))
    if not bit_ok:
        log("ABORT: 复刻不过闸，参数与 E3T1200 原批对不上，停跑如实报。")
        sys.exit(2)

    # ---- 1) 三点正跑 ----
    specs = [(0.6, "c0p6"), (0.7, "c0p7"), (0.75, "c0p75")]
    params_common = dict(
        alpha_mode="sym", alpha=0.98, Ab=None, D=1.0, N_grid=128, L=128.0,
        T_end=1200.0, dt=0.05, mode="const", c_dir=[1.0, 0.0], seed=1,
        rec_every=20, nspir=2, ramp=0.18, bnd_frac=0.06, bnd_amp=1.0, tmo=900,
        solver="num/rps_control.py RPSSolver (ETDRK2, 零改动)",
        repro_source=("num/sweep/results_v2.csv rows 42-44 (E3T1200 c=0.3/0.4/"
                      "0.5) + num/sweep/v2_run.log rows 59-62; loop copied "
                      "from num/sweep/sweep_driver_v2.py run_point"),
        repro_check="c=0.5 T=20 short run bitwise-equal to E3T1200 npz rows 0-20",
        python=sys.version,
    )
    new_pts = {}
    for c, name in specs:
        outdir = os.path.join(POINTS_R2B, name)
        if os.path.exists(os.path.join(outdir, "run.npz")):
            log("skip c=%s (run.npz exists)" % c)
            z = dict(np.load(os.path.join(outdir, "run.npz")))
        else:
            t0 = time.time()
            z = run_point(c, outdir)
            np.savez_compressed(os.path.join(outdir, "run.npz"), **z)
            p = dict(params_common)
            p["c"] = c
            p["wall_s"] = float(z["wall"])
            with open(os.path.join(outdir, "params.json"), "w",
                      encoding="utf-8") as f:
                json.dump(p, f, ensure_ascii=False, indent=2)
            log("RAN c=%s wall=%.0fs Ms_end/L2=%.4g" %
                (c, time.time() - t0, float(z["M_s"][-1] / (L * L))))
        te = t_ext(z["t"].astype(float), z["M_s"].astype(float), L)
        new_pts[c] = dict(T_ext=te, Ms_end=float(z["M_s"][-1] / (L * L)),
                          T_end=float(z["t"][-1]),
                          path=os.path.join(outdir, "run.npz").replace("\\", "/"))
        log("c=%.2f T_ext=%s Ms_end/L2=%.6g" %
            (c, "None" if te is None else "%.3f" % te, new_pts[c]["Ms_end"]))

    # ---- 2) 原 3 fitpt 从 npz 重算（同方法，防硬编码漂移）----
    orig = {
        0.4: (os.path.join(SWEEP_POINTS, "v2_c0p4_a0.98_D1.0_N128_E3T1200",
                           "run.npz"), "E3T1200"),
        0.5: (os.path.join(SWEEP_POINTS, "v2_c0p5_a0.98_D1.0_N128_E3T1200",
                           "run.npz"), "E3T1200"),
        1.0: (os.path.join(SWEEP_POINTS, "v2_c1p0_a0.98_D1.0_N128_E4T1200",
                           "run.npz"), "E4T1200"),
    }
    old_pts = {}
    for c, (p, tag) in orig.items():
        z = np.load(p, allow_pickle=False)
        te = t_ext(z["t"].astype(float), z["M_s"].astype(float), L)
        old_pts[c] = dict(T_ext=te, Ms_end=float(z["M_s"][-1] / (L * L)),
                          T_end=float(z["t"][-1]), tag=tag,
                          path=p.replace("\\", "/"))
        log("OLD c=%.2f T_ext=%s (tag=%s)" %
            (c, "None" if te is None else "%.3f" % te, tag))

    # ---- 3) 三点 vs 六点拟合 ----
    cs3 = sorted(old_pts)
    Ts3 = [old_pts[c]["T_ext"] for c in cs3]
    fit3 = do_fit(cs3, Ts3)
    cs6 = sorted(set(cs3) | set(new_pts))
    Ts6 = [(old_pts if c in old_pts and c not in new_pts else
            (new_pts if c in new_pts else old_pts))[c]["T_ext"] for c in cs6]
    fit6 = do_fit(cs6, Ts6)
    log("FIT3 B=%.4f c**=%.5f R2=%.5f resid=%s" %
        (fit3["B"], fit3["c_starstar"], fit3["R2"], np.round(fit3["resid"], 3)))
    log("FIT6 B=%.4f c**=%.5f R2=%.5f resid=%s" %
        (fit6["B"], fit6["c_starstar"], fit6["R2"], np.round(fit6["resid"], 3)))

    # ---- 4) R2b_fit.csv ----
    import csv
    csv_path = os.path.join(HERE, "R2b_fit.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "tag", "c", "T_end", "T_ext", "Ms_end_over_L2",
                    "resid_3pt", "resid_6pt", "source_npz"])
        for c in sorted(set(list(old_pts) + list(new_pts))):
            rec = (new_pts.get(c) or old_pts[c])
            tag = old_pts.get(c, {}).get("tag", "R2b")
            r3 = ""
            if c in old_pts and old_pts[c]["T_ext"] is not None and c in cs3:
                r3 = "%.3f" % fit3["resid"][cs3.index(c)]
            r6 = ("%.3f" % fit6["resid"][cs6.index(c)]
                  if rec["T_ext"] is not None else "")
            w.writerow(["point", tag, c, "%.1f" % rec["T_end"],
                        "" if rec["T_ext"] is None else "%.3f" % rec["T_ext"],
                        "%.6g" % rec["Ms_end"], r3, r6, rec["path"]])
        w.writerow(["fit", "3pt(c=0.4,0.5,1.0)", "", "",
                    "B=%.4f" % fit3["B"], "c**=%.5f" % fit3["c_starstar"],
                    "R2=%.5f" % fit3["R2"], "", "model T_ext=B/(c-c**)"])
        w.writerow(["fit", "6pt(c=0.4,0.5,0.6,0.7,0.75,1.0)", "", "",
                    "B=%.4f" % fit6["B"], "c**=%.5f" % fit6["c_starstar"],
                    "R2=%.5f" % fit6["R2"], "", "model T_ext=B/(c-c**)"])
    log("R2b_fit.csv written")

    # ---- 5) 机器可读 json ----
    res = dict(repro_check="PASS" if bit_ok else "FAIL",
               new_pts={str(k): v for k, v in new_pts.items()},
               old_pts={str(k): v for k, v in old_pts.items()},
               fit3=fit3, fit6=fit6, cs6=cs6, Ts6=Ts6,
               wall_total_s=time.time() - t_start)
    with open(os.path.join(HERE, "r2b_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)

    # ---- 6) R2b_curve.png ----
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=160)
    cc = np.linspace(0.32, 1.06, 2000)
    for fit, lab, col in ((fit3, "3-pt fit (R2)", "#1f77b4"),
                          (fit6, "6-pt fit (R2b)", "#d62728")):
        yy = fit["B"] / (cc - fit["c_starstar"])
        m = (yy <= 1250) & (cc >= fit["c_starstar"] + 0.30 / fit["B"] * 1)
        ax.plot(cc[m], yy[m], color=col, lw=1.6,
                label=r"%.4s: B=%.2f, c$^{**}$=%.4f, R$^2$=%.5f" %
                (lab, fit["B"], fit["c_starstar"], fit["R2"]))
    for c in sorted(set(list(old_pts) + list(new_pts))):
        rec = (new_pts.get(c) or old_pts[c])
        if rec["T_ext"] is None:
            continue
        isnew = c in new_pts
        ax.scatter([c], [rec["T_ext"]], s=70, marker="o" if not isnew else "s",
                   facecolor="#d62728" if isnew else "#1f77b4",
                   edgecolors="k", linewidths=0.6, zorder=5,
                   label="new R2b point" if c == specs[0][0] else
                   ("orig R2 point" if c == 0.4 else None))
    ax.set_xlabel(r"$c$ (constant open-loop, sym $\alpha$=0.98, $D$=1, $N$=128, $L$=128)")
    ax.set_ylabel(r"$T_{\rm ext}$  (first $M_s/L^2=0.01$, 1 TU grid + interp)")
    ax.set_title(r"$T_{\rm ext}(c)=B/(c-c^{**})$:  3-pt vs 6-pt fit"
                 r"   ($\alpha$=0.98 sym, $D$=1, $N$=128$^2$, $L$=128)")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1100)
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "R2b_curve.png"))
    plt.close(fig)
    log("R2b_curve.png written")

    log("R2B ALL DONE wall=%.0fs" % (time.time() - t_start))
    return res


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL:\n" + traceback.format_exc())
        sys.exit(1)
