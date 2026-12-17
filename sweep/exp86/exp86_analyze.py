# -*- coding: utf-8 -*-
"""exp86_analyze.py — 读盘上 npz/csv 做 §8.6 三分析（零重跑）：
E1 长记录切 [0,300]/[300,600] 两窗各拟 k_eff；E2 k_eff 对 cT/L² 与 cT/L collapse；
E3 c*(T) 灭/未灭 + c*∞+B/T 拟合。产物落 exp86/。"""
import os, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SWEEP = os.path.dirname(HERE)
POINTS = os.path.join(SWEEP, "points")
L, ALPHA = 128.0, 0.98


def mono_fit(ts, Ms, t0, t1):
    """窗 [t0,t1] 内最长单调降段 ln 线拟合 → k。"""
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


def load_npz(dirname):
    return dict(np.load(os.path.join(POINTS, dirname, "run.npz")))


def e1():
    rows = []
    for c, dname in (("0.5", "v2_c0p5_a0.98_D1.0_N128_long600"),
                     ("1.0", "v2_c1p0_a0.98_D1.0_N128_long600"),
                     ("2.0", "v2_c2p0_a0.98_D1.0_N128_long600")):
        if not os.path.exists(os.path.join(POINTS, dname, "run.npz")):
            rows.append([c, "MISSING", "", "", "", ""]); continue
        z = load_npz(dname)
        ts, Ms = z["t"], z["M_s"]
        kA, nA = mono_fit(ts, Ms, 0.0, 300.0)
        kB, nB = mono_fit(ts, Ms, 300.0, 600.0)
        rows.append([c, "%.5g" % kA, nA, "%.5g" % kB, nB,
                     "ratioB_A=%.3g" % (kB / kA if kA == kA and kA else float('nan'))])
    with open(os.path.join(HERE, "E1_keff_windows.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["c_max", "k_eff_w1_0_300", "npts_w1", "k_eff_w2_300_600",
                    "npts_w2", "note"])
        w.writerows(rows)
    print("E1:", rows, flush=True)


def read_csv_rows(tag):
    with open(os.path.join(SWEEP, "results_v2.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["tag"] == tag]


def e2():
    pts = []
    for tag in ("E2L48", "E2L96", "E2L128", "E2L256"):
        for r in read_csv_rows(tag):
            k = r["k_exp"]
            if k in ("nan", ""):
                continue
            c, Lc = float(r["c_max"]), float(r["L"])
            T = float(r["T_end"])
            pts.append((Lc, c, float(k), c * T / Lc ** 2, c * T / Lc))
    if not pts:
        print("E2: no points", flush=True)
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), dpi=130)
    mk = {48.0: "o", 96.0: "s", 128.0: "^", 256.0: "D"}
    for ax, (xidx, xlab) in zip(axes, ((3, r"$cT/L^2$"), (4, r"$cT/L$"))):
        for Lc in sorted({p[0] for p in pts}):
            sub = [p for p in pts if p[0] == Lc]
            ax.scatter([p[xidx] for p in sub], [p[2] for p in sub], marker=mk[Lc],
                       s=26, label="L=%g" % Lc)
        ax.axhline((1 - ALPHA) / (1 + ALPHA), color="grey", lw=0.7, ls="--",
                   label=r"$k_c=(1-\alpha)/(1+\alpha)$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xlab); ax.set_ylabel(r"$k_{\rm eff}$ (fit, T=600)")
        ax.legend(fontsize=6, loc="best")
    axes[0].set_title("E2 collapse test (a): vs $cT/L^2$")
    axes[1].set_title("(b): vs $cT/L$")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "E2_collapse.png"))
    plt.close(fig)
    with open(os.path.join(HERE, "E2_points.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["L", "c", "k_eff", "cT/L2", "cT/L"])
        for p in pts:
            w.writerow(["%g" % p[0], "%g" % p[1], "%.5g" % p[2],
                        "%.4g" % p[3], "%.4g" % p[4]])
    print("E2 pts:", len(pts), flush=True)


def e3():
    rows = read_csv_rows("E3T600") + read_csv_rows("E3T1200")
    if not rows:
        print("E3: no rows", flush=True)
        return
    by = {}
    for r in rows:
        by.setdefault(float(r["T_end"]), []).append(
            (float(r["c_max"]), float(r["Ms_final"])))
    mid = {}
    for T, lst in sorted(by.items()):
        lst.sort()
        ext = [(c, m) for c, m in lst if m <= 0.01]
        if ext and ext[0][0] > min(c for c, _ in lst):
            cs = sorted(c for c, _ in lst)
            i = [j for j, (c, m) in enumerate(lst) if m <= 0.01][0]
            mid[T] = (cs[i - 1] + cs[i]) / 2 if i > 0 else cs[0]
            verdict = "bracket (%g,%g]" % (cs[i - 1], cs[i])
        elif ext:
            mid[T] = min(c for c, _ in lst) / 2
            verdict = "all-extinct, upper only"
        else:
            mid[T] = max(c for c, _ in lst)
            verdict = "none-extinct, lower only"
        print("E3 T=%g:" % T, [(c, "%.3g" % m) for c, m in lst], verdict, flush=True)
    # 拟合 c*(T)=c*inf+B/T：T=300 用主扫中点 0.6875
    ptsT = [(300.0, 0.6875)] + [(T, m) for T, m in sorted(mid.items()) if m]
    X = np.array([[1.0, 1.0 / T] for T, _ in ptsT])
    y = np.array([m for _, m in ptsT])
    sol, *_ = np.linalg.lstsq(X, y, rcond=None)
    cinf, B = float(sol[0]), float(sol[1])
    pred = {T: cinf + B / T for T in (600.0, 1200.0)}
    with open(os.path.join(HERE, "E3_cstar_fit.txt"), "w", encoding="utf-8") as f:
        f.write("points(T,c*)=%s\nc*inf=%.4f B=%.2f\npred c*(600)=%.4f c*(1200)=%.4f\n"
                "theory席参考: c*inf~0.25 B~130 c*(1200)~0.36\n"
                % (ptsT, cinf, B, pred[600.0], pred[1200.0]))
    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=130)
    for T, m in ptsT:
        ax.scatter(1.0 / T, m, s=30)
    Ts = np.linspace(min(p[0] for p in ptsT) * 0.8, 1400, 50)
    ax.plot(1 / Ts, cinf + B / Ts, "-", lw=1,
            label=r"fit $c^*=%.3g+%.3g/T$" % (cinf, B))
    ax.axhline(0.25, color="grey", ls="--", lw=0.7, label=r"theory $c^*_\infty=0.25$")
    ax.set_xlabel(r"$1/T$"); ax.set_ylabel(r"$c^*(T)$ (extinction threshold)")
    ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "E3_cstarT.png"))
    plt.close(fig)


if __name__ == "__main__":
    e1(); e2(); e3()
    print("ANALYZE DONE", flush=True)
