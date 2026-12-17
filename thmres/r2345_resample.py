# -*- coding: utf-8 -*-
"""r2345_resample.py — 定理①修订菜单 R2/R3/R4/R5 纯重采样（零新跑）。
数据正身（§9.0）：
  num/sweep/results_v2.csv + num/sweep/points/v2_*/run.npz   (sym α=0.98 L=128)
  num/cyclic_control/results_cc.csv + cc_cmax*_{Sea256,A98sym}.npz (L=256)
判据（§9.3/README）：灭种线 M_s/L² ≤ 0.01；H 穿线 ε=0.02（cc csv 绝对线）＋0.02·H0（工单字面）双列并报。
产物落 num/thmres/：R2_fit.csv, R3_cross_table.csv, R3_overlay*.png, R2345.md, DONE_R2345.txt。"""
import os, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\AgentWork\20261203_paper博弈论\num"
OUT = os.path.join(ROOT, "thmres")
POINTS = os.path.join(ROOT, "sweep", "points")
CC = os.path.join(ROOT, "cyclic_control")
os.makedirs(OUT, exist_ok=True)
log_lines = []
def log(s):
    print(s, flush=True)
    log_lines.append(str(s))

# ---------------- 载入 ----------------
def load_sweep(tag_dir):
    p = os.path.join(POINTS, tag_dir, "run.npz")
    z = np.load(p, allow_pickle=False)
    return p, z["t"].astype(float), z["H"].astype(float), z["M_s"].astype(float)

def load_cc(fn):
    p = os.path.join(CC, fn)
    z = np.load(p, allow_pickle=False)
    return p, z["t"].astype(float), z["H"].astype(float), z["Ms"].astype(float)

L_SYM, L_CC = 128.0, 256.0
EXT = 0.01          # M_s/L² 灭种线
EPS_ABS = 0.02      # H 线（cc csv / §9.3 语义）

# ================= R2 =================
# T_ext(c) := 首个 M_s/L² ≤ 0.01 的时刻（网格步长 1 TU，线性插值细化）。csv 无此列（time_to_conquer=H 地板线）→ npz 自算。
def t_ext(t, Ms, L):
    m = Ms / (L * L)
    idx = np.nonzero(m <= EXT)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if i == 0:
        return float(t[0])
    # 线性插值穿越时刻
    t0, t1, y0, y1 = t[i - 1], t[i], m[i - 1], m[i]
    if y1 == y0:
        return float(t[i])
    return float(t0 + (EXT - y0) * (t1 - t0) / (y1 - y0))

R2_ROWS = [  # (tag, c, npz dir, L)
    ("E3T600", 0.3, "v2_c0p3_a0.98_D1.0_N128_E3T600", L_SYM),
    ("E3T600", 0.4, "v2_c0p4_a0.98_D1.0_N128_E3T600", L_SYM),
    ("E3T600", 0.5, "v2_c0p5_a0.98_D1.0_N128_E3T600", L_SYM),
    ("E3T1200", 0.3, "v2_c0p3_a0.98_D1.0_N128_E3T1200", L_SYM),
    ("E3T1200", 0.4, "v2_c0p4_a0.98_D1.0_N128_E3T1200", L_SYM),
    ("E3T1200", 0.5, "v2_c0p5_a0.98_D1.0_N128_E3T1200", L_SYM),
    ("E4T1200", 0.5, "v2_c0p5_a0.98_D1.0_N128_E4T1200", L_SYM),
    ("E4T1200", 1.0, "v2_c1p0_a0.98_D1.0_N128_E4T1200", L_SYM),
]
r2 = []
for tag, c, d, L in R2_ROWS:
    p, t, H, Ms = load_sweep(d)
    te = t_ext(t, Ms, L)
    Tend = float(t[-1])
    r2.append(dict(tag=tag, c=c, path=p.replace("\\", "/"), Tend=Tend,
                   T_ext=te, Ms_end=float(Ms[-1] / (L * L))))
for r in r2:
    log("R2 %-8s c=%.1f T_end=%4d T_ext=%s Ms_end/L2=%.4g" %
        (r["tag"], r["c"], r["Tend"], ("%.1f" % r["T_ext"]) if r["T_ext"] is not None else "未穿(>T_end)", r["Ms_end"]))

# 拟合 T_ext(c)=B/(c-c**)：点 = 每个达到灭种的 c 取一条轨迹（c=0.5 三条 E3T600/E3T1200/E4T1200 同 IC 同 dt，取 T_ext 最早者并验一致性）
fit_pts = []
for c in sorted({r["c"] for r in r2 if r["T_ext"] is not None}):
    cand = [r for r in r2 if r["c"] == c and r["T_ext"] is not None]
    best = min(cand, key=lambda r: r["T_ext"])
    spread = max(r["T_ext"] for r in cand) - min(r["T_ext"] for r in cand)
    fit_pts.append((c, best["T_ext"], best["tag"], spread, len(cand)))
    log("R2 fit-pt c=%.1f T_ext=%.2f (from %s, n_runs=%d, spread=%.3g)" %
        (c, best["T_ext"], best["tag"], len(cand), spread))

cs = np.array([f[0] for f in fit_pts]); Ts = np.array([f[1] for f in fit_pts])
def fit_B_cinf(cs, Ts):
    """网格 c** ∈ (0, cmin-1e-3)，B 线性回归 T = B*x, x=1/(c-c**)；最小二乘闭式 B=ΣTx/Σx²。"""
    best = (np.inf, None, None)
    for ci in np.linspace(1e-4, cs.min() - 1e-3, 200001):
        x = 1.0 / (cs - ci)
        B = float(np.dot(Ts, x) / np.dot(x, x))
        res = Ts - B * x
        ss = float(np.dot(res, res))
        if ss < best[0]:
            best = (ss, float(ci), B)
    return best
ss_min, c_starstar, B_fit = fit_B_cinf(cs, Ts)
x = 1.0 / (cs - c_starstar)
B_ls = float(np.dot(Ts, x) / np.dot(x, x)); B_fit = B_ls
pred = B_fit * x
resid = Ts - pred
ss_tot = float(np.sum((Ts - Ts.mean()) ** 2))
R2score = 1.0 - ss_min / ss_tot if ss_tot > 0 else float("nan")
log("R2 FIT: B=%.3f c**=%.4f R2=%.4f resid=%s" % (B_fit, c_starstar, R2score, np.round(resid, 2)))

# 对照拟合（无约束锚 c**=0：纯 T=B/c）与 B/(c-c**) 固定 c**=0.35（甲′锚中点）作稳健性
def fit_fixed_cinf(ci):
    x = 1.0 / (cs - ci)
    B = float(np.dot(Ts, x) / np.dot(x, x))
    res = Ts - B * x
    ss = float(np.dot(res, res))
    return B, ss, 1.0 - ss / ss_tot
cmp_rows = []
for ci in (0.0, 0.30, 0.35, 0.40):
    if ci < cs.min():
        Bc, ssc, r2c = fit_fixed_cinf(ci)
        cmp_rows.append((ci, Bc, r2c))
        log("R2 cmp c**=%.2f 固定: B=%.3f R2=%.4f" % (ci, Bc, r2c))

with open(os.path.join(OUT, "R2_fit.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["kind", "tag", "c", "T_end", "T_ext", "Ms_end_over_L2", "residual", "source_npz"])
    for r in r2:
        w.writerow(["point", r["tag"], r["c"], r["Tend"],
                    "" if r["T_ext"] is None else "%.3f" % r["T_ext"],
                    "%.6g" % r["Ms_end"], "", r["path"]])
    for (c, te, tg, sp, n) in fit_pts:
        i = [j for j, cc2 in enumerate(cs) if cc2 == c][0]
        w.writerow(["fitpt", tg, c, "", "%.3f" % te, "", "%.3f" % resid[i], "used_in_fit(n=%d,spread=%.3g)" % (n, sp)])
    w.writerow(["fit", "free-c**", "", "", "B=%.4f" % B_fit, "c**=%.5f" % c_starstar, "R2=%.5f" % R2score, "model T_ext=B/(c-c**)"])
    for ci, Bc, r2c in cmp_rows:
        w.writerow(["fit", "fixed-c**", "", ci, "B=%.4f" % Bc, "", "R2=%.5f" % r2c, "robustness"])
log("R2_fit.csv written")

# ================= R3 =================
R3_SPECS = [  # (tag, c, npz file, csv 参照 t_cross)
    ("Sea256", 0.5, "cc_cmax0.5_Sea256.npz"),
    ("Sea256", 1.0, "cc_cmax1_Sea256.npz"),
    ("Sea256", 2.0, "cc_cmax2_Sea256.npz"),
    ("A98sym", 0.5, "cc_cmax0.5_A98sym.npz"),
    ("A98sym", 1.0, "cc_cmax1_A98sym.npz"),
    ("A98sym", 2.0, "cc_cmax2_A98sym.npz"),
]
def first_cross(t, H, thr):
    idx = np.nonzero(H <= thr)[0]
    if len(idx) == 0:
        return None
    return int(idx[0])

r3rows = []
curves = {}
for tag, c, fn in R3_SPECS:
    p, t, H, Ms = load_cc(fn)
    L2 = L_CC * L_CC
    ms2 = Ms / L2
    H0 = float(H[0])
    thr_abs, thr_rel = EPS_ABS, 0.02 * H0
    i_abs = first_cross(t, H, thr_abs)
    i_rel = first_cross(t, H, thr_rel)
    tc_abs = float(t[i_abs]) if i_abs is not None else None
    tc_rel = float(t[i_rel]) if i_rel is not None else None
    m_abs = float(ms2[i_abs]) if i_abs is not None else None
    m_rel = float(ms2[i_rel]) if i_rel is not None else None
    if m_abs is None:
        verdict = "NO_CROSS(minH=%.4g>0.02)" % float(H.min())
    else:
        verdict = "PASS" if m_abs <= 0.05 else "FAIL"
    if m_rel is None:
        verdict_rel = "NO_CROSS"
    else:
        verdict_rel = "PASS" if m_rel <= 0.05 else "FAIL"
    r3rows.append([tag, c, fn, "%.6g" % H0,
                   "" if tc_abs is None else "%.1f" % tc_abs,
                   "" if m_abs is None else "%.4g" % m_abs, verdict,
                   "" if tc_rel is None else "%.1f" % tc_rel,
                   "" if m_rel is None else "%.4g" % m_rel, verdict_rel,
                   "%.6g" % float(H.min()), "%.4g" % float(ms2[-1])])
    log("R3 %-7s c=%.1f H0=%.6g | 0.02线: t=%s Ms/L2=%s %s | 0.02H0线: t=%s Ms/L2=%s %s | minH=%.4g Ms_end=%.4g" %
        (tag, c, H0, tc_abs, m_abs, verdict, tc_rel, m_rel, verdict_rel, H.min(), ms2[-1]))
    curves[(tag, c)] = (t, H, ms2, H0, p)

with open(os.path.join(OUT, "R3_cross_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["tag", "c", "npz", "H0",
                "t_cross(0.02abs)", "Ms_over_L2@t_cross", "PASS_FAIL(0.02abs)",
                "t_cross(0.02*H0)", "Ms_over_L2@t_cross", "PASS_FAIL(0.02*H0)",
                "minH", "Ms_over_L2_end"])
    w.writerows(r3rows)
log("R3_cross_table.csv written")

# 叠图：每行一族，每列一 c；H 左轴、M_s/L² 右轴 log
fams = ["Sea256", "A98sym"]
cs3 = [0.5, 1.0, 2.0]
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
for i, fam in enumerate(fams):
    for j, c in enumerate(cs3):
        t, H, ms2, H0, p = curves[(fam, c)]
        ax = axes[i, j]; ax2 = ax.twinx()
        ax.plot(t, H, color="tab:blue", lw=1.3, label="H(t)")
        ax.axhline(0.02, color="tab:blue", ls="--", lw=0.9)
        ax.axhline(0.02 * H0, color="tab:blue", ls=":", lw=0.9)
        ax2.plot(t, np.maximum(ms2, 1e-18), color="tab:red", lw=1.3, label=r"$M_s/L^2$")
        ax2.axhline(0.01, color="tab:red", ls="--", lw=0.9)
        ax2.axhline(0.05, color="tab:orange", ls="--", lw=0.9)
        i_abs = first_cross(t, H, 0.02)
        if i_abs is not None:
            ax.axvline(t[i_abs], color="k", lw=0.8, alpha=0.6)
            ax2.plot([t[i_abs]], [max(ms2[i_abs], 1e-18)], "k*", ms=11)
            ax.annotate("cross t=%.0f\nMs/L2=%.2g" % (t[i_abs], ms2[i_abs]),
                        xy=(t[i_abs], H[i_abs]), xytext=(8, 24), textcoords="offset points", fontsize=8)
        ax.set_title("%s c=%.1f" % (fam, c), fontsize=10)
        ax.set_xlabel("t (TU)"); ax.set_ylabel("H", color="tab:blue")
        ax2.set_ylabel(r"$M_s/L^2$", color="tab:red"); ax2.set_yscale("log")
        ax.tick_params(axis="y", labelcolor="tab:blue"); ax2.tick_params(axis="y", labelcolor="tab:red")
        if i == 0 and j == 0:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
fig.suptitle("R3: H(t) vs M_s/L2(t), first-cross of H=0.02 line vs Ms/L2 (<=0.05 = PASS); star = crossing point")
fig.savefig(os.path.join(OUT, "R3_overlay.png"), dpi=130)
plt.close(fig)
for fam in fams:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for j, c in enumerate(cs3):
        t, H, ms2, H0, p = curves[(fam, c)]
        ax = axes[j]; ax2 = ax.twinx()
        ax.plot(t, H, color="tab:blue", lw=1.4, label="H(t)")
        ax.axhline(0.02, color="tab:blue", ls="--", lw=1.0, label="H=0.02")
        ax2.plot(t, np.maximum(ms2, 1e-18), color="tab:red", lw=1.4, label=r"$M_s/L^2$")
        ax2.axhline(0.01, color="tab:red", ls="--", lw=1.0, label=r"$M_s/L^2$=0.01")
        ax2.axhline(0.05, color="tab:orange", ls="--", lw=1.0, label=r"$M_s/L^2$=0.05")
        i_abs = first_cross(t, H, 0.02)
        if i_abs is not None:
            ax.axvline(t[i_abs], color="k", lw=0.9, alpha=0.6)
            ax2.plot([t[i_abs]], [max(ms2[i_abs], 1e-18)], "k*", ms=13)
        ax.set_title("%s c=%.1f (H0=%.4f)" % (fam, c, H0))
        ax.set_xlabel("t (TU)"); ax.set_ylabel("H", color="tab:blue")
        ax2.set_ylabel(r"$M_s/L^2$", color="tab:red"); ax2.set_yscale("log")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    fig.suptitle("R3 overlay: %s (star = M_s/L2 at first H<=0.02 cross)" % fam)
    fig.savefig(os.path.join(OUT, "R3_overlay_%s.png" % fam), dpi=130)
    plt.close(fig)
log("R3_overlay.png / _Sea256.png / _A98sym.png written")

# ================= R4 =================
p4, t4, H4, Ms4 = load_sweep("v2_c0p3_a0.98_D1.0_N128_E3T1200")
H0_ = float(H4[0]); Tend4 = float(t4[-1])
m200 = (t4 <= 200.0)
minH200 = float(H4[m200].min()); argmin200 = float(t4[m200][np.argmin(H4[m200])])
maxH200 = float(H4[m200].max()); argmax200 = float(t4[m200][np.argmax(H4[m200])])
minH_all = float(H4.min()); argmin_all = float(t4[np.argmin(H4)])
frac_above = float(np.mean(H4[m200] > H0_ * (1 + 1e-12)))
# 单调性细查：前 200 TU 有多少样本低于 H0（任何量级）、相对降幅
below = H4[m200] < H0_ * (1 - 1e-12)
n_below = int(np.sum(below))
rel_min200 = minH200 / H0_
log("R4 H0=%.7f minH(t<=200)=%.7f ratio=%.8f @t=%.0f | maxH(t<=200)=%.7f @t=%.0f | frac_above_H0=%.3f n_below=%d | minH_all=%.7f@%.0f (ratio %.6f)"
    % (H0_, minH200, rel_min200, argmin200, maxH200, argmax200, frac_above, n_below, minH_all, argmin_all, minH_all / H0_))

# ================= R5 =================
def mono_fit(ts, Ms, t0, t1):
    """E1 式（exp86_analyze.py:17 mono_fit）：窗内最长单调降段（M>0.05*M[0] 护栏）ln 线拟 → k=-d(ln Ms)/dt。"""
    m = (ts >= t0) & (ts <= t1)
    t, M = ts[m], Ms[m]
    if len(t) < 8 or np.any(M <= 0):
        return float("nan"), 0
    i0 = bi = bj = 0
    j = 1
    while j < len(M):
        if M[j] < M[j - 1] and M[j] > 0.05 * M[0]:
            j += 1; continue
        if j - i0 > bj - bi:
            bi, bj = i0, j
        j += 1; i0 = j
    if len(M) - i0 > bj - bi:
        bi, bj = i0, len(M) - 1
    if bj - bi < 8:
        return float("nan"), 0
    pfit = np.polyfit(t[bi:bj], np.log(M[bi:bj]), 1)
    return -float(pfit[0]), bj - bi

kA, nA = mono_fit(t4, Ms4, 0.0, 400.0)
kB, nB = mono_fit(t4, Ms4, 800.0, 1200.0)
ratio = kB / kA if (kA == kA and kB == kB and kA > 0) else float("nan")
# 兜底口径：全窗 ln 端点斜率 & 全窗线拟（防 mono_fit 护栏吃掉窗）
def window_slope(ts, Ms, t0, t1):
    m = (ts >= t0) & (ts <= t1)
    t, M = ts[m], Ms[m]
    if len(t) < 8 or np.any(M <= 0):
        return float("nan"), 0
    pfit = np.polyfit(t, np.log(M), 1)
    return -float(pfit[0]), len(t)
kA2, nA2 = window_slope(t4, Ms4, 0.0, 400.0)
kB2, nB2 = window_slope(t4, Ms4, 800.0, 1200.0)
log("R5 c=0.3 T1200: E1式 mono_fit kA=%.5g (n=%d) kB=%.5g (n=%d) ratio=%.4g | 全窗线拟 kA=%.5g (n=%d) kB=%.5g (n=%d) ratio=%.4g"
    % (kA, nA, kB, nB, ratio, kA2, nA2, kB2, nB2, (kB2 / kA2) if kA2 == kA2 and kA2 > 0 else float('nan')))
log("R5 Ms/L2: start=%.4g @400=%.4g @800=%.4g end=%.4g" %
    (Ms4[0] / L_SYM**2, Ms4[np.argmin(np.abs(t4 - 400))] / L_SYM**2,
     Ms4[np.argmin(np.abs(t4 - 800))] / L_SYM**2, Ms4[-1] / L_SYM**2))

# ================= md（占位：正文由席上按 log 数字落） =================
with open(os.path.join(OUT, "r2345_results.json"), "w", encoding="utf-8") as f:
    import json
    json.dump(dict(
        r2=dict(points=r2, fit_pts=[(float(a), float(b), c, float(d), int(e)) for a, b, c, d, e in fit_pts],
                B=B_fit, c_starstar=c_starstar, R2=R2score, resid=[float(v) for v in resid],
                cmp=[[float(a), float(b), float(c)] for a, b, c in cmp_rows]),
        r3=r3rows,
        r4=dict(path=p4.replace("\\", "/"), H0=H0_, Tend=Tend4, minH200=minH200, argmin200=argmin200,
                maxH200=maxH200, argmax200=argmax200, rel_min200=rel_min200, frac_above=frac_above,
                n_below=n_below, minH_all=minH_all, argmin_all=argmin_all),
        r5=dict(path=p4.replace("\\", "/"), kA=kA, nA=nA, kB=kB, nB=nB, ratio=ratio,
                kA2=kA2, nA2=nA2, kB2=kB2, nB2=nB2),
    ), f, ensure_ascii=False, indent=1)
log("r2345_results.json written")

with open(os.path.join(OUT, "r2345_resample.log"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines) + "\n")
print("ALL DONE", flush=True)
