# -*- coding: utf-8 -*-
"""exp86_diag.py — 理论席 §8.6 工单④⑤：弱控续命两窗时序 / 波速 v_meas / 壁质量分数 A_m。
落 exp86/。跑法：python -X utf8 exp86_diag.py（wscript 无窗后台）。
点：(c=0.5,T=600) 双窗+A_m；(c=2,T=600) A_m；(c=0,T=600) v_meas+周期。
前沿锁定窗（m1 关注）：|∇u_r|+|∇u_p| 上分位 10% 像素（每帧现算，窗跟前沿走）；
体相背景窗：梯度下分位 50%。各窗算 std(u_s)、mean(u_s)。
A_m：距边界带宽 L/8 内 ∫u_s / ∫u_s 全域。v_meas：环带角剖面对参考帧角度互相关 →
角速度 Ω，v=Ω·r（取 r∈{L/8..3L/8} 中位）。波周期：M_r(t) 去趋势 FFT 主峰。
"""
import os, sys, time, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))  # num/ 里有 rps_control.py
import rps_control as RC  # noqa: E402

OUT = HERE
ALPHA, D0, N, L, DT = 0.98, 1.0, 128, 128.0, 0.05
REC = 20


def log(m):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), m)
    print(line, flush=True)
    with open(os.path.join(OUT, "diag.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def band_mask(N, L, width_frac=0.125):
    """距任一边界 < L*width_frac 的壁带。"""
    w = int(round(N * width_frac))
    m = np.zeros((N, N), bool)
    m[:w, :] = m[-w:, :] = m[:, :w] = m[:, -w:] = True
    return m


def run_diag(c, tend, tag, want_windows=True, want_v=False):
    d = os.path.join(OUT, "diag_" + tag)
    os.makedirs(d, exist_ok=True)
    npz = os.path.join(d, "diag.npz")
    if os.path.exists(npz):
        return dict(np.load(npz, allow_pickle=True))
    sv = RC.RPSSolver(N, L, ALPHA, D0, DT, 0.06, 1.0)
    u0 = RC.ic_spiral_pair(N, L, alpha=ALPHA, nspir=2, seed=1, ramp=0.18)
    ctrl = RC.control_fn("const", c, (1.0, 0.0))
    uh = sv._to_spec(u0, N)
    u = u0.copy()
    t = 0.0
    nsteps = int(round(tend / DT))
    bm = band_mask(N, L)
    h = L / N
    rows = []   # t, Ms, H, std_s_front, std_s_bulk, mean_s_front, mean_s_bulk, Am, cx, cy, Mr
    vrot_rows = []
    t0 = time.time()
    ang = np.linspace(0, 2 * math.pi, 512, endpoint=False)
    rr = [L / 8, L / 4, 3 * L / 8]
    ref_profile = None
    for k in range(nsteps + 1):
        if k % REC == 0:
            m = sv.metrics(u)
            ms = float(m["M"][2])
            Am = float(u[2][bm].sum() / max(u[2].sum(), 1e-30))
            stdf = stdb = mf = mb = float("nan")
            if want_windows:
                gx, gy = np.gradient(u[0], h, edge_order=2)
                gxp, gyp = np.gradient(u[1], h, edge_order=2)
                gm = np.abs(gx) + np.abs(gy) + np.abs(gxp) + np.abs(gyp)
                lo, hi = np.quantile(gm, [0.5, 0.9])
                front = gm >= hi
                bulk = gm <= lo
                if front.sum() > 8:
                    stdf = float(np.std(u[2][front]))
                    mf = float(u[2][front].mean())
                if bulk.sum() > 8:
                    stdb = float(np.std(u[2][bulk]))
                    mb = float(u[2][bulk].mean())
            rows.append((t, ms, float(np.max([u[i].std() for i in range(3)])),
                         stdf, stdb, mf, mb, Am, m["cx"], m["cy"],
                         float(m["M"][0])))
            if want_v:
                # 环带角剖面（极坐标采样，域心）
                prof = []
                for r0 in rr:
                    xs = L / 2 + r0 * np.cos(ang)
                    ys = L / 2 + r0 * np.sin(ang)
                    ii = (ys / h).astype(int) % N
                    jj = (xs / h).astype(int) % N
                    prof.append(u[2][ii, jj])
                prof = np.array(prof)
                if ref_profile is None:
                    ref_t = t
                    ref_profile = prof
                vrot_rows.append((t, prof))
            if k == nsteps:
                break
        uh, u = sv.step(uh, u, t, ctrl)
        t += DT
    arr = np.array(rows)
    out = dict(t=arr[:, 0], Ms=arr[:, 1], H=arr[:, 2], std_front=arr[:, 3],
               std_bulk=arr[:, 4], mean_front=arr[:, 5], mean_bulk=arr[:, 6],
               Am=arr[:, 7], cx=arr[:, 8], cy=arr[:, 9], Mr=arr[:, 10],
               wall=time.time() - t0, c=c, tend=tend)
    if want_v:
        out["vprof"] = np.array([p for _, p in vrot_rows])  # (nt,3,512)
        out["vt"] = np.array([tt for tt, _ in vrot_rows])
    np.savez_compressed(npz, **out)
    log("diag %s done wall=%.0fs" % (tag, out["wall"]))
    return out


def angular_velocity(z):
    """各半径环带：剖面 vs 参考帧角度互相关求峰移 → dΩ/dt → v=r·Ω；取中位。"""
    vt, prof = np.asarray(z["vt"], float), np.asarray(z["vprof"], float)
    rr = np.array([L / 8, L / 4, 3 * L / 8])
    vs = []
    for ir in range(prof.shape[1]):
        P = prof[:, ir, :]
        P = P - P.mean(axis=1, keepdims=True)
        F = np.fft.rfft(P, axis=1)
        ref = F[0]
        for i in range(1, len(vt)):
            cc = np.fft.irfft(np.conj(F[i]) * ref, n=P.shape[1])
            sh = int(np.argmax(cc))
            if sh > P.shape[1] // 2:
                sh -= P.shape[1]
            dth = 2.0 * math.pi * sh / P.shape[1]
            if abs(dth) > math.pi / 4:      # 去卷绕：单步转角限幅
                continue
            dtt = vt[i] - vt[0]             # 相对参考帧的总时间
            if dtt <= 0:
                continue
            vs.append(abs(dth) / dtt * rr[ir])
    return float(np.median(vs)) if vs else float("nan")


def main():
    z05 = run_diag(0.5, 600.0, "c0p5_T600", want_windows=True)
    z2 = run_diag(2.0, 600.0, "c2_T600", want_windows=False)
    z0 = run_diag(0.0, 600.0, "c0_T600", want_windows=False, want_v=True)

    # ——图 1：双窗时序（c=0.5）——
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), dpi=130)
    ax = axes[0]
    ax.plot(z05["t"], z05["std_front"], "-", lw=1.1, label="front window (top-10% grad)")
    ax.plot(z05["t"], z05["std_bulk"], "--", lw=1.1, label="bulk window (bottom-50%)")
    ax.axhline(0.05 * z05["std_bulk"][0], color="grey", lw=0.6, ls=":")
    ax.set_xlabel("t"); ax.set_ylabel(r"std($u_s$) per window")
    ax.set_title("c=0.5, T=600 (a)"); ax.legend(fontsize=6.5, loc="best")
    ax = axes[1]
    ax.plot(z05["t"], z05["Am"], "-", lw=1.1, color="tab:green", label="c=0.5")
    ax.plot(z2["t"], z2["Am"], "--", lw=1.1, color="tab:red", label="c=2")
    ax.set_xlabel("t"); ax.set_ylabel(r"$A_m$  (band L/8 mass frac.)")
    ax.set_title("(b) wall mass fraction"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "twowindow_Am.png"))
    plt.close(fig)

    # ——图 2：M_r 周期（c=0）——
    sig = np.asarray(z0["Mr"], float)
    dt = float(z0["t"][1] - z0["t"][0])
    w = np.hanning(len(sig))
    S = np.abs(np.fft.rfft((sig - sig.mean()) * w))
    fq = np.fft.rfftfreq(len(sig), dt)
    k0 = 1
    pk = int(np.argmax(S[k0:])) + k0
    period = 1.0 / fq[pk] if fq[pk] > 0 else float("nan")
    v = angular_velocity(z0)
    with open(os.path.join(OUT, "v_period.txt"), "w", encoding="utf-8") as f:
        f.write("v_meas(c=0,T600,环带角速度中位)=%.4f\nwave_period(H场FFT主峰)=%.1f TU\n"
                % (v, period))
    log("v_meas=%.4f period=%.1f" % (v, period))

    # ——CSV 汇总——
    import csv
    with open(os.path.join(OUT, "diag_series.csv"), "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["case", "t", "Ms", "H", "std_front", "std_bulk",
                       "mean_front", "mean_bulk", "Am"])
        for name, z in (("c0.5", z05), ("c2", z2), ("c0", z0)):
            for i in range(len(z["t"])):
                wcsv.writerow([name] + ["%.6g" % z[k][i] for k in
                            ("t", "Ms", "H", "std_front", "std_bulk",
                             "mean_front", "mean_bulk", "Am")])
    log("ALL DIAG DONE")


if __name__ == "__main__":
    main()
