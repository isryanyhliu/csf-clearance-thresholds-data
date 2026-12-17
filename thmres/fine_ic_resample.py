# fine_ic_resample.py — 丙弱形式盘点：cyclic128 Fine/Base 批 + Sea256/A98sym c=0vs0.5 的 H(t) 形状重采样
# 纯盘上 npz 重读，零新跑。键名注意：cyclic_control npz 质量键为 Ms（sweep 批为 M_s），本批只用 t,H。
# 目的：①查 c=0 基线与 Fine 各控点是否存在 R4 同型"IC 上升段遮蔽"；②同 t 逐点比较 H_c(t) vs H_0(t)（轨迹支配判据）。
import numpy as np, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = r"D:\AgentWork\20261203_paper博弈论\num\cyclic_control"

def seg_stats(t, H, name):
    H0 = H[0]
    i_min = int(np.argmin(H)); i_max = int(np.argmax(H))
    n_below = int((H < H0).sum()); n_tot = len(H)
    # 早期窗（前 200 TU 或前 20%）
    w = min(200, int(0.2*n_tot))
    Hw = H[:w]; tw = t[:w]
    early_rise = float(Hw.max()) > H0 * 1.0001
    peak_t_early = float(tw[int(np.argmax(Hw))])
    # 单调性分段（全局）
    d = np.diff(H)
    i_up = 0
    while i_up < len(d) and d[i_up] >= 0: i_up += 1   # 起始连续升段长度
    # 末端斜率（尾 20% 线性拟）
    k = max(10, n_tot//5)
    p = np.polyfit(t[-k:], H[-k:], 1)
    cross02 = None
    idx = np.where(H <= 0.02)[0]
    if len(idx): cross02 = float(t[idx[0]])
    print(f"[{name}] T={t[-1]:.0f} n={n_tot} H0={H0:.6f}")
    print(f"  minH={H[i_min]:.6f}@t={t[i_min]:.0f}  maxH={H[i_max]:.6f}@t={t[i_max]:.0f} (max/H0={H[i_max]/H0:.3f})")
    print(f"  n_below_H0={n_below}/{n_tot} ({100*n_below/n_tot:.1f}%)  起始连续升段={i_up}步(至t={t[min(i_up,n_tot-1)]:.0f})")
    print(f"  前窗[{t[0]:.0f},{tw[-1]:.0f}] max={Hw.max():.6f}@{peak_t_early:.0f} 早期上升段存在={early_rise}")
    print(f"  H(T)={H[-1]:.6f} 尾20%斜率={p[0]:+.3e} 穿0.02线={'无' if cross02 is None else f'{cross02:.1f}'}")
    return H0

def dominance(t0, H0v, tc, Hc, name):
    n = min(len(t0), len(tc))
    dn = Hc[:n] - H0v[:n]
    frac_ge = float((dn >= 0).sum())/n
    print(f"[{name}] 逐点支配 H_c vs H_0：frac(H_c>=H_0)={100*frac_ge:.2f}%  min差={dn.min():+.6f}@t={t0[int(np.argmin(dn))]:.0f}  max差={dn.max():+.6f}@t={t0[int(np.argmax(dn))]:.0f}")

files = {
    "Base_c0":     "cc_cmax0.npz",
    "Fine_c0.1":   "cc_cmax0.1_Fine.npz",
    "Fine_c0.25":  "cc_cmax0.25_Fine.npz",
    "Fine_c0.5":   "cc_cmax0.5_Fine.npz",
    "Fine_c0.75":  "cc_cmax0.75_Fine.npz",
    "Sea256_c0":   "cc_cmax0_Sea256.npz",
    "Sea256_c0.5": "cc_cmax0.5_Sea256.npz",
    "A98sym_c0":   "cc_cmax0_A98sym.npz",
    "A98sym_c0.5": "cc_cmax0.5_A98sym.npz",
}
data = {}
for k, f in files.items():
    p = os.path.join(ROOT, f)
    z = np.load(p)
    if k == "Base_c0":
        print("键名实报（cyclic_control 批）:", list(z.keys()))
    t = np.asarray(z["t"], float); H = np.asarray(z["H"], float)
    data[k] = (t, H)
    seg_stats(t, H, k)
    print()

print("=== 同 t 轨迹支配（丙弱形式核心判据：控制是否把 H 整体抬高/推迟下行） ===")
for ctrl, base, nm in [("Fine_c0.1","Base_c0","Fine0.1 vs c0"),
                       ("Fine_c0.25","Base_c0","Fine0.25 vs c0"),
                       ("Fine_c0.5","Base_c0","Fine0.5 vs c0"),
                       ("Fine_c0.75","Base_c0","Fine0.75 vs c0"),
                       ("Sea256_c0.5","Sea256_c0","Sea256 0.5 vs c0"),
                       ("A98sym_c0.5","A98sym_c0","A98sym 0.5 vs c0")]:
    t0, H0v = data[base]; tc, Hc = data[ctrl]
    dominance(t0, H0v, tc, Hc, nm)
