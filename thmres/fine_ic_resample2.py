# fine_ic_resample2.py — 补充两读数：①Sea256 H_c0.5 vs H_c0 差为负的确切区间；②sym128 main c=0 的 maxH（判 c=0.3 对 c=0 的逐点支配是否可经 H0 中继）
import numpy as np, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
CC = r"D:\AgentWork\20261203_paper博弈论\num\cyclic_control"
SW = r"D:\AgentWork\20261203_paper博弈论\num\sweep"

z0 = np.load(CC + r"\cc_cmax0_Sea256.npz"); z5 = np.load(CC + r"\cc_cmax0.5_Sea256.npz")
t0, H0v = z0["t"].astype(float), z0["H"].astype(float)
t5, H5 = z5["t"].astype(float), z5["H"].astype(float)
n = min(len(t0), len(t5)); dn = H5[:n] - H0v[:n]
neg = dn < 0
# 负差连续区间
idx = np.where(neg)[0]
runs = []
if len(idx):
    s = idx[0]; p = idx[0]
    for i in idx[1:]:
        if i == p + 1: p = i
        else: runs.append((s, p)); s = i; p = i
    runs.append((s, p))
print("Sea256 H0.5-H0 < 0 区间（t 网格 0.5 TU）:")
for a, b in runs:
    print(f"  t∈[{t0[a]:.1f},{t0[b]:.1f}]  最小差={dn[a:b+1].min():+.6f}@t={t0[a+int(np.argmin(dn[a:b+1]))]:.1f}")
print(f"  负差样本占比 {100*neg.mean():.2f}%；首次转正在 t={float(t0[int(np.argmax(dn>=0))]):.1f}")

zm = np.load(SW + r"\points\v2_c0p0_a0.98_D1.0_N128_main\run.npz")
tm, Hm = zm["t"].astype(float), zm["H"].astype(float)
i = int(np.argmax(Hm))
print(f"\nsym128 main c=0 (T=300): H0={Hm[0]:.7f} maxH={Hm[i]:.7f}@t={tm[i]:.0f} (max/H0={Hm[i]/Hm[0]:.6f}) minH={Hm.min():.7f}@t={tm[int(np.argmin(Hm))]:.0f}")
d = np.diff(Hm); print(f"  起始连续升段步数={sum(1 for x in __import__('itertools').takewhile(lambda x: x>=0, d))}  n_above_H0={int((Hm>Hm[0]).sum())}/{len(Hm)}")

# 同窗 [0,300] 支配：c=0.3 E3T1200 vs main c=0（对称 128 线，经 H0 中继判定）
zc = np.load(SW + r"\points\v2_c0p3_a0.98_D1.0_N128_E3T1200\run.npz")
tc, Hc = zc["t"].astype(float), zc["H"].astype(float)
H0s = Hm[0]
m3 = tc <= 300
print(f"\nsym c=0.3@E3T1200 在 t∈[0,300]: min H={Hc[m3].min():.7f} (H0={H0s:.7f}, min/H0={Hc[m3].min()/H0s:.4f})")
mm = tm <= 300
print(f"sym c=0@main 在 t∈[0,300]: max H={Hm[mm].max():.7f} (max/H0={Hm[mm].max()/H0s:.6f})")
print(f"=> 经 H0 中继，sym 线 c=0.3 对 c=0 同窗逐点支配: {(Hc[m3].min() >= H0s) and (Hm[mm].max() <= H0s)}")
