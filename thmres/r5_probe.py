# -*- coding: utf-8 -*-
"""r5_probe.py — c=0.3 T1200 的 M_s/H 轨迹形状细看（R5 mono_fit 失败原因取证）。"""
import numpy as np
p = r"D:\AgentWork\20261203_paper博弈论\num\sweep\points\v2_c0p3_a0.98_D1.0_N128_E3T1200\run.npz"
z = np.load(p)
t = z["t"].astype(float); H = z["H"].astype(float); Ms = z["Ms" if "Ms" in z else "M_s"].astype(float)
L2 = 128.0 ** 2
print("len(t)=%d t[0]=%g t[-1]=%g dt_uniq=%s" % (len(t), t[0], t[-1], np.unique(np.round(np.diff(t), 9))))
ms2 = Ms / L2
print("Ms/L2 first10:", np.round(ms2[:10], 6))
for q in range(0, 1200, 100):
    i = np.argmin(np.abs(t - q))
    print("t~%4d Ms/L2=%.5f H=%.5f" % (t[i], ms2[i], H[i]))
ipk = int(np.argmax(ms2)); print("Ms peak: t=%g Ms/L2=%.6f" % (t[ipk], ms2[ipk]))
imin = int(np.argmin(ms2)); print("Ms min:  t=%g Ms/L2=%.6f" % (t[imin], ms2[imin]))
print("H tail:", [(float(t[i]), float(H[i])) for i in (-3, -2, -1)])
ihp = int(np.argmax(H)); print("H peak: t=%g H=%.6f ; H(t=200)=%.6f H(t=400)=%.6f" %
      (t[ihp], H[ihp], H[np.argmin(abs(t - 200))], H[np.argmin(abs(t - 400))]))
# 最长连续下降段（无护栏）与窗内分布
def longest_dec(t, M, lo, hi):
    m = (t >= lo) & (t <= hi); tt, mm = t[m], M[m]
    i0 = bi = bj = 0
    for j in range(1, len(mm)):
        if mm[j] < mm[j - 1]:
            continue
        if j - i0 > bj - bi: bi, bj = i0, j
        i0 = j
    if len(mm) - i0 > bj - bi: bi, bj = i0, len(mm) - 1
    return tt[bi], tt[bj], bj - bi
for lo, hi in [(0, 400), (400, 800), (800, 1199)]:
    a, b, n = longest_dec(t, Ms, lo, hi)
    print("longest-dec window[%d,%d]: t %g->%g npts=%d" % (lo, hi, a, b, n))
    if n >= 4:
        m = (t >= lo) & (t <= hi); tt, mm = t[m], Ms[m]
        sel = (tt >= a) & (tt <= b)
        pk = np.polyfit(tt[sel], np.log(mm[sel]), 1)
        print("   k=-slope=%.6g" % (-pk[0]))
# 升/降比例
d = np.diff(Ms)
print("d(Ms)>0 frac overall=%.3f ; [0,400]: %.3f ; [400,800]: %.3f ; [800,1199]: %.3f" %
      ((d > 0).mean(), (d[(t[:-1] >= 0) & (t[:-1] < 400)] > 0).mean(),
       (d[(t[:-1] >= 400) & (t[:-1] < 800)] > 0).mean(),
       (d[(t[:-1] >= 800)] > 0).mean()))
# 端点斜率与 ln 线拟（全窗）供报
for lo, hi in [(0, 400), (800, 1199)]:
    m = (t >= lo) & (t <= hi); tt, mm = t[m], Ms[m]
    pk = np.polyfit(tt, np.log(mm), 1)
    e0 = (np.log(mm[-1]) - np.log(mm[0])) / (tt[-1] - tt[0])
    print("window[%d,%d]: linfit k=%.6g endpoint k=%.6g Ms start/end=%.5g/%.5g" % (lo, hi, -pk[0], -e0, mm[0], mm[-1]))
