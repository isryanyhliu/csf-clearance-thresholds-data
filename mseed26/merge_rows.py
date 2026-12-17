# -*- coding: utf-8 -*-
# merge_rows.py — 汇总 rows/*.csv（16 个新 seed run）＋盘上 Sea256 原认证行
# （num/cyclic_control/cc_cmax*_Sea256.npz，noise=0 确定性 IC，seed 记 0=原始）
# → mseed_results.csv（一行一 run）＋逐点跨 seed 散布块打进 mseed_summary_data.txt。
# 原行只读盘上 npz，不重跑；mono_fit 同法三窗。
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CC = os.path.join(os.path.dirname(HERE), "cyclic_control")
sys_path = os.path.dirname(HERE)
import sys
sys.path.insert(0, HERE)
from mseed26_driver import mono_fit, tail_slope  # noqa: E402  同法拟合

COLS = ["point", "c_max", "seed", "noise", "H0", "minH", "thr", "t_cross",
        "threaded", "Ms_over_L2", "species_cleared", "cleared",
        "k_eff_short", "k_eff_mid", "k_eff_long",
        "npts_short", "npts_mid", "npts_long", "ratio_mid_over_short",
        "tail_slope", "maxN_dt", "wall_s", "source"]
ORIG = {"c0": ("sea256_c0", 0.0, "cc_cmax0_Sea256.npz"),
        "c0p5": ("sea256_c0p5", 0.5, "cc_cmax0.5_Sea256.npz"),
        "c1": ("sea256_c1", 1.0, "cc_cmax1_Sea256.npz"),
        "c2": ("sea256_c2", 2.0, "cc_cmax2_Sea256.npz")}
L2 = 256.0 ** 2


def fmt(x, n=6):
    return "nan" if (isinstance(x, float) and x != x) else (
        "%.*g" % (n, x) if isinstance(x, float) else str(x))


def orig_rows():
    rows = []
    for tag, (point, cmax, fn) in ORIG.items():
        z = np.load(os.path.join(CC, fn))
        t, H, Ms = z["t"], z["H"], z["Ms"]
        H0, minH = float(H[0]), float(H.min())
        thr = max(0.02, 0.05 * H0)
        below = np.where(H <= thr)[0]
        t_cross = float(t[below[0]]) if len(below) else ""
        threaded = 1 if len(below) else 0
        Ms_end = float(Ms[-1]) / L2
        ks, ns = mono_fit(t, Ms, 0.0, 300.0)
        km, nm = mono_fit(t, Ms, 300.0, 600.0)
        kl, nl = mono_fit(t, Ms, 0.0, 600.0)
        ratio = (km / ks) if (ks == ks and ks and km == km) else float("nan")
        sp = 1 if Ms_end <= 0.01 else 0
        rows.append(dict(point=point, c_max=cmax, seed=0, noise=0.0,
                         H0=fmt(H0), minH=fmt(minH), thr=fmt(thr),
                         t_cross=t_cross, threaded=threaded,
                         Ms_over_L2=fmt(Ms_end, 5), species_cleared=sp,
                         cleared=threaded * sp,
                         k_eff_short=fmt(ks), k_eff_mid=fmt(km),
                         k_eff_long=fmt(kl), npts_short=ns, npts_mid=nm,
                         npts_long=nl, ratio_mid_over_short=fmt(ratio, 4),
                         tail_slope=fmt(tail_slope(t, H), 4),
                         maxN_dt="", wall_s="",
                         source="Sea256-original(noise0)"))
    return rows


def main():
    rows = orig_rows()
    for fp in sorted(glob.glob(os.path.join(HERE, "rows", "*.csv"))):
        with open(fp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r = dict(r)
                th = int(r["threaded"])
                sp = int(r["species_cleared"])
                r["cleared"] = th * sp
                r["source"] = "mseed26"
                rows.append(r)
    rows.sort(key=lambda r: (r["point"], int(r["seed"])))
    out = os.path.join(HERE, "mseed_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} n={len(rows)}", flush=True)
    # 散布块（只算新 seed 1..4；原行单列）
    lines = ["point,c_metric,min,median,max,n"]
    for point in ("sea256_c0", "sea256_c0p5", "sea256_c1", "sea256_c2"):
        sub = [r for r in rows if r["point"] == point and r["source"] == "mseed26"]
        for metric in ("k_eff_short", "k_eff_mid", "k_eff_long",
                       "ratio_mid_over_short", "Ms_over_L2", "minH"):
            vals = []
            for r in sub:
                try:
                    v = float(r[metric])
                except ValueError:
                    continue
                if v == v:
                    vals.append(v)
            if not vals:
                lines.append(f"{point},{metric},nan,nan,nan,0")
                continue
            vals.sort()
            n = len(vals)
            med = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
            lines.append("%s,%s,%.6g,%.6g,%.6g,%d"
                         % (point, metric, vals[0], med, vals[-1], n))
        thr = sum(int(r["threaded"]) for r in sub)
        spc = sum(int(r["species_cleared"]) for r in sub)
        lines.append(f"{point},threaded_of_new_seeds,{thr},,{len(sub)},")
        lines.append(f"{point},species_cleared_of_new_seeds,{spc},,{len(sub)},")
    with open(os.path.join(HERE, "mseed_summary_data.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("spread block written", flush=True)


if __name__ == "__main__":
    main()
