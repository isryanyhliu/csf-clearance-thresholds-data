#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_ibm.py — 合并 results_ibm_v3n*.csv → results_ibm.csv ＋ 汇总表 v3。

v3 判据（v2 教训：minH 量到 t=0 散粒底退化值，跨 c 同值不可用）：
  H_formed＝t∈[60,140] 中位；minH_late/t_eps 只量 t≥60。
输出 results_ibm.csv、summary_ibm.csv，stdout 打两线分离判定。
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["N0", "c", "seed", "T", "H0_shot", "H_formed", "minH_late",
        "minH_late_ratio", "t_eps05", "t_eps02", "t_eps01",
        "H_ded_max", "t_Hmax", "Ms_frac_end", "Ms_frac_min", "t_Ms_half",
        "Mtot_frac_end", "chi_end", "wall_s", "tag"]


def merge(pattern="results_ibm_v3n*.csv"):
    parts = [pd.read_csv(f) for f in
             sorted(glob.glob(os.path.join(HERE, pattern)))]
    if not parts:
        sys.exit("no parts")
    df = pd.concat(parts, ignore_index=True)[COLS]
    df = df.sort_values(["N0", "c", "seed"]).reset_index(drop=True)
    df.to_csv(os.path.join(HERE, "results_ibm.csv"), index=False)
    print(f"[merge] {len(df)} rows -> results_ibm.csv")
    return df


def summarize(df):
    pd.set_option("display.width", 220)

    def tmean(s):
        return float(np.mean(s[s > 0])) if (s > 0).any() else -1.0

    agg = df.groupby(["N0", "c"]).agg(
        n=("seed", "size"),
        Hf=("H_formed", "mean"),
        minHr=("minH_late_ratio", "mean"),
        minHr_sd=("minH_late_ratio", "std"),
        t05=("t_eps05", tmean), t02=("t_eps02", tmean),
        t01=("t_eps01", tmean),
        t05_sd=("t_eps05", lambda s: float(np.std(s[s > 0]))
                if (s > 0).sum() > 1 else 0.0),
        Hmax=("H_ded_max", "mean"),
        Ms_end=("Ms_frac_end", "mean"), Ms_end_sd=("Ms_frac_end", "std"),
        Ms_min=("Ms_frac_min", "mean"),
        Mtot_end=("Mtot_frac_end", "mean"),
        Mtot_lt5=("Mtot_frac_end", lambda s: float((s < 0.05).mean())),
        chi=("chi_end", "mean"), wall=("wall_s", "sum"),
    ).round(4)
    print(agg.to_string())

    z = df[df.c == 0]
    zi = z[(z.Ms_frac_min < 0.05) & (z.Ms_frac_end > 0.05)]
    print(f"\n[c0-线] c=0：Ms_min<0.05 者 {int((z.Ms_frac_min<0.05).sum())}/"
          f"{len(z)}；其中末段恢复(>0.05)＝振荡假灭绝 {len(zi)}；"
          f"真塌到末段<0.05 者 {int((z.Ms_frac_end<0.05).sum())}；"
          f"Mtot 全程守恒检查 min={z.Mtot_frac_end.min():.3f}")
    for N0 in sorted(df.N0.unique()):
        row = [f"N0={N0}"]
        for c in sorted(df.c.unique()):
            d = df[(df.N0 == N0) & (df.c == c)]
            row.append(
                f"c={c}: pat线t05={agg.loc[(N0,c),'t05']:.0f}"
                f"(n破{int((d.t_eps05>0).sum())}/{len(d)}) "
                f"灭线Mtot<5%={agg.loc[(N0,c),'Mtot_lt5']:.0%}")
        print("  | ".join(row))
    return agg


if __name__ == "__main__":
    df = merge()
    agg = summarize(df)
    agg.to_csv(os.path.join(HERE, "summary_ibm.csv"))
    print("[done] summary_ibm.csv")
