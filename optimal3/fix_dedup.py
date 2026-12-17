#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fix_dedup.py — 双写事故善后：results_p3.csv 去重（同 tag 留一条，先校验该行与
points/p_<tag>.npz 的 minH/M_s 末值一致；npz 损坏或不一致的行两条都丢＝删行重跑）。
就地原地重写 csv（先备份 results_p3_dedupbak.csv）。"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "results_p3.csv")
BAK = os.path.join(HERE, "results_p3_dedupbak.csv")


def close(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    fields = list(rows[0].keys())
    tags = sorted({r["tag"] for r in rows})
    keep, drop = [], []
    for tag in tags:
        same = [r for r in rows if r["tag"] == tag]
        good = []
        for r in same:
            fp = os.path.join(HERE, "points", "p_%s.npz" % tag)
            try:
                z = np.load(fp)
                ok = (close(r["minH"], float(z["H"].min()))
                      and close(r["Ms_final_L2"], float(z["M_s"][-1]) / (128.0 * 128.0)))
            except Exception as e:
                print("BAD npz %s: %r" % (tag, e))
                ok = False
            (good if ok else drop).append(r)
        if good:
            keep.append(good[0])
            if len(good) > 1:
                print("dedupe %s: kept 1 of %d good" % (tag, len(good)))
        else:
            print("DROP %s entirely (%d bad rows) -> will rerun" % (tag, len(same)))
            # 坏 npz 一并删掉，重跑覆盖
            fp = os.path.join(HERE, "points", "p_%s.npz" % tag)
            if os.path.exists(fp):
                try:
                    np.load(fp)
                except Exception:
                    os.remove(fp)
                    print("  removed corrupt %s" % fp)
    import shutil
    shutil.copyfile(CSV, BAK)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in keep:
            w.writerow(r)
    print("kept %d tags: %s" % (len(keep), ",".join(r["tag"] for r in keep)))


if __name__ == "__main__":
    main()
