#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""switch_test.py — 成型图案上开控制：两线分离直测（工单③补充实验）

先 c=0 跑 T1=600 让图案成型，再开 c=CSW 跑 T2=600；同轨迹上分别量
  图案线 t_eps(ε)＝H_ded 首破 ε·H0_formed（持续 2 帧，ε∈{.05,.02,.01}）
  灭种线 t_Ms＝M_s/N0 首破 0.05（清除带真灭失）
输出 results_switch.csv（每 seed 一行）＋ npz 全轨迹（t/H_ded/Ms/Mtot）。
"""
from __future__ import annotations
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ibm_core import IBM  # noqa: E402
from run_ibm import DEF, cross_after as cross  # noqa: E402

T1, T2, REC, CSW = 600.0, 600.0, 5.0, 1.2
COLS = ["N0", "seed", "H0_formed", "t_eps05", "t_eps02", "t_eps01",
        "t_Ms", "Ms_end", "Mtot_end", "wall_s"]


def one(N0, seed, csw=CSW):
    kw = dict(DEF)
    sim = IBM(N0=N0, seed=seed, c_ctrl=0.0, **kw)
    ts, hd, ms, tot = [], [], [], []
    spr = int(REC / kw["dt"])

    def rec():
        _, h, bars = sim.observe()
        ts.append(sim.t)
        hd.append(float(h.max()))
        ms.append(bars[2] / N0)
        tot.append(bars.sum() / (3 * N0))

    import time
    t0 = time.time()
    n1, n2 = int(T1 / kw["dt"]), int(T2 / kw["dt"])
    for it in range(n1 + n2 + 1):
        if it % spr == 0:
            rec()
        if it == n1:
            sim.c = csw            # 控制接通
        if it < n1 + n2:
            sim.step()
    ts, hd, ms, tot = (np.array(ts), np.array(hd), np.array(ms),
                       np.array(tot))
    k0 = int(T1 / REC)
    H0f = float(np.mean(hd[k0 - 2:k0 + 1]))          # 接通瞬间 H_formed
    t2, h2, m2 = ts[k0:] - ts[k0], hd[k0:], ms[k0:]
    te = [cross(t2, h2, H0f, e) for e in (0.05, 0.02, 0.01)]
    below = np.nonzero(m2 < 0.05)[0]
    tm = float(t2[below[0]]) if len(below) else -1.0
    row = [N0, seed, H0f, te[0], te[1], te[2], tm,
           float(m2[-1]), float(tot[-1]), round(time.time() - t0, 1)]
    np.savez_compressed(os.path.join(HERE, f"switch_N{N0}_s{seed}.npz"),
                        ts=ts, H=hd, Ms=ms, Mtot=tot,
                        meta=json.dumps(dict(N0=N0, seed=seed, T1=T1,
                                             T2=T2, csw=csw, H0f=H0f)))
    return row


if __name__ == "__main__":
    N0s = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else
                            "1000").split(",")]
    seeds = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else
                              "1,2,3").split(",")]
    path = os.path.join(HERE, "results_switch.csv")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        for N0 in N0s:
            for s in seeds:
                r = one(N0, s)
                w.writerow(r)
                f.flush()
                print(dict(zip(COLS, r)), flush=True)
    print("[switch] done ->", path)
