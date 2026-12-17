# -*- coding: utf-8 -*-
"""rebuild_csv.py — results_v2.csv 整体修复（一次性）。
背景：驱动旧 26 列 schema 追加的 24 新行被 30 列表头读错位，逐行修补已失败两次。
本脚本：保留 csv 中完好、outdir 可核的前 23 行；其余（tag∈Dscale/E2*/E3*/long600
且缺号的）从 points/<dir>/run.npz 用 regen_v2.recompute（同公式、skip_render=True）
重建 30 列后按批次序追加。幂等：重跑时 keep 集按 (tag,c,D,L,T) 去重。"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from regen_v2 import recompute, NEW_COLS  # noqa: E402

CSV2 = os.path.join(HERE, "results_v2.csv")
TAGLT = {"Dscale": (128.0, 300.0), "E2L48": (48.0, 600.0),
         "E2L96": (96.0, 600.0), "E2L128": (128.0, 600.0),
         "E2L256": (256.0, 600.0), "E3T600": (128.0, 600.0),
         "E3T1200": (128.0, 1200.0), "long600": (128.0, 600.0)}
TAGORD = ["Dscale", "E2L48", "E2L96", "E2L128", "E2L256",
          "E3T600", "E3T1200", "long600"]
NEWTAGS = tuple(TAGLT)


def key(r):
    return (r["tag"], float(r["c_max"]), float(r["D"]), float(r["L"]),
            float(r["T_end"]))


with open(CSV2, encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f)]
keep, drop = [], []
for r in rows:
    od = (r.get("outdir") or "").strip()
    good = (r["tag"] not in NEWTAGS and od and "v2_" in od
            and os.path.exists(os.path.join(HERE, od.replace("\\", os.sep),
                                            "run.npz")))
    (keep if good else drop).append(r)
kept_keys = {key(r) for r in keep}
print("keep=%d drop=%d" % (len(keep), len(drop)))

# 需要重建的目录 = 全部新 tag 的 points 目录，减去 keep 里已有同键的
new_dirs = []
for name in sorted(os.listdir(os.path.join(HERE, "points"))):
    if not name.startswith("v2_"):
        continue
    tag = name.rsplit("_", 1)[-1]
    if tag not in TAGLT:
        continue
    cpart = name.split("_")[1]           # c0p5 / c1p0 ...
    c = float(cpart[1:].replace("p", "."))
    dpart = [p for p in name.split("_") if p.startswith("D")]
    D = float(dpart[0][1:].replace("p", ".")) if dpart else 1.0
    L, T = TAGLT[tag]
    if (tag, c, D, L, T) in kept_keys:
        continue
    Lh = "L%g" % L if L != 128.0 else ""
    row = dict(tag=tag, c_max=c, mode="const", alpha=0.98, D=D, N=16384,
               L=L, T_end=T, dt=0.05, c_dir="1,0", seed=1, J0="", H0="",
               outdir=os.path.join("points", name))
    new_dirs.append((TAGORD.index(tag), c, D, row))
new_dirs.sort()
print("rebuild=%d" % len(new_dirs))
rebuilt = recompute([r for _, _, _, r in new_dirs], skip_render=True)
assert all(r["outdir"] for r in rebuilt)
import numpy as np  # noqa: E402
for r in rebuilt:  # 驱动列（J0/H0/inb/maxN/wall）recompute 不算，从 npz 补
    z = np.load(os.path.join(HERE, r["outdir"].replace("\\", os.sep),
                             "run.npz"))
    r["J0"] = "%.6g" % float(z["J"][0])
    r["H0"] = "%.6g" % float(z["H"][0])
    r["inb_end"] = int(z["inb"][-1])
    r["maxN_dt"] = "%.3g" % float(z["maxN_dt"])
    r["wall_s"] = "%.0f" % float(z["wall"])
out = keep + rebuilt
with open(CSV2, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=NEW_COLS)
    w.writeheader()
    w.writerows(out)
print("total_rows=%d" % len(out))
for r in rebuilt:
    print(" %s c=%s D=%g ratio=%s eps05=%s Ms=%s ext=%s eta=%s" % (
        r["tag"], r["c_max"], r["D"], r["minH_ratio"], r["t_eps05"],
        r["Ms_final"], r["Ms_extinct"], r["eta_est"]))
