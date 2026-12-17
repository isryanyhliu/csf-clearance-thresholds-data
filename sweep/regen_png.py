# -*- coding: utf-8 -*-
"""regen_png.py — 补真末态图（绕开求解器 save_snaps 截断缺陷，不动其文件）。

上报缺陷（不修）：rps_control.run() 中 snap_int = max(round(nsteps/(save_snaps-1)
/rec_every)*rec_rec, rec) —— nsteps/(间隔) <0.5 时 round→0 → snap_int=record_every，
配合 if len(snaps)<save_snaps 先截 → CLI --save-snaps 4 实存 1 帧且 t=0；驱动拿它
当末态渲图，final.png 全是初态（见各 points/*/final.png 均 t=0.0）。CLI --png 分支
有 snaps_want=max(save,4) 兜底，本脚本借道 --png 重跑同参数点拿 <out>_snap.png。

重跑为确定性 IC（seed=1 同参数），与已存 run.npz 的 minJ 比对（偏差>1e-6 报
MISMATCH），复制为 final_state.png（4 帧 t≈0..T）。L 统一 128（csv 无 L 列，
本席全部点 L=128，主扫/加密 N=128，复核 N=256）。
"""
import csv
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.join(os.path.dirname(HERE), "rps_control.py")
PY = sys.executable


def regen(row):
    d = os.path.join(HERE, row["outdir"])
    key = "regen"
    n_side = row["outdir"].split("_N")[-1].split("_")[0]  # 目录名 N128/N256
    cmd = [PY, MODULE, "--mode", row["mode"], "--c-max", row["c_max"],
           "--c-dir", row["c_dir"], "--alpha", row["alpha"], "--D", row["D"],
           "--N", n_side, "--L", "128", "--dt", row["dt"],
           "--T-end", row["T_end"], "--ic", "spiral", "--nspir", "2",
           "--ramp", "0.18", "--seed", row["seed"],
           "--record-every", "20", "--png", "--quiet",
           "--out", os.path.join(d, key)]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env,
                           timeout=2000)
    except subprocess.TimeoutExpired:
        return "FAIL timeout"
    if r.returncode != 0 or not os.path.exists(os.path.join(d, key + ".npz")):
        return "FAIL rc=%s %s" % (r.returncode, (r.stderr or "")[-300:])
    z = np.load(os.path.join(d, key + ".npz"))
    minJ_new = float(np.min(z["J"]))
    minJ_old = float(row["minJ"])
    dev = abs(minJ_new - minJ_old) / max(minJ_old, 1e-12)
    snap = os.path.join(d, key + "_snap.png")
    if os.path.exists(snap):
        shutil.copyfile(snap, os.path.join(d, "final_state.png"))
    return "minJ %.6f vs %.6f dev=%.2e %s" % (
        minJ_new, minJ_old, dev, "OK" if dev < 1e-6 else "MISMATCH!")


def main():
    with open(os.path.join(HERE, "results.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    todo = [r for r in rows
            if not os.path.exists(os.path.join(HERE, r["outdir"], "final_state.png"))]
    print("to regen: %d" % len(todo), flush=True)
    bad = []
    for row in todo:
        msg = regen(row)
        print(row["outdir"], msg, flush=True)
        if "FAIL" in msg or "MISMATCH" in msg:
            bad.append((row["outdir"], msg))
    print("done, bad=%d" % len(bad), flush=True)
    with open(os.path.join(HERE, "regen_report.txt"), "a", encoding="utf-8") as f:
        f.write("regen pass %s bad=%d\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), len(bad)))
        for b in bad:
            f.write("BAD %s %s\n" % b)


if __name__ == "__main__":
    main()
