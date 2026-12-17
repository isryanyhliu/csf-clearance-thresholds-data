#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""runner_detached.py — 脱离宿主的扫参 runner（由 hr.vbs 无窗包装起）。

以子进程跑 sweep_driver.py 主扫（每点即时 append results.csv + 末态 png，
数据增量落盘），结束后（无论成败）写 DONE.txt：时间戳+行数+退出码。
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
GRID = "0,0.25,0.5,1,1.5,2,3,4,6,8"

def n_rows(p):
    if not os.path.exists(p):
        return -1
    with open(p, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1

def main():
    argv = sys.argv[1:] or ["--cmax", GRID, "--n", "128", "--l", "128",
                            "--tend", "200", "--tmo", "900"]
    t0 = time.time()
    try:
        rc = subprocess.call([PY, os.path.join(HERE, "sweep_driver.py")] + argv)
    except Exception as e:  # noqa: BLE001
        rc = -99
        print("runner EXC", repr(e), flush=True)
    rows = n_rows(os.path.join(HERE, "results.csv"))
    with open(os.path.join(HERE, "DONE.txt"), "w", encoding="utf-8") as f:
        f.write("done_at=%s\nrows=%d\nrc=%d\nwall_s=%.0f\nargv=%s\n" % (
            time.strftime("%Y-%m-%dT%H:%M:%S%z"), rows, rc,
            time.time() - t0, " ".join(argv)))
    print("runner done rc=%s rows=%s" % (rc, rows), flush=True)

if __name__ == "__main__":
    main()
