# -*- coding: utf-8 -*-
"""fix_csv_schema.py — 修 results_v2.csv 中被 30 列表头读错的旧 26 列行。
识别：outdir(第30列) 为空 = 旧行。映射：old[0..13]→new[0..13]；
old[14]=t_minH→new[15]；old[15..25](conv..outdir)→new[19..29]；
new[14]=minH_ratio、new[16..18]=t_eps*01 留空（regen 重算）。幂等。"""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results_v2.csv")
with open(P, encoding="utf-8") as f:
    rd = csv.reader(f)
    HDR = next(rd)
    rows = [list(r) for r in rd]
assert HDR[-1] == "outdir" and len(HDR) == 30, HDR
fixed = 0
for i, r in enumerate(rows):
    while len(r) < 26:
        r.append("")
    if "points" in r[25] and len(r) == 26:          # 旧 26 列行
        assert "v2_" in r[25], r
        new = r[:14] + ["", r[14], "", "", ""] + r[15:26]
        assert len(new) == 30
        rows[i] = new
        fixed += 1
    elif len(r) >= 30 and r[29]:
        rows[i] = r[:30]                             # 已好的行原样
    else:
        raise SystemExit("unexpected row %d: %r" % (i + 2, r))
with open(P, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(HDR)
    w.writerows(rows)
print("rows=%d fixed=%d" % (len(rows), fixed))
