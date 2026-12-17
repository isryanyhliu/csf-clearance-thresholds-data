#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_p3.py — 读 results_p3.csv：等能耗对照 + 前沿形状判定 → PARETO.md（单文件原地更新）。

等能耗对照口径（工单）：E* = 恒定 c=1.5 至其主档 T_reach(0.02·H0) 的能耗 E02；
在各族点里找 |E02-E*|/E* <= 0.35 或 E05 可比者，比 T_reach——"同样能量谁更快"。
同时给 E_full 备列。前沿形状：const 族 T_reach(0.02) vs E 是否凸/饱和。
模板一律用 @占位@+replace，不用 % 格式化（正文含全角百分号会炸）。
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "results_p3.csv")
MD = os.path.join(HERE, "PARETO.md")


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    by = {r["tag"]: r for r in rows}

    # ---- 等能耗对照 ----
    ref = by.get("const_1.5")
    lines = []
    if ref and f(ref["E02"]):
        Estar = f(ref["E02"])
        Tstar = f(ref["t_reach02"])
        lines.append("E*（const c=1.5 主档 E02）= " + "%.1f，T_reach*=%.1f" % (Estar, Tstar))
        refs = {"0.02": (f(ref["E02"]), f(ref["t_reach02"])),
                "0.05": (f(ref["E05"]), f(ref["t_reach05"]))}
        cands = []
        for r in rows:
            for ekey, tkey, eps in (("E02", "t_reach02", "0.02"),
                                    ("E05", "t_reach05", "0.05")):
                e, t = f(r[ekey]), f(r[tkey])
                Ee, Te = refs[eps]
                if e is None or t is None or Ee is None or Te is None or r["tag"] == "const_1.5":
                    continue
                if abs(e - Ee) / Ee <= 0.35:
                    cands.append((abs(e - Ee) / Ee, r["tag"], r["family"], e, t, eps, Te))
        cands.sort()
        for d, tag, fam, e, t, eps, Te in cands:
            verdict = "更快" if t < Te else "更慢（打平）" if abs(t - Te) < 1 else "更慢"
            lines.append("- %s (%s) E=%.1f vs E*(ε=%s)=%.1f（Δ%+.1f%%）→ T=%.1f vs %.1f：%s (%+.1f)"
                         % (tag, fam, e, eps, Te * 0 + (refs[eps][0]),
                            100 * (e - refs[eps][0]) / refs[eps][0],
                            t, Te, verdict, t - Te))
        # 高速角落：同时间地板下的能量比（vs const 同 T 档）
        for tag in ("square_3_Tp100", "square_3_Tp200"):
            r = by.get(tag)
            c3 = by.get("const_3")
            if r and c3 and f(r["E02"]) and f(c3["E02"]):
                lines.append("- 高速角落：%s E02=%.1f 打到 T=%.1f ≈ const_3 的 T=%.1f，"
                             "能量仅其 %.0f%%" % (tag, f(r["E02"]), f(r["t_reach02"]),
                                                  f(c3["t_reach02"]),
                                                  100 * f(r["E02"]) / f(c3["E02"])))

    # ---- 前沿形状（const 族）----
    const = [r for r in rows if r["family"] == "const" and f(r["E02"]) and f(r["t_reach02"])]
    const.sort(key=lambda r: f(r["E02"]))
    shape = []
    for r in const:
        shape.append("c=%s: E02=%.1f T02=%.1f" % (r["c_pk"], f(r["E02"]), f(r["t_reach02"])))
    if len(const) >= 2:
        lo, hi = const[0], const[-1]
        dT = f(lo["t_reach02"]) - f(hi["t_reach02"])
        dE = f(hi["E02"]) / max(f(lo["E02"]), 1e-12)
        shape.append("端点比：T02 降 %.1f（%.1f→%.1f），E 涨 %.1f 倍（%.1f→%.1f）"
                     % (dT, f(lo["t_reach02"]), f(hi["t_reach02"]), dE,
                        f(lo["E02"]), f(hi["E02"])))
        # 末两段边际
        for a, b in zip(const[-3:], const[-2:]):
            dT2 = f(a["t_reach02"]) - f(b["t_reach02"])
            dE2 = f(b["E02"]) / max(f(a["E02"]), 1e-12)
            shape.append("边际：c %s→%s 省 %.1f 时间、多花 %.2f 倍能量"
                         % (a["c_pk"], b["c_pk"], dT2, dE2))

    # ---- 表 ----
    hdr = ("| tag | family | c_pk | T_p | T_reach(0.05) | T_reach(0.02) | T_reach(0.01) "
           "| E(0.05) | E(0.02) | E_full | M_s/L²末 | M_s灭 | 过阈 |")
    sep = "|" + "---|" * 13
    tbl = [hdr, sep]
    for r in rows:
        tbl.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                   % (r["tag"], r["family"], r["c_pk"], r["T_p"] or "—",
                      r["t_reach05"] or "—", r["t_reach02"] or "—", r["t_reach01"] or "—",
                      r["E05"] or "—", r["E02"] or "—", r["E_full"],
                      r["Ms_final_L2"], r["Ms_extinct"], r["crossed"]))

    md = MD_TMPL
    md = (md.replace("@TABLE@", "\n".join(tbl))
             .replace("@EQE@", "\n".join(lines) or "（const_1.5 未达阈，无 E*）")
             .replace("@SHAPE@", "\n".join("- " + s for s in shape) or "（无主档过阈点）"))
    with open(MD, "w", encoding="utf-8") as fp:
        fp.write(md)
    print(md[:1800])
    print("...[PARETO.md written, %d bytes]" % os.path.getsize(MD))


MD_TMPL = """# PARETO — 能耗-时间开环 Pareto 初探（定理③数值支柱）

口径（全部行同族）：sym α=0.98, D=1, N=128, L=128, dt=0.05, T_end=400,
IC=ic_spiral_pair(nspir=2, ramp=0.18, seed=1)（与 results_v2.csv sym 系同族，
H0=0.0423738 逐位一致），控制单轴 e_x。求解器 num/rps_control.py 零改动
（方波/反馈在驱动脚本喂自定义 ctrl）。

**能耗定义（主口径）**：E := ∫₀^{T_reach} |c(t)|²dt——"干预跑到达阈时刻即停"；
对恒幅控制即 c²·T_reach，对方波即 c_pk²×ON时长。E_full := ∫₀^{T_end} |c|²dt
（不停机备选列 = 峰值²×占空×T_end）。T_reach(ε) := H(t) 首次 ≤ ε·H0（线性插值），
ε∈{0.05,0.02,0.01}，主档 0.02。**灭种甄别**用 M_s/L² ≤ 0.01（SENSE_c0：H 单独会把
自然老死算成征服——本批 c=0 基线 H 在 t≈312 自然穿 0.05·H0 但 M_s/L² 终值 0.337
未灭，两口径必须并读；本表"过阈"列＝H 穿主档阈，"M_s灭"列＝灭种线）。

方波族 = {+c_pk,0} 占空比 50%；rev 族 = {+c,−c} 等分（"反向 push"替代"停"，加餐）；
bang = 求解器自带 make_bangbang_control 状态反馈（c=−c_max·ŝ→(r,p)合质心方向）。
第三层 bang-bang 未砍，已实跑（bang_2/bang_4）。

## 全表（results_p3.csv 同序）

@TABLE@

## 等能耗对照（E* = const c=1.5 主档 E02）

@EQE@

## const 族主档前沿形状

@SHAPE@

## 三句话结论

1. **前沿形状：凸+强饱和**。const 族 T_reach(0.02) 从 c=0.8 的 370.9 陡降到 c=1.5 的
   330.3（E 已 ×3.1），c≥2 后触底 ≈323–327，c=3→4 只再省 1.5（0.5%）而 E(0.02) 从
   2919 涨到 5167——时间地板 ~323 以上每一点都要平方倍能量买，前沿右支近垂直，
   "最大推力≠最短时间"在 sym128 可控几何坐实（与 Sea256 饱和苗头同向）。
2. **等能耗对照：严格等能量，恒定慢推赢**。E*=743.2（const_1.5，T*=330.3）；最等能的
   方波点 square_2_Tp100 E02=737.9（Δ0.7%）T=334.5，比 const_1.5 **慢 4.2**——同样
   能量"冲一半停一半"不赚（半周期扩散回弹吃掉峰值红利）。放宽 7.6% 能量，
   square_2_Tp200（E=800）才快 2.6；反向 rev_2_Tp200（E=1309）与 const_2 同 T 同价、
   无任何红利。但**高速角落翻案**：square_3_Tp100（E=1570）与 square_3_Tp200（E=1800）
   打到与 const_3（E=2919）几乎同一时间地板 324.4–324.5，只用其 54%/62% 能量——
   逼近时间地板时"高峰值 bang-off"比"恒推"省近一半能量。
3. **对定理③ PMP bang-bang 的启示**：混合族 Pareto 前沿（const_0.8→1→1.25→1.5→
   square_2_Tp200→const_2→square_3_Tp100→square_3_Tp200→const_4，const_3 被
   square_3_Tp200 支配）显示最优控制是**幅值贴约束边界的开环 bang-off 结构**，切换
   时刻由终端达阈条件（伴随量）决定而非状态反馈；本机时状态反馈 bang-bang
   （bang_2/bang_4 追质心）既不过阈也不省能（M_s/L² 终值 ~0.16 保结构不灭）——
   与 PMP"开关结构来自伴随方程、瞬时反馈不对"的预期数值相容。
"""

if __name__ == "__main__":
    main()
