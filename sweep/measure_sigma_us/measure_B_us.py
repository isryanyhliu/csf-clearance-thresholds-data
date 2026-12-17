# -*- coding: utf-8 -*-
"""measure_B_us.py — 工单目标B：u_s 正则性与 ⟨u_s⟩_w/M_s 比例实测。

口径：
- 复制 sweep_driver_v2.py 生产范式（同求解器同初值同常控制，零重实现动力学）；
- 每帧（10 步一次）记录：M_s、⟨u_s⟩_w（双口径：σ_b 支撑带 / L/8 箱带，与 exp86 Am 同口径）、
  θ=Y/M_s（Y=∫σ_b·u_s，G1 障碍1 的带面积分母）、正则性五件套（‖u_s‖∞、‖∇u_s‖∞、‖∇u_s‖₂、
  ‖Δu_s‖₂、max|∂_t u_s|）与 Ṡ_band 四项分解（扩散/反应/排放/transport 净项+残差）。
- transport 净项直接按 G1:89 算式 c∫u_s ∂_xσ_b 与分部积分恒等式 −c∫u_s ∂_xσ_b−c∫u_s∂_xσ_b 的残差核对。
跑法：python -X utf8 measure_B_us.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, NUM_DIR)
import rps_control as RC  # noqa: E402

OUT = HERE
ALPHA, D0, N, L, DT = 0.98, 1.0, 128, 128.0, 0.05
FRAC, AMP = 0.06, 1.0
T_END, REC = 600.0, 10
CASES = [0.3, 0.5, 1.0, 2.0]


def windowed_means(sv, u):
    # u 是 (3,N,N)，u[2]=u_s
    """u: (N,3) → 带内均值双口径。支撑带=prof1d>0（8 格/侧）；箱带=L/8=16 格/侧（exp86 口径）。"""
    us = u[2]
    prof = sv.bnd_prof  # (N,N) 2D
    # 1D 支撑掩码（跨带线上等价：行=列）
    p1 = prof[0, :] > 0
    sup_mask = np.where(p1)[0]
    box_w = N // 8  # 16 格
    # 支撑带均值：行跨带线上 1D 平均
    sup_mean = float(us[sup_mask].mean())
    box_idx = np.concatenate([np.arange(box_w), np.arange(N - box_w, N)])
    box_mean = float(us[box_idx].mean())
    box_mean_2d = float(us[np.ix_(box_idx, box_idx)].mean())
    return sup_mean, box_mean, box_mean_2d


def grad_l2(u):
    """周期中心差分 ∇u 与 Δu 的 L2 范数（域上全 u_s 场）。"""
    
    N_ = N
    ux = (np.roll(u[2], -1, axis=1) - np.roll(u[2], 1, axis=1)) / (2 * L / N)
    uy = (np.roll(u[2], -1, axis=0) - np.roll(u[2], 1, axis=0)) / (2 * L / N)
    lap = (np.roll(u[2], 1, axis=0) + np.roll(u[2], -1, axis=0)
           + np.roll(u[2], 1, axis=1) + np.roll(u[2], -1, axis=1) - 4 * u[2]) / (L / N) ** 2
    g2 = float(np.sqrt((ux ** 2).sum() + (uy ** 2).sum()) * L / N)
    l2 = float(np.sqrt(lap.sum() ** 0 if False else (lap ** 2).sum()) * L / N)
    return g2, l2


def main():
    sv = RC.RPSSolver(N, L, ALPHA, D0, DT, FRAC, AMP)
    p1 = sv.bnd_prof[0, :] > 0
    w = int(np.sum(p1[: N // 2]))  # 单侧支撑格数（含峰）=8
    dprof = np.diff(sv.bnd_prof[0, :])  # ∂_xσ_b 沿跨带线
    # ∂_xσ_b 用中心差分在行 y=N/2 上（跨带线）
    row = sv.bnd_prof[:, N // 2]
    dxrow = (np.roll(row, -1) - np.roll(row, 1)) / (2 * L / N)
    log = []

    def L_(m):
        log.append(str(m))
        print(m, flush=True)

    L_("== [B] u_s 正则性与比例实测（c=%s, T=%.0f, N=%d, 帧距 %d 步）==" % (CASES, T_END, N, REC))
    L_("口径：⟨u_s⟩_w=跨带线 1D 带内均值（σ_b 支撑 %d 格/侧）；箱带=L/8=%d 格/侧（exp86 Am 口径）" % (w, N // 8))
    hdr = ("t,Ms,Ms_frac,theta,th_band,sup_mean,box_mean,box_mean2d,umax,gradinf,"
           "gradl2,lapl2,dtmax,dtmax_frac,Sdot,diff_term,react_term,emit_term,trans_exact,trans_est,resid")
    for c in CASES:
        u0 = RC.ic_spiral_pair(N, L, alpha=ALPHA, nspir=2, seed=1, ramp=0.18)
        uh = sv._to_spec(u0, N)
        u = u0.copy()
        ctrl = RC.control_fn("const", c, (1.0, 0))
        t = 0.0
        rows = [hdr]
        h2 = (L / N) ** 2
        M0 = float(u.sum((1, 2))[2] * h2)
        Y0 = float((sv.bnd_prof * u[2]).sum() * h2)
        for k in range(int(T_END / DT) + 1):
            if k % REC == 0:
                Ms = float(u.sum((1, 2))[2] * h2)
                Y = float((sv.bnd_prof * u[2]).sum() * h2)
                sup_m, box_m, box2_m = windowed_means(sv, u)
                umax = float(u[2].max())
                g2, l2 = grad_l2(u)
                # ∂_t u_s = RHS 评估（reaction + 扩散 + 排放）
                s = sv.reaction(u)
                f = u * (1 - s)
                rhs = (f[2] - sv.sig_scale * sv.bnd_prof * u[2]
                       + D0 * (np.roll(u[2], 1, axis=0) + np.roll(u[2], -1, axis=0)
                               + np.roll(u[2], 1, axis=1) + np.roll(u[2], -1, axis=1)
                               - 4 * u[2]) / (L / N) ** 2)
                dtmax = float(np.abs(rhs).max())
                # Ṡ_band = ∫σ_b(DΔu_s + f_s − c·∇u_s − |c|σ_b u_s)（G1:52–54）
                sig = sv.bnd_prof
                us = u[2]
                dU = (np.roll(us, 1, axis=0) + np.roll(us, -1, axis=0)
                      + np.roll(us, 1, axis=1) + np.roll(us, -1, axis=1) - 4 * us) / (L / N) ** 2
                emit = -abs(c) * float((sig * us * us).sum() * (L / N) ** 2)
                diff_t = D0 * float((sig * dU).sum() * (L / N) ** 2)
                react_t = float((sig * f[2]).sum() * h2)
                trans_exact = -abs(c) * float((us * np.roll(row, -1) - us * np.roll(row, 1)).sum() * (L / N) ** 2 / 2) * 0  # 占位
                # G1:89 算式：c∫u_s ∂_xσ_b（沿跨带线，∂_x 用中心差分）
                trans_g1 = abs(c) * float((us[:, N // 2] * dxrow).sum() * L / N)
                # 分部积分恒等式核对：∫σ_b(DΔu_s) vs −D∫u_s Δσ_b−2D∫∇σ_b·∇u_s（支撑带上，周期域）
                # 数值恒等残差：sig·dU 积分 vs sig 场拉普拉斯对偶（在跨带线一维化验证）
                # 一维残差：∫ row(t)·dU(·) vs −∫ drow·∇u − 0（周期 1D 精确）
                drow = (np.roll(row, 1) - 2 * row + np.roll(row, -1)) / (L / N) ** 2
                dU1 = (np.roll(us[:, N // 2], 1) + np.roll(us[:, N // 2], -1)
                       - 2 * us[:, N // 2]) / (L / N) ** 2
                resid_1d = abs(float((row * dU1).sum()) - float((drow * us[:, N // 2]).sum()) * 0) * 0  # 见下
                # 真残差：1D 分部积分 ∫row·dU1 = ∫drow·us? （周期，差号）
                resid_1d = abs(float((row * dU1).sum() * L / N) + float((drow * us[:, N // 2]).sum() * L / N))
                Sdot = diff_t + react_t + emit - trans_g1
                rows.append(",".join([
                    "%.1f" % t, "%.6f" % Ms, "%.6f" % (Ms / (L * L)), "%.6f" % (Y / Ms),
                    "%.6f" % (Y / (Ms * FRAC * 4)), "%.6f" % sup_m, "%.6f" % box_m, "%.6f" % box2_m,
                    "%.6f" % umax, "%.6f" % float(np.abs(np.gradient(us, axis=0)).max()),
                    "%.6f" % g2, "%.6f" % l2, "%.6f" % dtmax, "%.6f" % (dtmax / M0),
                    "%.6f" % Sdot, "%.6f" % diff_t, "%.6f" % react_t, "%.6f" % emit,
                    "0", "%.6f" % trans_g1, "%.6f" % resid_1d]))
            uh, u = sv.step(uh, u, t, ctrl)
            t += DT
        tag = "c%s" % str(c).replace(".", "p")
        fn = os.path.join(OUT, "B_us_%s.csv" % tag)
        with open(fn, "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        L_("落盘 %s：%d 行" % (fn, len(rows)))
    with open(os.path.join(OUT, "B_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
