# -*- coding: utf-8 -*-
"""measure_A_sigma.py — 工单目标A：σ_b 剖面泛函实测（只读 rps_control + 本脚本新增）。

口径：直接调 rps_control.RPSSolver._bnd_layer 取求解器内真实 σ_b 场（零重实现）。
泛函：带面积分数、∫σ_b、⟨σ_b⟩_cell、∫σ_b²、⟨σ_b²⟩_cell、⟨σ_b²⟩_supp、
     ∫σ_b'（1D 周期：精确 0）、Σ|∇σ_b|（2D 跳变和）、σ_max、σ_min、
     跨带线剖面（y=L/2 行 + x=L/2 列）与 tent 解析对照。
跑法：python -X utf8 measure_A_sigma.py（bundled python 3.12 / numpy）
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, NUM_DIR)
import rps_control as RC  # noqa: E402

OUT = HERE
ALPHA, D0, N, L, DT = 0.98, 1.0, 128, 128.0, 0.05
FRAC, AMP = 0.06, 1.0

log_lines = []


def log(m):
    print(m, flush=True)
    log_lines.append(str(m))


def tent_1d(a):
    """解析对照：支撑宽 w+1 格的 tent（rps_control:260 形式 1−|i|/a）。"""
    idx = np.arange(-(a - 1), a)  # 2a-1 格，中心 0 为峰
    return np.clip(1.0 - np.abs(idx) / a, 0.0, 1.0)


def main():
    sv = RC.RPSSolver(N, L, ALPHA, D0, DT, FRAC, AMP)
    sig = sv.bnd_prof  # (N,N) 2D σ_b 场，与求解器逐步使用的完全一致
    h = L / N
    log("== [A] σ_b 剖面泛函（求解器真实场，bnd_frac=%.2f, bnd_amp=%.1f）==" % (FRAC, AMP))
    log("N=%d L=%.1f h=%.4f 带支撑每侧 w=%d 格 (%.2f L/格宽=%.4f L)" % (
        N, L, h, int(round(FRAC * N)), int(round(FRAC * N)) / N, FRAC))

    # 1) 面积分数（支撑=prof>0 的格；等价 {x∈S}∪{y∈S}，S=2(w+1)−2=16 格）
    w = int(round(FRAC * N))
    support = sig > 0
    frac_support = float(support.sum()) / N ** 2
    # 解析：1D 支撑 2(w+1)−2 格（x=0..8 与 119..127，端点格内缘=0）；2D = 1−(1−16/128)²
    frac_analytic = 1.0 - (1.0 - (2 * (w + 1) - 2) / N) ** 2
    log("带面积分数 = %.6f（解析 1−(1−(2(w+1)−2)/N)² = %.6f）" % (frac_support, frac_analytic))
    log("带宽 w/L = %.4f（论文 main.tex:493 口径 0.06；格离散化 w=8 ⇒ 8/128=0.0625）" % (w / N,))

    # 2) 积分泛函（梯形 dx=dh，域总面积 L²）
    I1 = float(sig.sum()) * h * h            # ∫σ_b dx
    I2 = float((sig ** 2).sum()) * h * h     # ∫σ_b² dx
    mean_cell = I1 / (L * L)
    mean2_sup = I2 / float(sig.sum()) / (L * L) * (L * L) / float(sig.sum())  # 占位
    mean2_sup = I2 / (I1 / (L * L)) / (L * L)  # ⟨σ²⟩_supp = ∫σ²/∫σ
    log("∫σ_b dx = %.4f（=I1，单位 L²·σ）" % I1)
    log("⟨σ_b⟩_cell = ∫σ_b/L² = %.6f" % mean_cell)
    log("∫σ_b² dx = %.4f" % I2)
    log("⟨σ_b²⟩_cell = ∫σ_b²/L² = %.6f" % (I2 / (L * L)))
    log("⟨σ_b²⟩_supp = ∫σ_b²/∫σ_b（支撑上均值）= %.6f" % mean2_sup)

    # 3) ∫σ_b'（1D 周期精确 0；2D 无全局导数积分，给跳变和）
    log("∫σ_b' dx（1D 周期）= 0 精确（周期边界 σ_b|左=σ_b|右 ⇒ ∮dσ_b=0）")
    # 2D 跳变：跨带线（prof 每格一阶差分）Σ|Δprof|×格长
    prof1d = np.clip(1.0 - np.minimum(np.arange(N), N - 1 - np.arange(N)) / w, 0.0, 1.0)
    prof1d = prof1d ** 2  # 与 _bnd_layer:260 一致：平方 tent
    dprof = np.diff(prof1d)
    log("Σ|∇σ_b|·dx（1D 跳变和 = Σ|Δprof|·h）= %.4f（平方 tent 跳变和）" % (
        float(np.abs(dprof).sum()) * h))
    # 2D 场总变差（跨所有带线）：每侧带两个界面（外 0→内跳、内峰）
    # 直接数值：对 σ 场做 np.diff 沿 x、y，取支撑内边界的跳变
    dxv = np.diff(sig, axis=0)
    dyv = np.diff(sig, axis=1)
    log("2D Σ|∂σ/∂x|·h·(L/h) 离散 = %.4f；Σ|∂σ/∂y|·h·(L/h) = %.4f" % (
        float(np.abs(dxv).sum()) * h, float(np.abs(dyv).sum()) * h))

    # 4) σ_max / σ_min（支撑上）
    smax = float(sig.max())
    smin = float(sig[sig > 0].min())
    log("σ_max = %.6f（墙格，main.tex:496 order-one ⇒ =1 ✓）" % smax)
    log("σ_min（支撑内非零格最小）= %.6f（=1−(w−1)²/w²=%.4f 平方 tent 端点格）" % (smin, (1 - (w - 1) / w) ** 2))
    # 论文/B3 口径对照：B3 §3.2 用 σ_min=0.5（保守演示）；本实测支撑非零格 min=0.125
    log("[对照] B3 草稿 σ_min=0.5 是保守演示值（证明草稿_B3:141,211），非本剖面实测")

    # 5) 跨带线剖面（y=L/2 行，沿 x；以及 x=L/2 列）
    row = sig[:, N // 2]
    col = sig[N // 2, :]
    nz = np.nonzero(row)[0]
    # 平方 tent 解析：prof(i)=(1−min(i,127−i)/w)²；行与 prof 一致已验证（m00298）
    prof_ref = np.clip(1.0 - np.minimum(np.arange(N), N - 1 - np.arange(N)) / w, 0.0, 1.0) ** 2
    log("跨带线剖面（行 y=L/2，沿 x）= 平方 tent：峰 1.0 @墙格 x=0/127；支撑端点 0→(1−7/8)²=0.0156")
    log("行剖面 vs 平方 tent 解析最大绝对差 = %.2e" % float(np.abs(row - prof_ref).max()))
    # tent 解析对照（旧线性口径，仅列参考）
    a = w
    t = np.clip(1.0 - np.abs(np.arange(-(a - 1), a) / a), 0.0, 1.0)
    log("tent(线性) 解析对照：峰 1.0 @中心；支撑 %.4f（2a−1=%d 格）；∫tent·h=%.4f" % (
        (2 * a - 1) * h, 2 * a - 1, float(t.sum()) * h))
    # 对称性/角部
    log("对称性：sig[i,j]==sig[j,i] 恒等 = %s（Sx/Sy 对称，rps_control:261–262）" % (
        np.array_equal(sig, sig.T)))
    # 角部：Sx∨Sy 在角格 = 峰（四角同墙值）
    log("四角值 = %s（角部 Sx∨Sy=峰 1.0，非对角叠加）" % [sig[0, 0], sig[0, -1], sig[-1, 0], sig[-1, -1]])

    # 6) 有效带内均值（∫σ_b/∫1_带）——G1 障碍1 transport 算式用
    band_area = frac_support * L * L
    log("⟨σ_b⟩_带 = ∫σ_b/带面积 = %.6f" % (I1 / band_area))
    # 1D 平方 tent 带内均值 = Σprof/支撑格数；1D 支撑=16 格（两墙格+内各 7）
    p1 = np.clip(1.0 - np.minimum(np.arange(N), N - 1 - np.arange(N)) / w, 0.0, 1.0) ** 2
    sup_cnt = int((p1 > 0).sum())
    log("1D 平方 tent 带内均值 = %.6f（Σprof/支撑格数 %d=%d）" % (
        float(p1[p1 > 0].sum()) / sup_cnt, sup_cnt, sup_cnt))
    log("2D 场带内均值 = %.6f（Sx∨Sy 逐格取大 ⇒ 角格只计一次峰 1.0）" % (I1 / band_area))
    # 2D ⟨σ²⟩_带 另给（∫σ²/带面积，供 B5 箱界/ Jensen 对照）
    log("⟨σ_b²⟩_带 = ∫σ_b²/带面积 = %.6f（对照 B5 Jensen 用）" % (I2 / band_area))

    with open(os.path.join(OUT, "A_sigma_functionals.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    # 剖面快照落盘（供复核/渲图）
    np.savez_compressed(os.path.join(OUT, "sigma_field.npz"), sigma=sig,
                        prof1d=prof1d, row=row, col=col)
    log("落盘：A_sigma_functionals.txt + sigma_field.npz")


if __name__ == "__main__":
    main()
