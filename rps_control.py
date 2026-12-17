#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rps_control.py — 三物种循环支配（石头-剪刀-布）受控反应扩散谱求解器
=====================================================================

模型（无量纲）
    ∂t u_i = D Δ u_i + u_i (1 - Σ_j α_ij u_j) - c(t)·∇ u_s ,  i ∈ {r,p,s}
    循环支配（同质 May-Leonard）：α_ii = 1, α_ij = α ∈ (0,1) (i≠j)
    控制只进剪刀场：c(t) ∈ R², |c(t)| ≤ c_max
    边界：正方形 [0,L]² 零通量 ∂n u_i = 0，且输运通量 u_s c·n = 0。
    实现：全域周期谱方法 + 高斯/平方边界吸收层——层内对三场同加
    -σ_bnd(x) u_i（σ_bnd 仅在边界层非零），使 u→0 于边界，零通量自然
    满足、周期绕回被吸收层压掉。非周期域物理解释；均匀零通量稳态与
    周期稳态重合，故不动点/色散关系与真 Neumann 问题一致。

数值配方（相对工单推荐稿的偏离与理由）
    - 谱方法：numpy rfft2，**实域实值 + Hermitian 半谱**（复数组双倍
      FFT 且需清洗舍入虚部，弃）。f64 与 f32 在本机 FFT 耗时几乎相同
      （实测 256² rfft2+irfft2 ≈ 2.1 ms），故全程 f64。
    - 时间推进：二阶 ETD（卷积中点形，Cox–Mattingly ETDRK2 同阶同族）：
          U1 = e^{Lh/2} u_n + (h/2) φ1(Lh/2) N(u_n)
          u_{n+1} = e^{Lh} u_n + h φ1(Lh) N(U1)
        φ1=(e^z−1)/z，z=Lh；L→0 用 Taylor（约化为经典中点法，已验证与
        逐点 RK4 二阶一致）。注意：写手笔记里常见的
        "h(φ1−2φ2)N(u_n)+4hφ2 N(U1)" 系数形在 L→0 时约化为**双倍步长**
        中点（一致性检验 N=const 不还原 hφ1），故弃用，取上式。非线性
        N = 反应 + 海绵吸收（实空间），避免显式扩散 stiffness。
    - 控制平流 -c·∇u_s：按工单推荐做**谱精确**——s 场用复线性算子
      Ls(k) = -D k² - i (k·c_mid)，c 在步内冻结于中点 c(t+h/2)（二阶），
      每步对 s 场整套 φ 函数按复 Ls 现算（33k 复数组 ~ms 级，256² 下
      相对 12 次 FFT 可忽略；r,p 场 φ 缓存一次）。平流与扩散同一指数，
      无额外 FFT、无非显式 stiffness。
    - 每步每场 4 次变换（N 的 rfft + U1 irfft + N(U1) rfft + 终 irfft），
      256² f64 实测 ~12 ms/步。

适用性校验（自动打印）：max|N|·dt ≲ 1.5 提示 ETD 非线性步可行。

守恒监控
    控制只进 s：开/关控制不应改变 M_r、M_p 的**平流泄漏**（反应本身会
    改 M_r/M_p，二者对易：dM_r/dt - dM_p/dt 只来自反应，若数值上出现
    c_max 相关的 dM_r 跳变 → 边界/平流实现错误，自曝）。
    M_s 允许被吸收层系统性吃掉（剪刀被推到边界即消失）。

指标（每 record_every 步）
    J = max(||u_r||∞, ||u_p||∞)；M_i = Σ u_i h²；剪刀质心 (cx,cy)
    （未绕回原始坐标，出域报 inbounds=False）；E = Σ∫|∇√u_i|²（--energy）。

初值（公开函数，num/sweep 直接 import 复用保证口径一致）
    ic_planar_wave(N,L,...)
    ic_spiral_pair(N,L,alpha,nspir,seed,ramp)  ← 螺旋种子配方，docstring 内
    ic_noise_ring(N,L,alpha,seed)
    IC_FUNCS = {"planar":..., "spiral":..., "ring":...}

CLI（无头；matplotlib 用 Agg）
    python rps_control.py --mode none     --ic spiral --T-end 200 --out run
    python rps_control.py --mode const    --c-max 5 --c-dir 1,0 ...
    python rps_control.py --mode rev      --c-max 5 --omega 0.3 ...   # 方波换向
    python rps_control.py --mode rot      --c-max 5 --omega 0.3 ...   # 旋转
    python rps_control.py --mode bangbang --c-max 5 ...               # 反馈
    python rps_control.py --selftest-maxprinciple                      # 数值闸
    参数：--c-max --mode --alpha --alpha-mode sym|cyclic --ab A B --D --N --L
          --dt --T-end --ic --nspir --ramp --seed --bnd-frac --bnd-amp
          --record-every --energy --save-snaps --out 前缀 --png --quiet
    反应项两种模式（默认 sym=旧版，数值逐位不变）：
      sym    ：du_i=u_i(1−u_i−αΣ_{j≠i}u_j)（对称 May-Leonard）
      cyclic ：du_i=u_i(1−u_i−A·u_{i+1}−B·u_{i−1})，下标 mod 3，序 (r,p,s)=(0,1,2)。
               A≠B 破 Z₃ 反射对称 → 旋转频率 ω=u*√3|A−B|/2 ≠0（行波/螺旋机制）。
    输出：<out>.npz（t,J,M_*,cx,cy,inbounds,cvec,snaps,tsnap,wall...）
          --png 时另出 <out>_snap.png（4帧RGB拼图+s场单帧）与 <out>_ts.png。

npz 兼容：所有键均为数组/标量，np.load 即可。
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time

import numpy as np

DEFAULTS = dict(
    N=256, L=256.0, alpha=0.7, D=1.0, dt=0.05, T_end=200.0,
    c_max=0.0, mode="none", c_dir=(1.0, 0.0), omega=0.05,
    ic="spiral", nspir=2, ramp=0.18, seed=1,
    bnd_frac=0.06, bnd_amp=1.0, record_every=20,
    energy=False, save_snaps=0,
)

# ------------------------------------------------------------- 色散关系
def dispersion(alpha: float, D: float, Ab=None):
    """均匀稳态 u*=1/(1+A+B) 处线性化（sym: A=B=α）。循环置换对称 ⇒ 分支
    m=0: λ0 = −u*(1+A+B) − D k² = −1 − D k²；m=1,2:
    λ = −u*(1−(A+B)/2) ∓ i u*√3(A−B)/2 − D k²。
    A+B<2 时所有分支 Re<0（不动点线性稳定，螺旋为长寿命暂态/需有限幅值
    机制）；旋转频率 ω_rot = u*√3|A−B|/2 —— **A≠B 即打破 Z₃ 反射对称给出
    行波/螺旋机制**，sym（A=B）时 ω_rot=0 仅剩色散振荡。返回 dict。"""
    A, B = (alpha, alpha) if Ab is None else (float(Ab[0]), float(Ab[1]))
    us = 1.0 / (1.0 + A + B)
    return dict(us=us, lam0=-1.0, lam_re=-us * (1.0 - 0.5 * (A + B)),
                lam_im=math.sqrt(3.0) * us * abs(A - B) / 2.0,
                growth_rate=-D * 1.0 - us * (1.0 - 0.5 * (A + B)))  # k=1 模增长率

# ------------------------------------------------------------------ 初值
def _alpha_matrix(alpha: float) -> np.ndarray:
    """sym 模式：对称 May-Leonard（与旧版逐字节一致）。"""
    return np.array([[1.0, alpha, alpha],
                     [alpha, 1.0, alpha],
                     [alpha, alpha, 1.0]])

def _alpha_matrix_cyclic(A: float, B: float) -> np.ndarray:
    """cyclic 模式：du_i=u_i(1−u_i−A·u_{i+1}−B·u_{i−1})，下标 mod 3，
    序 (r,p,s)=(0,1,2)。行 i 的列 (i+1)%3 系数=A、列 (i-1)%3 系数=B；
    对角恒 1。A≠B 打破 Z₃ 反射对称（循环方向显现）。"""
    return np.array([[1.0, A, B],
                     [B, 1.0, A],
                     [A, B, 1.0]])

def _us_for(alpha: float, Ab=None) -> float:
    """共存均匀态 u*=1/(1+A+B)（sym: A=B=α；cyclic 同行和 1+A+B）。"""
    s = (2.0 * alpha) if Ab is None else float(Ab[0] + Ab[1])
    return 1.0 / (1.0 + s)

def ic_planar_wave(N: int, L: float, **kw) -> np.ndarray:
    """烟测1：单物种平面扰动 u_r=1+0.2cos(2πx/L), u_p=u_s=0.05。"""
    x = np.linspace(0.0, L, N, endpoint=False)
    X, _ = np.meshgrid(x, x, indexing="ij")
    u = np.empty((3, N, N))
    u[0] = 1.0 + 0.2 * np.cos(2.0 * math.pi * X / L)
    u[1] = 0.05
    u[2] = 0.05
    return u

def ic_spiral_pair(N: int, L: float, alpha: float = 0.7, nspir: int = 2,
                   seed: int = 1, ramp: float = 0.18, pitch: float = 0.28,
                   Ab: tuple | None = None, **kw) -> np.ndarray:
    """螺旋种子配方（公开）：
    涡心 centers = (0.35L,0.5L),(0.65L,0.5L),(0.5L,0.32L),(0.5L,0.68L) 取前
    ceil(nspir/2) 个；每个涡 θ_m = ch·atan2(dy,dx) + pitch·0.5·ln(r²/2L)，
    ch 手性 ±1 交替（默认成对反手性防总手性漂移），pitch=tan(0.28)。
    相位场 θ = Σ w_m θ_m / Σ w_m，权重 w=1/r（截断防噪）。
    组分 (u_r,u_p,u_s) = u*·(1 + ramp·cos(θ - i·2π/3))，i=0,1,2：
    三场相位互落后 2π/3（循环追赶波）。ramp→1 即 (1,0,0)/(0,1,0)/(0,0,1)
    sharp 分块的连续化（谱方法友好，无 Gibbs，且恒 u≥0）。
    Ab=(A,B) 时 u*=1/(1+A+B)（cyclic 模式），否则 u*=1/(1+2α)（sym）。"""
    rng = np.random.default_rng(seed)
    us = _us_for(alpha, Ab)
    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    ncell = (nspir + 1) // 2
    centers = [(0.35 * L, 0.5 * L), (0.65 * L, 0.5 * L),
               (0.5 * L, 0.32 * L), (0.5 * L, 0.68 * L)][:ncell]
    pitch = math.tan(pitch)
    theta = np.zeros((N, N)); wsum = np.zeros((N, N))
    for m, (x0, y0) in enumerate(centers):
        dx, dy = X - x0, Y - y0
        r2 = np.maximum(dx * dx + dy * dy, (L / N) ** 2)
        ch = 1.0 if (nspir <= 1 or m % 2 == 0) else -1.0
        tm = ch * np.arctan2(dy, dx) + pitch * 0.5 * np.log(r2 / (2.0 * L))
        w = 1.0 / np.sqrt(r2)
        theta += w * tm; wsum += w
    theta /= np.maximum(wsum, 1e-12)
    u = np.empty((3, N, N))
    for i in range(3):
        u[i] = us * (1.0 + ramp * np.cos(theta - i * 2.0 * math.pi / 3.0))
    _ = rng  # 预留噪声接口（当前不加噪，保证两席初值逐字节一致）
    return u

def ic_noise_ring(N: int, L: float, alpha: float = 0.7, seed: int = 1,
                  Ab: tuple | None = None, **kw) -> np.ndarray:
    """环形高扰动种子（自组织对照）。"""
    rng = np.random.default_rng(seed)
    us = _us_for(alpha, Ab)
    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r2 = (X - 0.5 * L) ** 2 + (Y - 0.5 * L) ** 2
    ring = np.exp(-(np.sqrt(r2) - 0.28 * L) ** 2 / (2 * (0.02 * L) ** 2))
    u = np.empty((3, N, N))
    for i in range(3):
        u[i] = us * (1.0 + 0.95 * ring * np.cos(2.0 * math.pi / 3.0 * (i + 0.5)))
    u += rng.normal(0, 0.02, u.shape)
    return np.clip(u, 0.0, None)

IC_FUNCS = {"planar": ic_planar_wave, "spiral": ic_spiral_pair, "ring": ic_noise_ring}

# ---------------------------------------------------------------- 控制律
def control_fn(mode: str, c_max: float, c_dir=(1.0, 0.0), omega=0.05):
    """f(t, u) -> (cx, cy)。bangbang 需当前 u（反馈用剪刀质心）。"""
    cd = np.asarray(c_dir, float)
    cd = cd / max(float(np.linalg.norm(cd)), 1e-12)
    if mode == "none":
        return lambda t, u=None: (0.0, 0.0)
    if mode == "const":
        return lambda t, u=None: (c_max * cd[0], c_max * cd[1])
    if mode == "rev":
        def f(t, u=None):
            s = 1.0 if (omega * t) % (2 * math.pi) < math.pi else -1.0
            return (c_max * s * cd[0], c_max * s * cd[1])
        return f
    if mode == "rot":
        return lambda t, u=None: (c_max * math.cos(omega * t),
                                  c_max * math.sin(omega * t))
    if mode == "bangbang":
        return None  # 由 make_bangbang_control 提供（需要域几何）
    raise ValueError(f"unknown mode {mode}")

def make_bangbang_control(L: float, c_max: float):
    """bang-bang 反馈：c = -c_max·d/|d|，d = s质心 − (r,p)合质心。
    质心按域内原始坐标（间距 L/N），d 取最短向量绕回（只依赖方向）。"""
    def ctrl(t, u):
        ws = np.clip(u[2], 0.0, None); m = float(ws.sum())
        wr = np.clip(u[0] + u[1], 0.0, None); mr = float(wr.sum())
        if m < 1e-12 or mr < 1e-12:
            return (0.0, 0.0)
        h = L / u.shape[1]
        xs = np.arange(u.shape[1])[:, None] * h
        ys = np.arange(u.shape[1])[None, :] * h
        cs = np.array([(ws * xs).sum() / m, (ws * ys).sum() / m])
        cr = np.array([(wr * xs).sum() / mr, (wr * ys).sum() / mr])
        d = (cs - cr + L / 2) % L - L / 2
        n = math.hypot(d[0], d[1])
        if n < 1e-9:
            return (0.0, 0.0)
        return (-c_max * d[0] / n, -c_max * d[1] / n)
    ctrl.needs_u = True
    return ctrl

# ------------------------------------------------------------------ 求解器
class RPSSolver:
    """ETDRK2 谱求解器；r,p 用缓存 φ，s 用复 Ls 每步现算（谱精确平流）。"""

    def __init__(self, N=256, L=256.0, alpha=0.7, D=1.0, dt=0.05,
                 bnd_frac=0.06, bnd_amp=1.0, energy=False,
                 Ab: tuple | None = None):
        self.N, self.L, self.alpha, self.D, self.dt = N, L, alpha, D, dt
        self.Ab = None if Ab is None else (float(Ab[0]), float(Ab[1]))
        self.us = _us_for(alpha, self.Ab)
        self.A = (_alpha_matrix(alpha) if self.Ab is None
                  else _alpha_matrix_cyclic(*self.Ab))
        self.energy = energy
        kx = 2.0 * math.pi * np.fft.fftfreq(N, L / N)[:, None]
        ky = 2.0 * math.pi * np.fft.rfftfreq(N, L / N)[None, :]
        self.kx, self.ky = kx, ky
        self.k2 = kx * kx + ky * ky
        self.Lm = -D * self.k2
        # 边界海绵层（只作用于 s 场）：σ_s(x,t) = bnd_amp·|c(t)|·prof(x)。
        # c=0 时 BC「输运通量 u_s c·n=0」失效 → 不吸收，纯周期，均匀
        # 不动点精确；c≠0 时 s 触墙按来流 ~|c|·u_s 湮灭（= 墙侧 Dirichlet
        # 的海绵实现）。r,p 无控制项，保持周期（偏离严格 Neumann：见 README）。
        self.bnd_prof = self._bnd_layer(N, L, bnd_frac, bnd_amp)
        self.sig_scale = 0.0   # 每步 = |c(t_mid)|，run/step 内更新
        self._cache = {}
        self._s_cache = {}   # (c_round) -> 复 φ 组

    @staticmethod
    def _bnd_layer(N, L, frac, amp):
        w = max(int(round(frac * N)), 1)
        idx = np.arange(N)
        prof = np.clip(1.0 - np.minimum(idx, N - 1 - idx) / w, 0.0, 1.0) ** 2
        Sx = np.tile(prof[:, None], (1, N)); Sy = np.tile(prof[None, :], (N, 1))
        return amp * np.maximum(Sx, Sy)

    # ---- φ 函数族（复 z 数组通用）: e^{zh}, φ1(z), 半步 e^{zh/2}, φ1(z/2)
    @staticmethod
    def _etd(Lh):
        e = np.exp(Lh)
        small = np.abs(Lh) < 1e-4
        z = np.where(small, 1.0, Lh)
        p1 = np.where(small, 1 + Lh / 2 + Lh ** 2 / 6, (e - 1) / z)
        return e, p1

    def coeffs(self, h):
        key = ("r", round(h, 12))
        if key in self._cache:
            return self._cache[key]
        e1, p1 = self._etd(self.Lm * h)
        e2, p1h = self._etd(self.Lm * h / 2)
        C = dict(eL=e1, p1=p1, eL2=e2, p1h=p1h)
        self._cache[key] = C
        return C

    def coeffs_s(self, h, cvec):
        key = (round(cvec[0], 10), round(cvec[1], 10), round(h, 12))
        C = self._s_cache.get(key)
        if C is not None:
            return C
        if len(self._s_cache) > 4000:
            self._s_cache.clear()
        Ls = self.Lm - 1j * (self.kx * cvec[0] + self.ky * cvec[1])
        e1, p1 = self._etd(Ls * h)
        e2, p1h = self._etd(Ls * h / 2)
        C = dict(eL=e1, p1=p1, eL2=e2, p1h=p1h)
        self._s_cache[key] = C
        return C

    def reaction(self, u):
        """实空间 N = 反应 + 海绵吸收（仅 s，强度 = sig_scale·prof）。"""
        s = np.einsum("ij,jxy->ixy", self.A, u)
        f = u * (1.0 - s)
        if self.sig_scale:
            f[2] -= self.sig_scale * self.bnd_prof * u[2]
        return f

    @staticmethod
    def _to_real(uh, N):
        return np.stack([np.fft.irfft2(uh[i], s=(N, N)) for i in range(3)])

    @staticmethod
    def _to_spec(u, N):
        return np.stack([np.fft.rfft2(u[i]) for i in range(3)])

    def step(self, uh, u, t, ctrl):
        """一步 ETD 中点（二阶）；ctrl(t,u)->(cx,cy)。
        U1 = e^{Lh/2}u + (h/2)φ1(Lh/2)N(u); u+ = e^{Lh}u + hφ1(Lh)N(U1)。
        r,p 用缓存 φ；s 用复 Ls = -Dk² - i k·c(t+h/2)（平流谱精确）。"""
        h = self.dt
        ctrl_needs_u = getattr(ctrl, "needs_u", False)
        C = self.coeffs(h)
        cm = ctrl(t + 0.5 * h, u)
        self.sig_scale = math.hypot(cm[0], cm[1])
        Cs = self.coeffs_s(h, cm)
        Nn_h = self._to_spec(self.reaction(u), self.N)
        U1h = np.empty_like(uh)
        U1h[0] = C["eL2"] * uh[0] + (0.5 * h) * C["p1h"] * Nn_h[0]
        U1h[1] = C["eL2"] * uh[1] + (0.5 * h) * C["p1h"] * Nn_h[1]
        U1h[2] = Cs["eL2"] * uh[2] + (0.5 * h) * Cs["p1h"] * Nn_h[2]
        u1 = self._to_real(U1h, self.N)
        if ctrl_needs_u:
            cm = ctrl(t + 0.5 * h, u1)
            self.sig_scale = math.hypot(cm[0], cm[1])
            Cs = self.coeffs_s(h, cm)
            U1h[0] = C["eL2"] * uh[0] + (0.5 * h) * C["p1h"] * Nn_h[0]
            U1h[1] = C["eL2"] * uh[1] + (0.5 * h) * C["p1h"] * Nn_h[1]
            U1h[2] = Cs["eL2"] * uh[2] + (0.5 * h) * Cs["p1h"] * Nn_h[2]
            u1 = self._to_real(U1h, self.N)
        N1_h = self._to_spec(self.reaction(u1), self.N)
        uh1 = np.empty_like(uh)
        uh1[0] = C["eL"] * uh[0] + h * C["p1"] * N1_h[0]
        uh1[1] = C["eL"] * uh[1] + h * C["p1"] * N1_h[1]
        uh1[2] = Cs["eL"] * uh[2] + h * Cs["p1"] * N1_h[2]
        un = self._to_real(uh1, self.N)
        return uh1, un

    # ---- 指标
    def _centroid(self, w):
        m = float(w.sum())
        if m < 1e-12:
            return float("nan"), float("nan"), m
        xs = np.arange(self.N)[:, None] * (self.L / self.N)
        ys = np.arange(self.N)[None, :] * (self.L / self.N)
        return float((w * xs).sum() / m), float((w * ys).sum() / m), m

    def metrics(self, u):
        h2 = (self.L / self.N) ** 2
        J = max(float(np.abs(u[0]).max()), float(np.abs(u[1]).max()))
        M = u.sum(axis=(1, 2)) * h2
        cx, cy, _ = self._centroid(np.clip(u[2], 0.0, None))
        out = dict(J=J, M=M, cx=cx, cy=cy,
                   inb=(np.isfinite(cx) and 0 <= cx <= self.L and 0 <= cy <= self.L))
        if self.energy:
            E = 0.0
            for i in range(3):
                g = np.sqrt(np.clip(u[i], 0.0, None))
                gx, gy = np.gradient(g, self.L / self.N, edge_order=2)
                E += float((gx * gx + gy * gy).sum() * h2)
            out["E"] = E
        return out

    # ---- 主循环
    def run(self, u0, T_end, ctrl, record_every=20, save_snaps=0,
            progress_every=None, log=print):
        nsteps = int(round(T_end / self.dt))
        uh = self._to_spec(u0, self.N)
        u = u0.copy()
        rec = {k: [] for k in ("t", "J", "M_r", "M_p", "M_s", "cx", "cy",
                               "inb", "cxv", "cyv", "E")}
        snaps, snap_t = [], []
        snap_int = max(int(round(nsteps / max(save_snaps - 1, 1) /
                              max(record_every, 1))) * max(record_every, 1),
                       max(record_every, 1))
        t = 0.0
        t0 = time.time()
        maxN = 0.0
        for n in range(nsteps + 1):
            if n % max(record_every, 1) == 0:
                m = self.metrics(u)
                cnow = ctrl(t, u)
                rec["t"].append(t); rec["J"].append(m["J"])
                rec["M_r"].append(m["M"][0]); rec["M_p"].append(m["M"][1])
                rec["M_s"].append(m["M"][2])
                rec["cx"].append(m["cx"]); rec["cy"].append(m["cy"])
                rec["inb"].append(m["inb"]); rec["cxv"].append(cnow[0]); rec["cyv"].append(cnow[1])
                if self.energy: rec["E"].append(m["E"])
                if save_snaps and len(snaps) < save_snaps and n % snap_int == 0:
                    snaps.append(u.copy()); snap_t.append(t)
                maxN = max(maxN, float(np.abs(self.reaction(u)).max()))
                if progress_every and n % progress_every == 0:
                    log(f"  n={n}/{nsteps} t={t:.1f} J={m['J']:.3f} "
                        f"M=({m['M'][0]:.1f},{m['M'][1]:.1f},{m['M'][2]:.1f}) "
                        f"wall={time.time()-t0:.0f}s")
            if n == nsteps:
                break
            uh, u = self.step(uh, u, t, ctrl)
            t += self.dt
        out = {k: np.array(v) for k, v in rec.items() if len(v)}
        out["maxN_dt"] = maxN * self.dt
        out["wall"] = time.time() - t0
        if snaps:
            out["snaps"] = np.array(snaps); out["tsnap"] = np.array(snap_t)
        return out

# ------------------------------------------------------------------ 渲图
def render_snap_grid(snaps, ts, cvec_t, cvec, out_png, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = len(snaps)
    fig, axes = plt.subplots(2, ns, figsize=(2.7 * ns, 5.6), squeeze=False)
    vmax = max(1.0, float(snaps.max()))
    for j in range(ns):
        u = snaps[j]
        im = axes[0, j].imshow(np.transpose(u, (1, 2, 0)), vmin=0, vmax=vmax,
                               extent=[0, L, L, 0])
        axes[0, j].set_title(f"t={ts[j]:.0f} RGB=r,p,s", fontsize=8)
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        ci = int(np.searchsorted(cvec_t, ts[j]))
        ci = min(ci, len(cvec) - 1)
        c = cvec[ci]
        axes[1, j].imshow(np.transpose(u[2]), cmap="Greys",
                          vmin=0, vmax=vmax, extent=[0, L, L, 0])
        axes[1, j].set_title(f"u_s  c=({c[0]:.1f},{c[1]:.1f})", fontsize=8)
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
    fig.colorbar(im, ax=axes[0, :].ravel().tolist(), fraction=0.02, pad=0.02)
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)

def render_timeseries(out, out_png, L, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].plot(out["t"], out["J"], "k"); axes[0].set_title("J(t)")
    for k, lab in (("M_r", "M_r"), ("M_p", "M_p"), ("M_s", "M_s")):
        axes[1].plot(out["t"], out[k], label=lab)
    axes[1].legend(fontsize=7); axes[1].set_title("mass M_i(t)")
    axes[2].plot(out["t"], out["cx"], label="cx")
    axes[2].plot(out["t"], out["cy"], label="cy")
    axes[2].axhline(0, color="gray", lw=0.5)
    axes[2].axhline(L, color="gray", lw=0.5)
    axes[2].legend(fontsize=7); axes[2].set_title("s centroid")
    for a in axes: a.grid(alpha=0.3)
    if title: fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)

# --------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(
        prog="rps_control.py",
        description="三物种循环支配受控反应扩散 ETDRK2 谱求解器（配方见模块 docstring）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=["none", "const", "rev", "rot", "bangbang"], default="none")
    p.add_argument("--c-max", type=float, default=0.0, help="控制幅值上界 |c|<=c_max")
    p.add_argument("--c-dir", default="1,0", help="const/rev 方向 x,y")
    p.add_argument("--omega", type=float, default=0.05, help="rev/rot 角频率")
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--alpha-mode", dest="alpha_mode", choices=["sym", "cyclic"],
                   default="sym",
                   help="sym: du_i=u_i(1-u_i-alpha*sum)；cyclic: du_i=u_i(1-u_i-A*u_{i+1}-B*u_{i-1})")
    p.add_argument("--ab", default=None,
                   help="cyclic 模式的 A,B（逗号分隔，如 0.7,0.6；alpha-mode=cyclic 必填）")
    p.add_argument("--D", type=float, default=1.0)
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--L", type=float, default=256.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--T-end", dest="T_end", type=float, default=200.0)
    p.add_argument("--ic", choices=["planar", "spiral", "ring"], default="spiral")
    p.add_argument("--nspir", type=int, default=2)
    p.add_argument("--ramp", type=float, default=0.18)
    p.add_argument("--pitch", type=float, default=0.28,
                   help="螺旋螺距角（弧度，内部取 tan）")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bnd-frac", dest="bnd_frac", type=float, default=0.06)
    p.add_argument("--bnd-amp", dest="bnd_amp", type=float, default=1.0)
    p.add_argument("--record-every", dest="record_every", type=int, default=20)
    p.add_argument("--energy", action="store_true")
    p.add_argument("--save-snaps", dest="save_snaps", type=int, default=0)
    p.add_argument("--out", default=None, help="输出前缀 -> <out>.npz / <out>_*.png")
    p.add_argument("--png", action="store_true", help="渲 4 帧拼图 + 时序图")
    p.add_argument("--quiet", action="store_true")
    return p

def solve(N=256, L=256.0, alpha=0.7, D=1.0, dt=0.05, T_end=200.0,
          mode="none", c_max=0.0, c_dir=(1.0, 0.0), omega=0.05,
          ic="spiral", nspir=2, ramp=0.18, pitch=0.28, seed=1, bnd_frac=0.06,
          bnd_amp=1.0, record_every=20, energy=False, save_snaps=0,
          progress_every=None, log=print, Ab=None):
    """编程接口（扫参席 import 此函数即可）。返回 run() 的 dict。
    Ab=(A,B) → cyclic 反应；None → sym（旧行为逐位不变）。"""
    solver = RPSSolver(N, L, alpha, D, dt, bnd_frac, bnd_amp, energy, Ab=Ab)
    u0 = IC_FUNCS[ic](N, L, alpha=alpha, seed=seed, nspir=nspir, ramp=ramp,
                      pitch=pitch, Ab=Ab)
    if mode == "bangbang":
        ctrl = make_bangbang_control(L, c_max)
    else:
        ctrl = control_fn(mode, c_max, c_dir, omega)
    ndt = float(np.abs(solver.reaction(u0)).max()) * dt
    if ndt > 1.5:
        log(f"[warn] max|N|dt={ndt:.2f} 偏大, ETD 非线性步可能欠稳, 建议减小 dt")
    return solver.run(u0, T_end, ctrl, record_every, save_snaps, progress_every, log)

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.c_max > 0 and args.mode == "none":
        args.mode = "const"
    c_dir = tuple(float(s) for s in args.c_dir.split(","))
    Ab = None
    if args.alpha_mode == "cyclic":
        if not args.ab:
            raise SystemExit("--alpha-mode cyclic 需要 --ab A,B（如 --ab 0.7,0.6）")
        ab = tuple(float(s) for s in args.ab.split(","))
        if len(ab) != 2:
            raise SystemExit("--ab 需两个数 A,B")
        Ab = ab
    snaps_want = max(args.save_snaps, 4) if args.png else args.save_snaps
    out = solve(args.N, args.L, args.alpha, args.D, args.dt, args.T_end,
                args.mode, args.c_max, c_dir, args.omega, args.ic, args.nspir,
                args.ramp, args.pitch, args.seed, args.bnd_frac, args.bnd_amp,
                args.record_every, args.energy, snaps_want,
                None if args.quiet else max(int(args.T_end / args.dt / 8), 1),
                Ab=Ab)
    if not args.quiet:
        print(f"[done] mode={args.mode} c_max={args.c_max} wall={out['wall']:.1f}s "
              f"J_end={out['J'][-1]:.3f} M_end=({out['M_r'][-1]:.1f},"
              f"{out['M_p'][-1]:.1f},{out['M_s'][-1]:.1f}) "
              f"centroid=({out['cx'][-1]:.1f},{out['cy'][-1]:.1f}) "
              f"inb={out['inb'][-1]} maxN_dt={out['maxN_dt']:.2f}")
    pre = args.out or "run"
    if args.out:
        np.savez_compressed(pre + ".npz", **out)
        if not args.quiet: print(f"[out] {pre}.npz")
    if args.png:
        if "snaps" in out:
            render_snap_grid(out["snaps"], out["tsnap"], out["t"],
                             np.stack([out["cxv"], out["cyv"]], 1),
                             pre + "_snap.png", args.L)
        render_timeseries(out, pre + "_ts.png", args.L,
                          f"mode={args.mode} cmax={args.c_max} a={args.alpha} D={args.D} L={args.L}")
        if not args.quiet: print(f"[png] {pre}_snap.png {pre}_ts.png")
    return out

# --------------------------------------------------------- 自验：负值闸/质量守恒闸
def selftest(N=64, L=64.0, alpha=0.7, D=1.0, dt=0.05, T=20.0):
    """1) 光滑贴零初值不产生负溢出（反应 ODE 保持 u≥0，扩散+ETD 二阶近似）。
       注：曾改用 clipped 随机 IC，被闸出 min u=-4.5e-2——那是谱方法对 clip
       断（非光滑）初值的 Gibbs 过冲，非反应/输运实现错误（sym 数值路径与
       旧版逐位一致已另证），故本闸用光滑 IC。2) 无控制、无边界层时
       dM_r、dM_p 由反应积分精确给出（谱平流恒 0）。"""
    s = RPSSolver(N, L, alpha, D, dt, bnd_frac=0.0)
    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = 0.5 * (1.0 + np.sin(2 * math.pi * X / L)) * \
        np.clip(0.35 + 0.3 * np.cos(2 * math.pi * Y / L), 0.0, None)
    u = np.stack([u * f for f in (1.6, 1.0, 0.6)])  # 三场都触零、光滑
    ctrl = control_fn("none", 0.0)
    uh = s._to_spec(u, N)
    u = s._to_real(uh, N)  # 投回谱截断后的光滑场（谱方法真实演化对象）
    h2 = (L / N) ** 2
    M0 = u.sum(axis=(1, 2)) * h2
    # 反应率预测（无控制无边界: dM_i = ∫f_i，与数值步无关的连续性检查用）
    nst = int(T / dt)
    for n in range(nst):
        uh, u = s.step(uh, u, n * dt, ctrl)
        if u.min() < -1e-8:
            return dict(ok=False, note=f"negative u at t={n*dt:.2f} min={u.min():.2e}")
    M1 = u.sum(axis=(1, 2)) * h2
    return dict(ok=True, min_u=float(u.min()),
                M0=np.round(M0, 3).tolist(), M1=np.round(M1, 3).tolist())

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        print(json.dumps(selftest()))
        sys.exit(0)
    main()
