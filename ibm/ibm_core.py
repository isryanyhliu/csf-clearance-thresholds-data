#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ibm_core.py — 有限群体个体随机粒子模型（IBM：chase-flee ＋ 同化）

用途：检验 num/rps_control.py 连续场（May-Leonard 谱求解器，cyclic 0.99/0.97）
的结论在个体随机粒子系统里是否复现（图案线 minH/ε-table vs 灭种线 M_s）。

模型（无量纲，时间/长度单位与 PDE 侧一致）
  域：二维周期方域 [0,L)^2（torus）；粒子分三物种 0,1,2=(r,p,s)，每物种
      初始 N0 个（共 3N0）。循环支配：物种 g 捕食 h=(g+1)%3、被 (g-1)%3
      捕食 —— 与 PDE cyclic 矩阵同向（A 压在列 (g+1)，rps_control.py）。
  运动（Euler-Maruyama，步长 dt）：
      dx = [ v_chase·ê(最近猎物 h) − v_flee·ê(最近捕食者 g-1)
             + c_ctrl·δ_{物种=s}·e_x ] dt + sqrt(2D) dW
      ê(X)=朝 X 的周期最小像单位向量；感知半径 R（视野外该方向=0，只剩
      布朗）。目标每 τ_ret 重选（工单"定时重选目标"）。
      控制 c = 对全部 s 粒子加恒定漂移 c·e_x —— PDE 项 −c·∂x u_s 的
      个体对应物；r/p 不受控（PDE 侧也只控 s，rps_control.py:247-262）。
  同化（相遇弱者转种）：捕食者 g 与猎物 h 距离 < r_a 时每步以概率
      p=1−exp(−γ·dt) 把猎物转为捕食物种 g（一步内允许级联，近似记账）。
  出生/死亡闭合＝关闭（工单可选项）：除控制清除外总数守恒。
  控制清除带（对齐 PDE 海绵 rps_control.py:256-262 实现口径）：
      x∈[0,bnd_frac·L) 上对 s 粒子按速率 bnd_amp·|c|·((wb−x)/wb)² 移除
      （PDE 海绵吸收 s 输运通量 u_s·c·n 的个体实现）。
  初值：各物种均匀随机撒（seed 控 rng）——初值即"无序"，图案必须自发涌现。

观测量（与 PDE 判据同构；粗粒化 G×G 网格，单格面积 ΔA=(L/G)²）
  u_i(x) = 格内物种 i 粒子数 / ΔA · kap；kap = u*·L²/N0（u*=1/(1+A+B)
      =0.3367）使每物种平均密度与 PDE 共存点重合，H、M 与 PDE 同单位。
  H_raw(t) = kap·max_i std_网格(u_i)（含泊松散粒地板）
  H_ded(t) = kap·max_i sqrt(max(0, var_i − ū_i/ΔA))（扣散粒地板；有限
      群体与 PDE 的 H 对比必须用去噪版，README 记因）
  M_s(t) = s 粒子计数；t_cross 等在驱动侧从序列求。

实现：numpy 向量化；周期均匀网格（cell=max(R,4)）每步建一次三物种共享
（同化查询＋到点重选目标同一批网格）；最近粒子＝3×3 邻域候选一次性
lexsort 取每 query 最近（正确按距离取近）。

纪律：只读 PDE 侧口径，不改 num/ 既有件；产物只落 num/ibm/。
"""
from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------- 邻居网格
class Grid:
    """周期均匀网格：build(pos) 重建，nearest_within(qpos,R) 批量最近。

    cell≥查询半径时 3×3 邻域覆盖全部候选；按距离取最近。"""

    def __init__(self, L: float, cell: float):
        self.L = L
        self.nc = max(int(L // cell), 2)
        self.cell = L / self.nc

    def build(self, pos: np.ndarray):
        nc = self.nc
        self.pos = pos
        if len(pos) == 0:
            self.counts = np.zeros(nc * nc, dtype=np.int64)
            self.starts = np.zeros(nc * nc + 1, dtype=np.int64)
            self.order = np.zeros(0, dtype=np.int64)
            return
        ic = np.minimum((pos * (nc / self.L)).astype(np.int64), nc - 1)
        flat = ic[:, 0] * nc + ic[:, 1]
        counts = np.bincount(flat, minlength=nc * nc)
        starts = np.zeros(nc * nc + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        self.counts, self.starts = counts, starts
        self.order = np.argsort(flat, kind="stable")

    def nearest_within(self, qpos: np.ndarray, R: float):
        """→ (idx, d2)：qpos 各自在集合内半径 R 的最近者；否则 (-1, inf)。"""
        L, nc = self.L, self.nc
        m = qpos.shape[0]
        idx = np.full(m, -1, dtype=np.int64)
        d2 = np.full(m, np.inf)
        if len(self.order) == 0 or m == 0:
            return idx, d2
        qc = np.minimum((qpos * (nc / L)).astype(np.int64), nc - 1)
        slots, dds, cands = [], [], []
        R2 = R * R
        for ox in (-1, 0, 1):
            cx = (qc[:, 0] + ox) % nc
            for oy in (-1, 0, 1):
                flat = cx * nc + (qc[:, 1] + oy) % nc
                cnt = self.counts[flat]
                hit = np.nonzero(cnt)[0]
                if len(hit) == 0:
                    continue
                ch = cnt[hit]
                total = int(ch.sum())
                slot = hit.repeat(ch)
                inner = np.arange(total) - np.repeat(np.cumsum(ch) - ch, ch)
                cand = self.order[self.starts[flat][hit].repeat(ch) + inner]
                d = qpos[slot] - self.pos[cand]
                d -= L * np.round(d / L)
                dd = (d * d).sum(1)
                keep = dd < R2
                if keep.any():
                    slots.append(slot[keep])
                    dds.append(dd[keep])
                    cands.append(cand[keep])
        if slots:
            s = np.concatenate(slots)
            dd = np.concatenate(dds)
            cd = np.concatenate(cands)
            order = np.lexsort((dd, s))       # 每 slot 距离升序，取首个
            s2, dd2, cd2 = s[order], dd[order], cd[order]
            first = np.ones(len(s2), dtype=bool)
            first[1:] = s2[1:] != s2[:-1]
            idx[s2[first]] = cd2[first]
            d2[s2[first]] = dd2[first]
        return idx, d2


# ---------------------------------------------------------------- 模型主体
class IBM:
    def __init__(self, N0: int = 500, L: float = 128.0, seed: int = 1,
                 v_chase: float = 1.0, v_flee: float = 1.0, D: float = 1.0,
                 gamma: float = 0.5, r_a: float = 1.2, R: float = 10.0,
                 tau_ret: float = 5.0, dt: float = 0.05,
                 c_ctrl: float = 0.0, bnd_frac: float = 0.06,
                 bnd_amp: float = 1.0, AB: tuple = (0.99, 0.97),
                 G: int = 16):
        self.N0, self.L, self.dt = N0, L, dt
        self.vc, self.vf, self.D = v_chase, v_flee, D
        self.gamma, self.r_a, self.R = gamma, r_a, R
        self.tau_ret = tau_ret
        self.c = c_ctrl
        self.bnd_w = bnd_frac * L
        self.bnd_amp = bnd_amp
        self.us = 1.0 / (1.0 + AB[0] + AB[1])
        self.G = G
        # 粒子→PDE 密度换算：kap·(N0/L²)=u* → kap=u*·L²/N0
        self.kap = self.us * L * L / N0
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.n = 3 * N0
        self.pos = rng.random((self.n, 2)) * L
        self.sp = np.repeat(np.arange(3, dtype=np.int8), N0)
        cell = max(R, 4.0)
        self.grid = {i: Grid(L, cell) for i in range(3)}
        # 细网格：同化只用 r_a 半径（≪R），粗网格 3×3 邻域候选爆炸（~380/查询）
        self.cellf = max(2.0 * r_a, 0.5)
        self.gridf = {i: Grid(L, self.cellf) for i in range(3)}
        self.m = {i: np.where(self.sp == i)[0] for i in range(3)}
        # 方向缓存：dir_prey=朝最近猎物单位向量；dir_pred=朝最近捕食者
        self.dir_prey = np.zeros((self.n, 2))
        self.dir_pred = np.zeros((self.n, 2))
        self.steps_since_ret = 10 ** 9            # 首步即重选
        self.t = 0.0
        self.vel = np.zeros((self.n, 2))          # 最近一步速度（诊断用）
        self.disp = np.zeros((self.n, 2))         # 最近一步位移＝vel·dt+噪声
        # EMA 位移（手性/涡量探针用）：不同格点间交叉关联可消单点噪声
        self.beta = 0.98
        self.ema = np.zeros((self.n, 2))

    def _rebuild_masks(self):
        self.m = {i: np.where(self.sp == i)[0] for i in range(3)}

    # ---------------- 一步
    def step(self):
        dt, L = self.dt, self.L
        # 细网格每步重建（同化用）；粗网格只在重选帧重建（目标搜索用）
        for g in range(3):
            self.gridf[g].build(self.pos[self.m[g]])
        need_ret = self.steps_since_ret * dt >= self.tau_ret
        if need_ret:
            for g in range(3):
                self.grid[g].build(self.pos[self.m[g]])
            self._retarget()
            self.steps_since_ret = 0
        self.steps_since_ret += 1
        # 速度：追猎物 − 逃捕食者（dir 均为"朝目标"，逃＝减负号）
        vel = self.vc * self.dir_prey - self.vf * self.dir_pred
        if self.c:
            vel[self.m[2]] += (self.c, 0.0)
        self.vel = vel
        noise = math.sqrt(2.0 * self.D * dt) * self.rng.standard_normal(
            (self.n, 2))
        self.disp = vel * dt + noise          # 未回绕步位移（涡量探针用，含噪声底）
        self.ema = self.beta * self.ema + (1.0 - self.beta) * self.disp
        newpos = (self.pos + self.disp) % L
        # 同化（当前位置网格；本步内允许级联转换——近似记账 README）
        if self.gamma > 0:
            pa = 1.0 - math.exp(-self.gamma * dt)
            for g in range(3):
                h = (g + 1) % 3
                gm, hm = self.m[g], self.m[h]
                if len(gm) == 0 or len(hm) == 0:
                    continue
                nn, _ = self.gridf[h].nearest_within(self.pos[gm], self.r_a)
                hit = nn >= 0
                if not hit.any():
                    continue
                conv = self.rng.random(int(hit.sum())) < pa
                if conv.any():
                    self.sp[hm[nn[hit][conv]]] = g
        # 控制清除带（只作用 s）
        alive = np.ones(self.n, dtype=bool)
        if self.c:
            ms = self.m[2]
            if len(ms):
                x = self.pos[ms, 0]
                wb = self.bnd_w
                inb = np.nonzero(x < wb)[0]
                if len(inb):
                    prof = ((wb - x[inb]) / wb) ** 2
                    pkill = 1.0 - np.exp(-self.bnd_amp * abs(self.c)
                                         * prof * dt)
                    rem = self.rng.random(len(inb)) < pkill
                    alive[ms[inb[rem]]] = False
        # 提交：位置更新＋移除（dir/ema 行同步过滤，防错位）
        self.pos = newpos[alive]
        self.sp = self.sp[alive]
        self.dir_prey = self.dir_prey[alive]
        self.dir_pred = self.dir_pred[alive]
        self.ema = self.ema[alive]
        self.n = int(alive.sum())
        self.t += dt
        self._rebuild_masks()

    # ---------------- 目标重选（每 τ_ret；用 step 建好的网格）
    def _retarget(self):
        for g in range(3):
            prey, pred = (g + 1) % 3, (g - 1) % 3
            gm = self.m[g]
            if len(gm) == 0:
                continue
            qp = self.pos[gm]
            ip, _ = self.grid[prey].nearest_within(qp, self.R)
            iq, _ = self.grid[pred].nearest_within(qp, self.R)
            self._set_dir(gm, ip, self.grid[prey].pos, self.dir_prey)
            self._set_dir(gm, iq, self.grid[pred].pos, self.dir_pred)

    def _set_dir(self, gidx, nn, ppos, outd):
        """outd[gidx] = 朝最近目标的单位向量；半径外/重合 → 0。"""
        outd[gidx] = 0.0
        ok = nn >= 0
        if not ok.any():
            return
        gi = gidx[ok]
        d = ppos[nn[ok]] - self.pos[gi]
        d -= self.L * np.round(d / self.L)
        nrm = np.sqrt((d * d).sum(1))
        good = nrm > 1e-12
        if good.any():
            outd[gi[good]] = d[good] / nrm[good][:, None]

    # ---------------- 观测
    def field(self):
        """→ cnt (3,G,G) 格计数。"""
        G = self.G
        cnt = np.zeros((3, G, G), dtype=np.int64)
        for g in range(3):
            p = self.pos[self.m[g]]
            if len(p):
                ic = np.minimum((p * (G / self.L)).astype(np.int64), G - 1)
                np.add.at(cnt[g], (ic[:, 0], ic[:, 1]), 1)
        return cnt

    def observe(self):
        """→ (H_raw[3], H_ded[3], 物种计数[3])；kap 换算后与 PDE 同单位。"""
        dA = (self.L / self.G) ** 2
        cnt = self.field()
        Hraw, Hded = [], []
        for g in range(3):
            u = cnt[g] / dA
            mean = u.mean()
            var = float(u.var())
            var_ded = max(0.0, var - mean / dA)
            Hraw.append(math.sqrt(var))
            Hded.append(math.sqrt(var_ded))
        return (self.kap * np.array(Hraw), self.kap * np.array(Hded),
                cnt.sum(axis=(1, 2)).astype(float))

    def _cell_velocity(self, Gd: int):
        """格点平均位移速度场 U(2,Gd,Gd)：EMA 位移 /(dt(1−β))。"""
        L = self.L
        V = np.zeros((2, Gd, Gd))
        W = np.zeros((Gd, Gd))
        if self.n == 0:
            return V, W
        ic = np.minimum((self.pos * (Gd / L)).astype(np.int64), Gd - 1)
        np.add.at(V[0], (ic[:, 0], ic[:, 1]), self.ema[:, 0])
        np.add.at(V[1], (ic[:, 0], ic[:, 1]), self.ema[:, 1])
        np.add.at(W, (ic[:, 0], ic[:, 1]), 1.0)
        scale = 1.0 / (self.dt * (1.0 - self.beta))
        Wm = np.maximum(W, 1.0)
        return V * scale / Wm, W

    def vorticity_stats(self, Gd: int = 16):
        """EMA 位移速度场 → 周期中心差旋度 ω。返回 (ω_rms, ω_absmean)。

        单点旋度含噪声底（粒子少时每格均值噪声大），只作粗看；
        旋转的严格判据用 chirality()（两点交叉关联，噪声相消）。"""
        V, W = self._cell_velocity(Gd)
        if self.n == 0:
            return 0.0, 0.0
        h = self.L / Gd
        dyVy = (np.roll(V[1], -1, 0) - np.roll(V[1], 1, 0)) / (2 * h)
        dxVx = (np.roll(V[0], -1, 1) - np.roll(V[0], 1, 1)) / (2 * h)
        w = dyVy - dxVx
        return float(np.sqrt((w * w).mean())), float(np.abs(w).mean())

    def chirality(self, Gd: int = 16):
        """两点手性 χ：χ_d = <U_x(r)U_y(r+d) − U_y(r)U_x(r+d)>，d=e_x,e_y。

        不同格点速度由不同粒子构成 → 各自布朗噪声互不相关，交叉关联里
        噪声一阶相消；镜像对称场 χ=0，同手性涡旋气 |χ|>0。返回 χ 与基线
        （|χ| 的空场估计＝同格自相关项，不含在内，故无需显式扣除）。"""
        V, W = self._cell_velocity(Gd)
        if self.n == 0:
            return 0.0
        chi = 0.0
        for axis in (0, 1):                    # d = e_x（轴1）, e_y（轴0）
            Up = np.roll(V, -1, axis)          # U(r+d)
            # ε_ab U_a(r) U_b(r+d)：ε_xy=+1 → Ux·Up_y − Uy·Up_x
            chi += float(np.mean(V[0] * Up[1] - V[1] * Up[0]))
        return chi / 2.0

    def pair_g(self, rmax=24.0, nb=12):
        """同种对关联函数 g(r)（r<rmax 的壳层计数/理想气预期）。

        g(r)>1 = 同种聚团（图案出现）；=1 均匀。返回 (rc, g)。"""
        L = self.L
        edges = np.linspace(0.0, rmax, nb + 1)
        rc = 0.5 * (edges[1:] + edges[:-1])
        dr = edges[1] - edges[0]
        g = np.zeros(nb)
        used = 0
        for gi in range(3):
            p = self.pos[self.m[gi]]
            n = len(p)
            if n < 20:
                continue
            hist = np.zeros(nb)
            step = max(1, int(math.ceil(n / 700.0)))  # 降采样控制开销
            for i in range(0, n, step):
                d = p[i + step:] - p[i]
                d -= L * np.round(d / L)
                dd = np.sqrt((d * d).sum(1))
                h, _ = np.histogram(dd, bins=edges)
                hist += h * 2.0          # 无序对计两次
            dens = n / (L * L)
            shell = 2 * np.pi * rc * dr
            ncount = n / step            # 实际充当 i 的粒子数
            # 理想气单个 i 的壳层期望计数 = n·shell/L²
            g += hist / ncount / (n * shell / (L * L))
            used += 1
        if used:
            g /= used
        return rc, g
