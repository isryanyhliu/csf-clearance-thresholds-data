#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_cc.py -- cyclic(0.99,0.97) 常数 e_x 控制小扫（判据 v2: H=max_i std(u_i)，
征服=H 曾 <= max(0.02, 0.05 H0)）。单文件多任务（续单三扩展，求解器核心不动）：

  --task base    c∈{0,1,2,4,8} T=300 N=128         （原始五点，tag=Base，留史勿重跑）
  --task long    c=0 T=600/1200：自持性长跑＋尾段 lnH 斜率    （tag=Long600/Long1200）
  --task fine    c∈{0.1,0.25,0.5,0.75} T=300       （阈值加密，tag=Fine）
  --task order1  long600 → fine×4 → long1200（续单三①②一把梭）
  --task sea     N=256 螺旋海初值 c∈{0,0.5,1,2} T=600（分支 b1，tag=Sea256）
  --task a995    AB=(0.995,0.985) c∈{0,0.5,1,2} T=600 N=128（分支 b2，tag=A995）
  --task c0sense 螺旋海 IC c=0 T600 seed∈{1,2,3}（续单四敏感性，产物改写
                 ../spiralsea/：results_c0sense.csv（多 tail_slope 列）＋
                 c0sense_seed{s}.{npz,png}＋c0sense_H.png＋DONE_C0SENSE.txt）

增量落盘：每点算完立即 append results_cc.csv＋末态 png＋npz；phase 图每点重画
（读 csv 合并全部点）；长跑另出 cc_long_H.png 与 long_slope.txt。
冒烟：--only C [--quick] 走 *_smoke 隔离。
螺旋海初值：3×3 涡心、手性棋盘交替（总手性≈0）、相位场公式与 ic_spiral_pair 同
（θ=Σwθm/Σw, w=1/r；u_i=u*(1+ramp·cos(θ−i2π/3))），只把涡心从固定 2 心换成网格——
理据：多臂海给「低控制」更富的自组织储备，单对螺旋可能因域小早亡。
"""
import csv
import glob
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rps_control as R  # noqa: E402

N, L = 128, 128.0
ALPHA, D, DT, T_END = 0.7, 1.0, 0.05, 300.0
AB = (0.99, 0.97)
REC = 10
SNAP_EVERY = 120
CMAXS = [0.0, 1.0, 2.0, 4.0, 8.0]
CMAXS_FINE = [0.1, 0.25, 0.5, 0.75]
CSV = os.path.join(HERE, "results_cc.csv")
LOG = os.path.join(HERE, "log_cc.txt")
COLS = ["c_max", "H0", "minH", "t_cross", "thr", "conquered",
        "Ms_end_over_L2", "Mr_end", "Mp_end", "J_end", "maxN_dt", "wall_s", "tag"]


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def ensure_csv(path=None):
    """老 12 列 csv 迁移成 13 列（旧行 tag=Base）。"""
    path = path or CSV
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if rows and rows[0] == COLS:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for r in rows[1:]:
                w.writerow(r + ["Base"])
    else:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLS)


def read_rows(path=CSV):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ic_spiral_sea(n, l, ab, m=3, ramp=0.99, pitch=0.28, alpha=None,
                  seed=None, noise=0.0):
    """m×m 网格涡心、手性棋盘交替的螺旋海（相位场同 ic_spiral_pair 公式）。
    noise>0 时加 rng(seed) 高斯扰动（c0sense 敏感性用；Sea256 原行 noise=0 留档）。"""
    us = R._us_for(ALPHA if alpha is None else alpha, ab)
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, l, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    p = math.tan(pitch)
    theta = np.zeros((n, n))
    wsum = np.zeros((n, n))
    for kx in range(m):
        for ky in range(m):
            x0, y0 = (kx + 0.5) * l / m, (ky + 0.5) * l / m
            dx, dy = X - x0, Y - y0
            r2 = np.maximum(dx * dx + dy * dy, (l / n) ** 2)
            ch = 1.0 if (kx + ky) % 2 == 0 else -1.0
            tm = ch * np.arctan2(dy, dx) + p * 0.5 * np.log(r2 / (2.0 * l))
            w = 1.0 / np.sqrt(r2)
            theta += w * tm
            wsum += w
    theta /= np.maximum(wsum, 1e-12)
    u = np.empty((3, n, n))
    for i in range(3):
        u[i] = us * (1.0 + ramp * np.cos(theta - i * 2.0 * math.pi / 3.0))
    if noise > 0.0:
        u += (noise * us) * rng.standard_normal(u.shape)
        u = np.clip(u, 0.0, 1.0)
    return u


def make_ic(kind, n, l, ab, alpha=None, seed=None, noise=0.0):
    if kind == "sea":
        return ic_spiral_sea(n, l, ab, alpha=alpha, seed=seed, noise=noise)
    return R.ic_spiral_pair(n, l, alpha=ALPHA if alpha is None else alpha,
                            nspir=2, seed=1, ramp=0.99, pitch=0.28, Ab=ab)


def run_point(cmax, n=128, l=128.0, ab=AB, T=300.0, ic="pair", alpha=None,
              seed=None, noise=0.0):
    """与 solve()/run() 同步路径；加记 H(t)。alpha=None=沿用 cyclic ALPHA。"""
    a = ALPHA if alpha is None else alpha
    solver = R.RPSSolver(n, l, a, D, DT, 0.06, 1.0, False, Ab=ab)
    u0 = make_ic(ic, n, l, ab, alpha=alpha, seed=seed, noise=noise)
    ctrl = R.control_fn("none", 0.0) if cmax == 0.0 else \
        R.control_fn("const", cmax, (1.0, 0.0), 0.0)
    nsteps = int(round(T / DT))
    uh = solver._to_spec(u0, n)
    u = u0.copy()
    t = 0.0
    t0 = time.time()
    Hs, ts, Ms, Mr, Mp, J, maxN = [], [], [], [], [], [], 0.0
    cx, cy = [], []
    snaps, snap_t = [], []
    for k in range(nsteps + 1):
        if k % REC == 0:
            H = float(max(np.std(u[i]) for i in range(3)))
            h2 = (l / n) ** 2
            Hs.append(H)
            ts.append(t)
            Ms.append(float(u[2].sum()) * h2)
            Mr.append(float(u[0].sum()) * h2)
            Mp.append(float(u[1].sum()) * h2)
            J.append(max(float(u[0].max()), float(u[1].max())))
            ccx, ccy, _ = solver._centroid(np.clip(u[2], 0.0, None))
            cx.append(ccx)
            cy.append(ccy)
            maxN = max(maxN, float(np.abs(solver.reaction(u)).max()))
            if k % SNAP_EVERY == 0:
                snaps.append(u.copy())
                snap_t.append(t)
                snaps[:] = snaps[-4:]
                snap_t[:] = snap_t[-4:]
        if k == nsteps:
            break
        uh, u = solver.step(uh, u, t, ctrl)
        t += DT
    return dict(t=np.array(ts), H=np.array(Hs), Ms=np.array(Ms), Mr=np.array(Mr),
                Mp=np.array(Mp), J=np.array(J), cx=np.array(cx), cy=np.array(cy),
                maxN_dt=maxN * DT, wall=time.time() - t0,
                snaps=np.array(snaps), snap_t=np.array(snap_t), u_end=u)


def tail_slope(t, H, frac=0.4):
    """尾段 frac 拟 ln H = a·t + b，返回衰减速率 a（<0=缓坠，≈0=平台）。"""
    k = max(int(len(t) * frac), 4)
    tt, hh = t[-k:], H[-k:]
    msk = hh > 0
    if msk.sum() < 4:
        return float("nan")
    return float(np.polyfit(tt[msk], np.log(hh[msk]), 1)[0])


def render_end(res, cmax, out_png, prm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snaps, ts = res["snaps"], res["snap_t"]
    ns = len(snaps)
    fig, axes = plt.subplots(2, ns, figsize=(2.7 * ns, 5.6), squeeze=False)
    vmax = max(1.0, float(snaps.max()))
    for j in range(ns):
        u = snaps[j]
        axes[0, j].imshow(np.transpose(u, (1, 2, 0)), vmin=0, vmax=vmax,
                          extent=[0, prm["l"], prm["l"], 0])
        axes[0, j].set_title(f"t={ts[j]:.0f} RGB=r,p,s", fontsize=8)
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        axes[1, j].imshow(np.transpose(u[2]), cmap="Greys", vmin=0, vmax=vmax,
                          extent=[0, prm["l"], prm["l"], 0])
        axes[1, j].set_title(f"u_s t={ts[j]:.0f}", fontsize=8)
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
    mode = (f"sym a={prm['alpha']}" if prm.get("ab") is None
            else f"cyclic {tuple(round(v, 3) for v in prm['ab'])}")
    fig.suptitle(f"{mode} N={prm['n']} L={prm['l']:.0f} ic={prm['ic']} "
                 f"T={prm['T']:.0f} const e_x c_max={cmax}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def render_phase():
    """合并 results_cc.csv 全部点：T=300 主扫(Base+Fine)画圆、长跑(Long*)画方。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read_rows()
    main = [r for r in rows if r["tag"] in ("Base", "Fine")]
    longs = [r for r in rows if r["tag"].startswith("Long")]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for r in main:
        c = "tab:red" if r["conquered"] == "1" else "tab:green"
        ax.plot(float(r["c_max"]), float(r["minH"]), "o", color=c,
                label=None)
    for r in longs:
        c = "tab:red" if r["conquered"] == "1" else "tab:green"
        ax.plot(float(r["c_max"]), float(r["minH"]), "s", color=c, ms=8, mfc="none")
    h0 = float(main[0]["H0"]) if main else 0.233
    thr = max(0.02, 0.05 * h0)
    ax.axhline(thr, ls="--", color="gray", lw=1, label=f"threshold {thr:.3f}")
    ax.set_xscale("symlog", linthresh=0.08)
    ax.set_yscale("log")
    ax.set_xlabel("c_max (const e_x)")
    ax.set_ylabel("min H(t), log")
    ax.set_title("cyclic(0.99,0.97) N=128: minH vs c_max  "
                 "red=conquered green=survived\n"
                 "circles=T300 (Base+Fine), squares=T600/1200 long runs", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "cc_phase.png"), dpi=120)
    plt.close(fig)


def render_long_H():
    """长跑 H(t) 曲线（log y）：c=0 自持性的直接证据图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(HERE, "cc_cmax0_Long*.npz")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for fp in files:
        z = np.load(fp)
        tag = os.path.basename(fp).split("_", 2)[-1].replace(".npz", "")
        ax.plot(z["t"], z["H"], lw=1.2, label=tag)
    ax.axhline(0.02, ls="--", color="gray", lw=1, label="threshold 0.020")
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("H(t) = max_i std(u_i), log")
    ax.set_title("cyclic(0.99,0.97) N=128 c=0 self-sustainability", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "cc_long_H.png"), dpi=120)
    plt.close(fig)


def build(task):
    if task == "base":
        return [("Base", {"cmax": c}) for c in CMAXS]
    if task == "fine":
        return [("Fine", {"cmax": c}) for c in CMAXS_FINE]
    if task == "long":
        return [("Long600", {"cmax": 0.0, "T": 600.0}),
                ("Long1200", {"cmax": 0.0, "T": 1200.0})]
    if task == "order1":
        return ([("Long600", {"cmax": 0.0, "T": 600.0})] +
                [("Fine", {"cmax": c}) for c in CMAXS_FINE] +
                [("Long1200", {"cmax": 0.0, "T": 1200.0})])
    if task == "sea":
        return [("Sea256", {"cmax": c, "n": 256, "l": 256.0, "T": 600.0,
                            "ic": "sea"}) for c in (0.0, 0.5, 1.0, 2.0)]
    if task == "a995":
        return [("A995", {"cmax": c, "ab": (0.995, 0.985), "T": 600.0})
                for c in (0.0, 0.5, 1.0, 2.0)]
    if task == "c0sense":
        # 续单四：螺旋海设置（Sea256 同款 N=256/T600/c=0）的 seed 敏感性。
        # Sea256 原行是 noise=0 确定性 IC 无 seed——本批以 noise=0.05·u* 高斯扰动
        # 定义 seed（seed∈{1,2,3} 三跑同定义可比，seed=1 与 Sea256 原行不逐位同，如实报）。
        return [(f"C0S{s}", {"cmax": 0.0, "n": 256, "l": 256.0, "T": 600.0,
                             "ic": "sea", "seed": s, "noise": 0.05})
                for s in (1, 2, 3)]
    if task == "a98sym":
        # b2＝README 自持配方：sym α=0.98 N=256（基线 base_a098_spiral 同域同 IC，
        # T300 已坐实存续）→ T600 测 c 扰动下低 c 是否不征服。域必用 256：128² 下
        # 螺旋因曲率粗化早亡（本席 128² 实测），会混淆「控制征服 vs 域小自亡」。
        return [("A98sym", {"cmax": c, "ab": None, "alpha": 0.98, "T": 600.0,
                            "n": 256, "l": 256.0})
                for c in (0.0, 0.5, 1.0, 2.0)]
    if task == "bboth":
        return build("sea") + build("a98sym")
    raise SystemExit(f"unknown task {task}")


def render_sense_H(d):
    """c0sense 三 seed H(t) 叠图（log y）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for s in (1, 2, 3):
        fp = os.path.join(d, f"c0sense_seed{s}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        ax.plot(z["t"], z["H"], lw=1.2, label=f"seed={s}")
    ax.axhline(0.02, ls="--", color="gray", lw=1, label="threshold 0.020")
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("H(t) = max_i std(u_i), log")
    ax.set_title("spiral sea cyclic(0.99,0.97) N=256 c=0 T=600: seed sensitivity "
                 "(IC noise=0.05*u*)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "c0sense_H.png"), dpi=120)
    plt.close(fig)


def main():
    args = sys.argv[1:]

    def argval(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    task = argval("--task", "base")
    only = argval("--only")
    smoke = only is not None or "--quick" in args
    sense = task == "c0sense" and not smoke
    if sense:
        sense_dir = os.path.join(os.path.dirname(HERE), "spiralsea")
        os.makedirs(sense_dir, exist_ok=True)
        cols = COLS + ["seed", "tail_slope", "noise"]
        csvp = os.path.join(sense_dir, "results_c0sense.csv")
    else:
        cols = COLS
    if smoke:
        pts = [("Base", {"cmax": float(only), "T": 20.0 if "--quick" in args
                         else 300.0})]
        csvp = os.path.join(HERE, "results_cc_smoke.csv")
    else:
        pts = build(task)
        if not sense:
            csvp = CSV
    # 冒烟写独立 csv，产物名带 _smoke；正式跑写 results_cc.csv（sense 写 spiralsea/）
    ensure_csv(csvp) if not sense else None
    if sense:
        with open(csvp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(cols)
    for tag, p in pts:
        prm = dict(n=128, l=128.0, ab=AB, T=T_END, ic="pair")
        prm.update(p)
        cmax = prm["cmax"]
        log(f"[{tag}] point c_max={cmax} start (N={prm['n']} T={prm['T']})")
        res = run_point(cmax, n=prm["n"], l=prm["l"], ab=prm["ab"],
                        T=prm["T"], ic=prm["ic"], alpha=prm.get("alpha"),
                        seed=prm.get("seed"), noise=prm.get("noise", 0.0))
        H0 = float(res["H"][0])
        minH = float(res["H"].min())
        thr = max(0.02, 0.05 * H0)
        below = np.where(res["H"] <= thr)[0]
        t_cross = float(res["t"][below[0]]) if len(below) else ""
        conquered = 1 if len(below) else 0
        if sense:
            base = os.path.join(sense_dir, f"c0sense_seed{prm['seed']}")
        else:
            base = os.path.join(
                HERE, f"cc_cmax{cmax:g}" +
                ("" if (tag == "Base" and not smoke) else
                 ("_smoke" if smoke else f"_{tag}")))
        render_end(res, cmax, base.replace(".npz", "") + ".png", prm)
        np.savez_compressed(base + ".npz",
                            **{k: v for k, v in res.items() if k != "u_end"},
                            u_end=res["u_end"])
        row = dict(c_max=cmax, H0=round(H0, 6), minH=round(minH, 6),
                   t_cross=t_cross, thr=round(thr, 6), conquered=conquered,
                   Ms_end_over_L2=round(float(res["Ms"][-1]) / prm["l"] ** 2, 5),
                   Mr_end=round(float(res["Mr"][-1]), 1),
                   Mp_end=round(float(res["Mp"][-1]), 1),
                   J_end=round(float(res["J"][-1]), 4),
                   maxN_dt=round(float(res["maxN_dt"]), 3),
                   wall_s=round(float(res["wall"]), 1), tag=tag,
                   seed=prm.get("seed", ""),
                   tail_slope=(f"{tail_slope(res['t'], res['H']):.4e}"
                               if sense else ""),
                   noise=prm.get("noise", 0.0) if sense else "")
        with open(csvp, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[c] for c in cols])
        msg = (f"[{tag}] c_max={cmax} done: H0={H0:.4f} minH={minH:.4f} "
               f"cross={t_cross} Ms/L2={row['Ms_end_over_L2']} "
               f"wall={row['wall_s']}s")
        if sense:
            msg += f" tailSlope={row['tail_slope']}/unit"
            render_sense_H(sense_dir)
        if tag.startswith("Long") and not smoke:
            sl = tail_slope(res["t"], res["H"])
            nn = len(res["H"])
            q = [float(res["H"][min(nn - 1, int(nn * fr))]) for fr in (0.25, 0.5, 0.75, 1.0)]
            msg += (f" tailSlope={sl:.3e}/unit H@T/4,T/2,3T/4,T="
                    + ",".join(f"{v:.4f}" for v in q))
            with open(os.path.join(HERE, "long_slope.txt"), "a",
                      encoding="utf-8") as f:
                f.write(msg + "\n")
            render_long_H()
        log(msg)
        if not smoke and not sense:
            render_phase()
    if not smoke:
        done = os.path.join(sense_dir, "DONE_C0SENSE.txt") if sense else \
            os.path.join(HERE, f"DONE_CC_{task}.txt")
        with open(done, "w", encoding="ascii") as f:
            name = "DONE_C0SENSE" if sense else f"DONE_CC_{task}"
            f.write(name + " " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log(f"ALL DONE {task}" if not smoke else "SMOKE DONE")


if __name__ == "__main__":
    main()
