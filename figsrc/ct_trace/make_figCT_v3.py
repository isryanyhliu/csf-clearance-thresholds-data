# -*- coding: utf-8 -*-
"""figCT_v3 —— 受控 vs 未受控成对时间序列 + 控制量 c(t) 自身曲线（fig-control-trace 席，12-06）。

内容（调研/同题材写法套路_1206.md 标配四族缺件②③）：
  (a) H(t)/H0 受控（square 50/50, c_pk=2, Tp=100）vs 未受控 c≡0，同轴 log-y，
      ε=0.02 判据线 + T_reach=335 标记；
  (b) 同一受控算例的控制信号 c_x(t) 方波，灰带 = |c|≤c_max（c_max=2）；
  (c) 累计能耗 E(t)=∫_0^t|c|²dt，至 T_reach 实线、其后点线，端点标 E(T_reach)=738。

数据（零重跑，全现成日志；数字三元组见 _figct_work/ct数据账.md）：
  D:/AgentWork/20261203_paper博弈论/num/optimal3/points/p_zero.npz
  …/points/p_square_2_Tp100.npz            （t,H,M_s,… 801 采样，t=0..400 步 0.5）
  …/results_p3.csv 行 tag=zero / tag=square_2_Tp100（H0、t_reach02、E02、E_full）
  口径：alpha=0.98 D=1 N=128 L=128 dt=0.05 seed=1 IC=ic_spiral_pair(nspir=2,ramp=0.18)
        海绵 bnd 0.06/1.0，控制单轴 e_x，H=max_i std(u_i)，E 解析分段（run_pareto.py）。
  硬闸 npz↔csv 互账：H0 一致(<1e-4 相对)、npz 首穿与 csv t_reach02 差≤0.5(=采样距)、
  能量解析式@csv-T_reach 与 csv E02 差<0.5；FAIL exit 2。

形制（随 figs_work/make_pareto_v4.py 族）：画布 17cm 宽（页面折 k=0.31685，
main.tex width=.44\textwidth 口径 → 页面 6.59pt≥6.5），FAM=20.8pt；
DejaVu Serif+STIX，pdf.fonttype 42，Agg 无头，题注外置；布局＝2×2 gridspec：
a 通栏顶行、b/c 底行（20.8pt 下 1×3 面板过窄、注记必出闸，见 v1 设计注）。
五闸=label(含稠密线点 COVER)+TICK(跨面板)+TITLE+canvas CLIP，全过才落盘；拒覆写 exit 3。

v2 整改（v1 收卷前 300dpi 渲图亲验实锤，闸 PASS 仍漏网两处）：
  ①图例箱底缘压底行 x 刻度（b 的 400 被遮、c 的 200 被切）——canvas 高 13.2→14.8cm、
    gs bottom 0.235→0.285，刻度带与图例带彻底分层；
  ②panel a 受控曲线峰 H/H0=3.54（t=27.5）被 ylim=2.0 裁顶——npz 实测峰值后
    ylim 抬到 (0.004, 4.5)，零删数据。
v3 整改（v2 300dpi 裁块量测：legend 框 y∈[17.9,107.6]px@100dpi 与 b/c 面板 italic t 标签
  y∈[~93,121.9] 垂直带交叠，框缘与 t 字顶视觉近碰）：gs bottom 0.285→0.315 整幅轴区抬升，
  刻度带/标签带/图例带三层彻底分离；panel a ylim 顶部对峰 3.54 的余量由 3% 高抬到 9%
  （(0.004,4.5)→(0.004,7.0)，v2 峰值距顶 spine 仅 ~11px@300dpi，留史不遮但过近）。
产物：图/figCT_v1.{pdf,png@300dpi} + _figct_work/figCT_v3_work.png(150dpi)。
复现（本图）：python make_figCT_v3.py（本目录）。上游 npz 如需再生：
  cd D:/AgentWork/20261203_paper博弈论/num/optimal3 && python run_pareto.py --only zero && python run_pareto.py --only square_2_Tp100。
"""
import csv, math, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text
import matplotlib.patches

NUM = r"D:/AgentWork/20261203_paper博弈论"
CSV = os.path.join(NUM, "num/optimal3/results_p3.csv")
NPZ0 = os.path.join(NUM, "num/optimal3/points/p_zero.npz")
NPZS = os.path.join(NUM, "num/optimal3/points/p_square_2_Tp100.npz")
OUTDIR = r"D:/SYNC/mac-desktop/20261203_paper博弈论/图"
PDF = OUTDIR + "/figCT_v3.pdf"
PNG = OUTDIR + "/figCT_v3.png"
WORK = r"D:/SYNC/mac-desktop/20261203_paper博弈论/_figct_work/figCT_v3_work.png"
for p in (PDF, PNG):
    if os.path.exists(p):
        print("REFUSE-OVERWRITE (exit 3):", p); sys.exit(3)

FAM = 20.8
C_FREE = "#565656"   # 未受控＝中性灰（与 pareto v4 zero 处理同族）
C_CTL = "#E69F00"    # square 族色（与 fig_thm3_pareto_v4 一致）

# ---------------------------------------------------------------- 数据 + 互账闸
z = np.load(NPZ0); s = np.load(NPZS)
rows = {r["tag"]: r for r in csv.DictReader(open(CSV, encoding="utf-8"))}
r0, rs = rows["zero"], rows["square_2_Tp100"]
H0 = float(r0["H0"])
assert abs(float(rs["H0"]) - H0) / H0 < 1e-4, "npz↔csv H0 不一致"
assert abs(float(z["H"][0]) - H0) / H0 < 1e-4 and abs(float(s["H"][0]) - H0) / H0 < 1e-4, \
    "npz H(0) != csv H0"
T_REACH = float(rs["t_reach02"])                       # 334.5
E_REACH = float(rs["E02"])                             # 737.9
CPK, TP = float(rs["c_pk"]), float(rs["T_p"])          # 2.0, 100.0
EPS = 0.02                                             # run_pareto EPS_MAIN

def sq_ctrl(t):                                        # run_pareto.make_ctrl square 支路
    return CPK if (t % TP) < 0.5 * TP - 1e-12 else 0.0

def energy(t):                                         # run_pareto.energy_at square 支路
    n = math.floor(t / TP); rem = t - n * TP
    return CPK * CPK * (n * 0.5 * TP + min(rem, 0.5 * TP))

hit = np.where(s["H"] <= EPS * H0)[0]
assert len(hit) and abs(s["t"][hit[0]] - T_REACH) <= 0.5, "npz 首穿 != csv t_reach02"
assert abs(energy(T_REACH) - E_REACH) < 0.5, "能量解析式与 csv E02 失账"
print("[xcheck] PASS H0=%.7g T_reach=%.1f E=%.1f" % (H0, T_REACH, E_REACH))

Hf = s["H"] / H0

# ---------------------------------------------------------------- 画风（pareto v4 同族）
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": FAM, "axes.labelsize": FAM, "axes.titlesize": FAM,
    "xtick.labelsize": FAM, "ytick.labelsize": FAM, "legend.fontsize": FAM,
    "axes.linewidth": 0.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "lines.linewidth": 1.1, "axes.grid": False,
})

fig = plt.figure(figsize=(17.0 / 2.54, 14.8 / 2.54))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.66, wspace=0.5,
                      left=0.165, right=0.955, top=0.925, bottom=0.315)
axA = fig.add_subplot(gs[0, :])
axB = fig.add_subplot(gs[1, 0])
axC = fig.add_subplot(gs[1, 1])

# ---- panel a：H/H0 受控 vs 未受控（log-y）
axA.plot(z["t"], z["H"] / H0, ls="--", color=C_FREE, lw=1.2)
axA.plot(s["t"], Hf, "-", color=C_CTL, lw=1.5)
axA.axhline(EPS, ls=":", color="gray", lw=1.0)
axA.annotate(r"$\varepsilon H_0$", xy=(4, EPS), xytext=(0, 3),
             textcoords="offset points", fontsize=FAM, color="gray", ha="left", va="bottom")
axA.plot([T_REACH], [EPS], "o", ms=5.0, color="k", zorder=6)
axA.annotate(r"$T_{\rm reach}{=%.1f}$" % T_REACH, xy=(T_REACH, EPS),
             xytext=(-5, -2), textcoords="offset points", fontsize=FAM, ha="right", va="top")
axA.set_yscale("log"); axA.set_ylim(0.004, 7.0)
axA.set_yticks([0.01, 0.1, 1.0]); axA.set_yticklabels(["0.01", "0.1", "1"])
axA.minorticks_off()
axA.set_xlim(0, 400); axA.set_xticks([0, 200, 400])
axA.set_xlabel(r"$t$"); axA.set_ylabel(r"$H(t)/H_0$")
axA.set_title(r"$\mathbf{a}$   $H(t)/H_0$", pad=2)

# ---- panel b：c(t) 方波 + |c|<=c_max 带
tt = np.arange(0.0, 400.0 + 1e-9, 0.25)
ct = np.array([sq_ctrl(t) for t in tt])
axB.axhspan(-CPK, CPK, color="0.75", alpha=0.45, zorder=0)
axB.axhline(CPK, ls=":", color="gray", lw=1.0); axB.axhline(-CPK, ls=":", color="gray", lw=1.0)
axB.plot(tt, ct, "-", color=C_CTL, lw=1.5, zorder=4)
axB.set_xlim(0, 400); axB.set_xticks([0, 200, 400])
axB.set_ylim(-2.75, 2.75); axB.set_yticks([-2, 0, 2])
axB.set_xlabel(r"$t$"); axB.set_ylabel(r"$c_x(t)$")
axB.set_title(r"$\mathbf{b}$   $c(t)$", pad=2)

# ---- panel c：累计能耗 E(t)
mm = tt <= T_REACH
yc = np.array([energy(t) for t in tt])
axC.plot(tt[mm], yc[mm], "-", color=C_CTL, lw=1.5)
axC.plot(tt[~mm], yc[~mm], ":", color=C_CTL, lw=1.3, alpha=0.55)
axC.plot([T_REACH], [E_REACH], "o", ms=5.0, color="k", zorder=6)
axC.annotate(r"$E{=}%d$" % round(E_REACH), xy=(T_REACH, E_REACH),
             xytext=(0.06, 0.86), textcoords="axes fraction", fontsize=FAM,
             ha="left", va="top", arrowprops=dict(arrowstyle="-", lw=0.8, color="k"))
axC.set_xlim(0, 400); axC.set_xticks([0, 200, 400])
axC.set_ylim(0, 880); axC.set_yticks([0, 400])
axC.set_xlabel(r"$t$"); axC.set_ylabel(r"$E(t)$")
axC.set_title(r"$\mathbf{c}$   $E(t)=\int_0^t|c|^2\,dt$", pad=2)

band = matplotlib.patches.Patch(facecolor="0.75", alpha=0.45, label=r"band $|c|\leq c_{\max}$")
fig.legend([axA.get_lines()[0], axA.get_lines()[1], band],
           ["uncontrolled", "controlled", band.get_label()],
           loc="lower center", bbox_to_anchor=(0.5, 0.006), ncol=2, framealpha=1.0,
           handletextpad=0.35, handlelength=1.1, borderpad=0.3, columnspacing=0.9)

# ---------------------------------------------------------------- 五闸（pareto v4 族，COVER 扩稠密线点）
def label_gate(fig, axs):
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); bad = []
    base = matplotlib.text.Text.get_window_extent
    for ax in axs:
        texts = [t for t in ax.texts if isinstance(t, matplotlib.text.Annotation)]
        boxes = [(t.get_text(), base(t, rend)) for t in texts]
        pts = []
        for ln in ax.lines:
            d = ln.get_data()
            if len(d[0]) == 0:
                continue
            pts += [ax.transData.transform(p) for p in zip(*d)]
        ab = ax.get_window_extent(rend)
        for i, (ti, bi) in enumerate(boxes):
            if bi.x0 < ab.x0 - 1 or bi.x1 > ab.x1 + 1 or bi.y0 < ab.y0 - 1 or bi.y1 > ab.y1 + 1:
                bad.append("OUT-OF-AXES %r" % ti)
            for x, y in pts:
                if bi.x0 - 1 < x < bi.x1 + 1 and bi.y0 - 1 < y < bi.y1 + 1:
                    bad.append("COVER-POINT %r" % ti); break
            for j in range(i + 1, len(boxes)):
                if ti != boxes[j][0] and bi.overlaps(boxes[j][1]):
                    bad.append("OVERLAP %r<->%r" % (ti, boxes[j][0]))
    return bad

def tick_gate(fig):
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); bad = []
    tl = []
    for ax in fig.axes:
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if t.get_visible() and t.get_text():
                tl.append((t.get_text(), t.get_window_extent(rend)))
    for i in range(len(tl)):
        for j in range(i + 1, len(tl)):
            if tl[i][1].overlaps(tl[j][1]):
                bad.append("TICK-OVERLAP %r<->%r" % (tl[i][0], tl[j][0]))
    for ax in fig.axes:
        if not ax.xaxis.label.get_text():
            continue
        bx = ax.xaxis.label.get_window_extent(rend)
        for t in ax.get_xticklabels():
            if t.get_visible() and t.get_text() and bx.overlaps(t.get_window_extent(rend)):
                bad.append("XLABEL-OVER-TICK"); break
    return bad

def title_gate(fig, axs):
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); bad = []
    heads = []
    for ax in axs:
        heads.append(("title " + ax.get_title()[:16], ax.title.get_window_extent(rend)))
        for t in ax.texts:
            if t.get_text() and not isinstance(t, matplotlib.text.Annotation):
                heads.append(("panel " + t.get_text(), t.get_window_extent(rend)))
    others = []
    for ax in axs:
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if t.get_visible() and t.get_text():
                others.append((t.get_text(), t.get_window_extent(rend)))
        others.append(("xlabel", ax.xaxis.label.get_window_extent(rend)))
        others.append(("ylabel", ax.yaxis.label.get_window_extent(rend)))
    for fl in fig.legends:
        others.append(("FIG-LEGEND", fl.get_window_extent(rend)))
    for hn, hb in heads:
        for on, ob in others:
            if hb.overlaps(ob):
                bad.append("TITLE-OVERLAP %r <-> %r" % (hn, on))
    return bad

def canvas_clip_gate(fig):
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height(); bad = []
    items = [(ax.get_title() or "title", ax.title) for ax in fig.axes]
    items += [(t.get_text(), t) for t in fig.texts]
    for ax in fig.axes:
        items += [(t.get_text(), t) for t in ax.texts]
        items += [(str(t.get_text()), t) for t in ax.get_xticklabels() + ax.get_yticklabels()]
        items += [(ax.get_xlabel(), ax.xaxis.label), (ax.get_ylabel(), ax.yaxis.label)]
    for leg in fig.legends:
        items.append(("FIG-LEGEND", leg))
    for name, t in items:
        try:
            bb = t.get_window_extent(rend)
        except Exception:
            continue
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W - 0.5 or bb.y1 > H - 0.5:
            bad.append("CLIP %r (%.1f,%.1f,%.1f,%.1f) canvas=%dx%d"
                       % (name[:24], bb.x0, bb.y0, bb.x1, bb.y1, W, H))
    return bad

gate = label_gate(fig, fig.axes) + tick_gate(fig) + title_gate(fig, fig.axes) + canvas_clip_gate(fig)
os.makedirs(os.path.dirname(WORK), exist_ok=True)
print("[gate]", "PASS" if not gate else "FAIL %d" % len(gate))
for b in gate:
    print("  [gate]", b)
if gate:
    fig.savefig(WORK, dpi=150)
    print("GATE FAIL -> work png only, no deliverable"); sys.exit(2)
fig.savefig(PDF); fig.savefig(PNG, dpi=300); fig.savefig(WORK, dpi=150)
print("saved", PDF, os.path.getsize(PDF), "|", PNG, os.path.getsize(PNG))
plt.close("all")
