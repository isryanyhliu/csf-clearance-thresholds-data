# csf-clearance-thresholds-data

Public data-and-code archive for the CSF submission: numerical experiments of a
three-species cyclically-dominated (rock–paper–scissors) reactive–diffusion model
under single-species transport control (the "clearance threshold" study).

**Repository name:** `csf-clearance-thresholds-data` — fixed (owner ruling 2026-12-18).
**Licence:** CC-BY 4.0 (code + data) — fixed (owner ruling 2026-12-18);
Elsevier's standard data-availability wording accepts a public repository with DOI.

## Contents

| Path | What it is | Paper/SI correspondence |
|---|---|---|
| `rps_control.py` | The only solver dependency: ETDRK2 Fourier-spectral PDE solver, sponge layer, initial states, CLI | SI script inventory Table `tab:scripts` row 1 |
| `sweep/` | Baseline c_max scan (main grid + refine + 256² confirm), sweep driver v2, windowed-rate analyses | SI Tables `tab:t_scan_main`, `tab:t_scan_refine`, `tab:t_scan_dscale`, `tab:t_scan_long`, `tab:t_scan_ydir`; `tab:t_e1`, `tab:t_e2k`, `tab:t_e3fit` |
| `sweep/points/` | Per-point trajectory CSVs (Jtraj) for the legacy α=0.7 sweep family | — |
| `sweep/exp86/` | E1 window-rate, E2 size-scaling, E3 threshold-law analyses (read-only on sweep npz/csv) | SI Tables `tab:t_e1`, `tab:t_e2k`, `tab:t_e3fit` |
| `sweep/measure_sigma_us/` | Sponge-profile functionals and σ_b diagnostics | — |
| `cyclic_control/` | Cyclic (0.99, 0.97) spiral census, long windows, fine scan, sea-256, c0-sensitivity | SI Tables `tab:t_cc`, `tab:t_c0sense`; main §5.4 |
| `ibm/` | Individual-based particle model: cells, post-freeze switch test | SI Tables `tab:t_ibm`, `tab:t_switch`, `tab:t_switchacc` |
| `ibm/v2/` | Superseded IBM round (v2 criterion) kept for history | not cited |
| `optimal3/` | Intervention families and Pareto frontier | SI Table `tab:t_p3` |
| `thmres/` | Extinction-law refits (R2/R2b/R3), crossing test, window-rate probe | SI Tables `tab:t_r2b`, `tab:t_r3` |
| `mseed26/` | Multi-seed re-runs of the four certified spiral-sea points (certified-seed source) | main §SM3.8 five-seed spread claim |
| `spiralsea/` | Seed-sensitivity archive (c0sense results only) | SI Table `tab:t_c0sense` |
| `figsrc/ct_trace/` | Figure-generation scripts for the c–T trace panel | — |
| `README_num原库.md` | Original solver README (method, numerical recipe, self-tests) | — |

## Reproduction entry points

All entry points run with `python -X utf8` from this tree root. Environment:
Python 3.12, numpy (no scipy). Some plotting scripts also need matplotlib.

```bash
# Baseline scan (one row per c_max):
python -X utf8 sweep/sweep_driver_v2.py --cmax 0,0.25,0.5,1,1.5,2,3,4,6,8 --n 128 --l 128 --tend 300

# Cyclic census / sea-256 / c0-sensitivity:
python -X utf8 cyclic_control/run_cc.py --task sea
python -X utf8 cyclic_control/run_cc.py --task c0sense

# IBM cells + switch test:
python -X utf8 ibm/run_ibm.py sweep --n0 200 --seeds 1,2,3,4,5 --c 0,0.3,0.6,1.2
python -X utf8 ibm/switch_test.py

# Extinction-law refits:
python -X utf8 thmres/r2b_all.py
python -X utf8 thmres/r2345_resample.py

# Multi-seed certified-point re-runs:
bash mseed26/run_batch.sh          # or: python -X utf8 mseed26/mseed26_driver.py --point c0 --seed 1

# Analysis-only (reads existing npz/csv, no re-run):
python -X utf8 sweep/exp86/exp86_analyze.py
python -X utf8 ibm/analyze_ibm.py
```

Windows detached launchers (`sweep/run_main.ps1`, `cyclic_control/run_cc.ps1`,
`cyclic_control/run_cc.bat`) are kept for provenance; they reference the
original machine paths and are not required for reproduction.

## Data dictionary (key columns)

Common to most result CSVs:
- `c_max` / `c`: control amplitude (dimensionless, same units as PDE transport speed).
- `H0`, `minH`, `minH_ratio`: pattern-depth diagnostic `H(t) = max_i std_Ω(u_i(·,t))`;
  `minH_ratio = minH/H0`; baseline natural decay ratio ≈ 0.056.
- `t_cross` / `t_eps05/02/01`: first crossing time of the H-line thresholds
  (absolute 0.02 line, or ε·H0 with ε ∈ {0.05, 0.02, 0.01}).
- `Ms_final` / `Ms_end_over_L2` / `Ms_extinct`: s-species mass at end, normalized by L²;
  extinction line `Ms/L² ≤ 0.01`.
- `k_exp` / `k_eff`: wall-clearance rate; `eta_est = k_exp·L/(4|c|)` throughput fraction.
- `J`, `J_end`: order parameter (mean density).
- `Mr_end`, `Mp_end`, `Mtot_end`: species masses (IBM side normalized by N₀).
- `seed`, `noise`: random seed and IC-perturbation amplitude (noise = 0.05·u* defines seed).
- `wall_s`: wall-clock seconds per run (single core).

Per-file specifics:
- `sweep/results_v2.csv`: one row per (c_max, family) sweep point; includes tag
  (main/refine/check256/Dscale/e_x/e_y/ey/long/a06/a07/a08/a98/hi256).
- `cyclic_control/results_cc.csv`: one row per cyclic run; tag column groups
  Base/Fine/Long600/Long1200/Sea256/A98sym.
- `ibm/results_ibm.csv`: merged 80-run cell table (4 N₀ × 4 c × 5 seeds);
  `results_ibm_v3n*.csv` are the per-N₀ raw cells; `results_switch.csv` is the
  post-freeze switch test.
- `optimal3/results_p3.csv`: 19-row intervention-family table (const/zero/duty/
  reverse families), energy columns E05/E02/E01/E_full.
- `thmres/R2b_fit.csv`: six-point extinction-law fit with residuals; the 3pt row
  is a superseded over-fit kept for the reconciliation ledger.
- `mseed26/mseed_results.csv`: 20 rows = 4 certified points × 5 seeds.
- `spiralsea/results_c0sense.csv`: c=0 seed-sensitivity runs (seeds 1–3).

## What is NOT in this archive

- Raw `.npz` trajectory archives (~380 MB across 300+ files): regenerable by
  re-running the entry scripts; one representative npz is kept only where the
  analysis scripts read it in place (`sweep/measure_sigma_us/sigma_field.npz`).
- PNG figures and run logs (`*_run.log`, `DONE_*.txt`, `batch.log`): process
  artifacts, excluded by policy.
- 代码论文互账_1204.md (internal code↔paper reconciliation ledger): NOT part of
  the public archive — it cites internal line numbers; any residual copy in the
  repo must be removed (owner ruling 2026-12-18).
- `__pycache__`, `*.pyc`, `*.bak`: excluded.
- Machine-specific Windows launcher paths (see note above).

## Provenance

Packed 2026-12-18 from the working numerical-experiment tree
(`D:\SYNC\mac-desktop\00100010_Paper\20261203_paper博弈论\数值实验\`),
read-only copy; source tree untouched.

## Suggested publication path

1. **Zenodo** (recommended): reserve a DOI, upload the archive. Zenodo's
   concept-DOI + version-DOI pattern fits the Data-availability wording
   ("upon acceptance a public repository … will be deposited, with a DOI
   cited in the reference list") and is the standard Elsevier route.
2. **GitHub**: publish the repo for code review; mirror the release to Zenodo
   for the DOI. GitHub alone does not mint a DOI, so the SI sentence would
   need rewording if GitHub-only.

## Owner decisions (ruling 2026-12-18 — finalized)

- Repository name: `csf-clearance-thresholds-data` — fixed.
- Licence: CC-BY 4.0 (code + data) — fixed.
- Internal reconciliation ledger (`代码论文互账_1204.md`): not in the public
  archive (internal line-number citations); any residual file in the repo
  must be removed.
- Still open (submission logistics only): push account / organization
  (GitHub) and Zenodo upload owner.
