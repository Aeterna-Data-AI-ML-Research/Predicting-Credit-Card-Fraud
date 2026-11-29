# V50.0 FINAL — Research Sprint & Final-2 Bank Report

**HARD STOP.** `NO_SUBMIT=True` locked after Step A. Step B: **$0.00**, **0 RunPod pods**.

---

## STEP A — Honest-CV Pick #2 (1 slot)

| Item | Value |
|------|-------|
| Pick #1 present | `sub1_areeb95794_pct100.csv` **59103659** public **0.95794** ✓ |
| Prior pure `z_modern_pub+Zr` / `z_sovereign_v0` submit? | **No** (tip Pick2 was areeb70+AG30, not honest CV) |
| Exported | `out/v50_final2/pick2_honest_cv_zmodern_Zr_095265.csv` |
| Rows / unique@12dp / NaN·Inf | **299,984** / **299,984** / **0** |
| OOF | **0.952652** (locked match) |
| `1 − ρ_nz` vs Pick #1 | **0.02659** |
| Submitted | **59113526** — message `v50 Pick2 Private Hedge: honest 5f CV z_modern_pub+Zr (OOF=0.952652, 0 board probing)` |
| Status / Public LB | **COMPLETE** / **0.95324** |

After this submit: **HARD LOCK `NO_SUBMIT=True`** for all subsequent work.

---

## STEP B — $0 Research Screens (DS patches applied)

Script: `scripts/v50_final/step_b_research_sprint.py`  
Scorecard: `logs/v50/V50_SCORECARD.json`  
Run log: `logs/v50/STEP_B_RUN.txt`

### Screen 1 — Late-Nov OOF bank harvest

- CLI: `kaggle kernels list --competition playground-series-s6e11 --sort-by dateRun` + `kaggle datasets list -s s6e11 --sort-by updated` → `logs/v50/SCREEN1_KERNELS.txt`, `SCREEN1_DATASETS.txt`.
- Remote late packs noted (not downloaded in $0 sprint): `sanikamal`, `monya1`, `sametsssx`, `next2060`, `xiffly`, `bizziberri`, …
- Authored locals: `busyaprime` TabM (solo **0.937** FAIL), `sameershaikh27` wide stack (hygiene FAIL disp/KS), `gaurav` TabPFN-3.5 250k **absent locally**, `amanatar` vaults not newly paired beyond prior bank.
- **Family collapse a priori** (solo ≥ 0.9485, `disp∈[0.92,1.08]`, `KS<0.015`) — **3 passers:**

| Family | Solo | disp | KS | Source |
|--------|------|------|-----|--------|
| **V_TabPFN35** | 0.948833 | 1.0213 | 0.0143 | sadamtorres `tabpfn_100k` |
| **V_TabM** | 0.948529 | 0.9906 | 0.0102 | `artifacts/realmlp_dig_*` |
| **V_EBM** | 0.949808 | 0.9911 | 0.0083 | `artifacts/ebm_dig_*` |

### Screen 2A — Matched-K `logmeanexp` (subtract `log K`)

| Model | K | best τ | solo | vs `z_sov` Δe-5 | vs `z_mod+Zr` Δe-5 |
|-------|---|--------|------|-----------------|---------------------|
| `l7_s2026_5f` | 10 | 0.25 | 0.949256 | **−299** | **−338** |
| `gpt2_med_4ep` | 4 | 0.25 | 0.948139 | **−414** | **−453** |

All τ ∈ {0.25,0.5,1,2}: **disp OK**; **0/5 folds** beat either base. **No Screen-2A passer** for Fortress.

### Screen 2B — Case-control 20k MPS Field-24

- Cache: `cache_compact.npz` (V=1372 matches `fold_0.pt` ntok=1401).
- Slice: **n=20,000** (pos=2337 + stratified negs); device=**mps**; K=2 antithetic.
- Pace 200 rows → **ETA=26.6 min > 15 min hard cap** → **`ABORT_ETA`**.
- **No Field-24 AUC / lift measured** → cannot justify GPU.

### Screen 3 — `Fortress_v50` (Platt + locked `z_modern_pub` anchor; linear LM↔tree interaction; **no** depth-3 tree)

- Pillars: `z_modern_pub`, `gpt2_med_4ep`, `l7_s2026_5f`, `delta_keyres` (delta1_v4 npy missing), Screen-1 family passers, `lm_tree_disagreement`.
- Method: **LR C=0.03** (beat Ridge α=500).
- OOF AUC **0.952207** vs base **0.952652** → **Δ = −31.9 e-5**, **pos=0/5**, sf=2/25, t25=−4.38.
- disp_raw=1.022, KS_raw=0.0121, `1−ρ_nz` vs Pick1=0.0295.
- Gate `≥ +5e-5` & `≥4/5` folds: **FAIL** → **`Fortress_v50_HOLD.csv` NOT staged**.

---

## Codex DS Reviewer (1-pass)

Session `01a22849-8b4a-7043-83df-4b7f468b8e6e` → `logs/v50/CODEX_V50_DS_REVIEW.txt`

**(a) No.** Do not replace Pick #2 with Fortress (not staged; −31.9e-5, 0/5 folds).

**(b) Lock Pick #1 + Pick #2 and finish.** Screen 2B aborted (ETA 26.6 min); no ≥+15e-5 Field-24 lift demonstrated → **no GPU run**.

---

## Final-2 bank (LOCKED)

| Slot | File | Ref | Public LB | Role |
|------|------|-----|-----------|------|
| #1 | `sub1_areeb95794_pct100.csv` | **59103659** | **0.95794** | Tip / public pin |
| #2 | `pick2_honest_cv_zmodern_Zr_095265.csv` | **59113526** | **0.95324** | Honest 5f CV private hedge (OOF 0.952652) |

**HARD STOP. NO_SUBMIT. $0.00. 0 pods.**
