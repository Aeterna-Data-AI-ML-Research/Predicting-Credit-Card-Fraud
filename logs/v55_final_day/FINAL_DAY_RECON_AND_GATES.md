# S6E11 Final-Day Online Recon + Missed-Signal Gates

**When:** 2026-11-30 · **Spend:** `$0` / `0` pods · **AppleDouble:** excluded  
**Final-2 files untouched:** `59103659` (0.95794), `59113526` (0.95324 / OOF 0.952652)  
**Live public tip (already scored today):** `59142587` = **0.95799**  
**NO_SUBMIT research:** gates below. **1-slot auto-submit:** only if a clean beat was found → **none found → no submit**.

---

## STEP 1 — Live recon & G26 check

### Public tip lane (>0.95794)
| Source | Claimed / scored | Status |
|--------|------------------|--------|
| `areebbb/...-0-95799` | **0.95799** | Harvested + submitted as `59142587` |
| `rishabhbafnaiiitd/...-0-95798` | 0.95798 | Harvested; below tip |
| `namanchanana/...-0-9577` | ~0.9577 | Below tip |
| `goodpjw2008` board/LM | ≤0.95687 public nb | No new tip >0.95799 |
| `daoviet` / `malyshevdanil` / `sriram00777` | no new >0.95794 tip CSV | Monitored |

`n34_strong_middle` Codex follow-up → `59142751` **tied 0.95799** (no lift).

### Same-fold OOF+test assets
| Asset | Fold scheme | Local | Notes |
|-------|-------------|-------|-------|
| `masayakawamata/s6e11-tabpack-cpu-starter-predictions` | **fold_seed=42**, 5/5 folds | **Downloaded** | `oof_tabpack.csv` + `test_tabpack.csv` |
| `wguesdon/s6e11-tree-ensemble-predictions` | folds.csv **exact match** `SKF(5,shuffle,rs=42)` | **Downloaded** | 7 base + stack ref |
| `sameershaikh27` wide pool | nested winner OOF+subs | Already in `external/nov09_top3_recon/` | 1−ρ vs R4 ≈ 0.0022 (near-clone) |
| `queyrusi` digit CNN | kernel listed | Output pull attempted under `artifacts/v55_recon/` | Not used in stack (2D/CNN quarantine preference; no clean rs42 proof in time) |
| TabPack kernel `masayakawamata/s6e11-tabpack-cpu-starter` | seed 42 | Predictions used | Retrain skipped (saved OOF sufficient for gate) |

### G26 GPT-2 (`goodpjw2008/s6e11-target-first-gpt2-seed-2026`)
| File | Present |
|------|---------|
| `gpt2_s2026_oof_5fold.npy` | **YES** |
| `gpt2_s2026_test_f0.npy` | **YES** (Fold-0 only) |
| `gpt2_s2026_test_5fold.npy` | **NO** |

**Verdict:** Local stacks that paired G26 OOF with `test_f0` were **not** full 5-fold test-aligned. G26 excluded from today’s nested test blend (OOF-only diversity audit).

---

## STEP 2 — Wide-pool nested stack vs R4 (`0.952758`)

**Members (12):** TabPack, 8× wguesdon (incl. stack ref), sameer nested, champ_zr, iter_best(=R4).  
**Gates:** `1−ρ ∈ {0.004, 0.008, 0.015}` · methods: LOMO / LogReg / Ridge · outer SKF rs=42 · PCHIP test align.

| Recipe | Δe5 vs R4 | pos | sf | disp | KS | pass |
|--------|-----------|-----|----|------|----|------|
| wide_lomo_g0.004 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_logreg_g0.004 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_ridge_g0.004 | −0.52 | 0/5 | 7 | 1.000 | 0.000 | False |
| wide_lomo_g0.008 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_logreg_g0.008 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_ridge_g0.008 | −0.27 | 0/5 | 1 | 1.000 | 0.000 | False |
| wide_lomo_g0.015 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_logreg_g0.015 | +0.00 | 0/5 | 0 | 1.000 | 0.000 | False |
| wide_ridge_g0.015 | −0.19 | 0/5 | 2 | 1.000 | 0.000 | False |

**Best Honest-CV vs R4:** none ≥ +2e-5 with ≥4/5 folds.  
**Best Honest-CV vs champ `0.952652`:** still **R4 / I1 family** (OOF ≈ 0.952758); public I1 submit earlier today **0.95293** (worse than Pick2 LB 0.95324).

---

## STEP 3 — SCAN4 within-cohort `id` rank + `perm_null`

Protocol: `u=(rank+0.5)/n` **separately** on train and test; jittered ties; `KS(u_train,u_test)<0.005` required; residual LogReg on `L(R4)+u`; keep only if real beats perm_null and Δ≥+2e-5 with ≥4/5 folds.

| Cohort | KS_u | real Δe5 | null Δe5 | keep |
|--------|------|----------|----------|------|
| card_type+merchant_category+day_of_week+hour | 0.0046 | −0.16 | −0.57 | **False** |
| auth_method+channel+device_type | 0.0001 | −0.18 | +0.38 | **False** (null stronger) |

No SCAN4 candidate staged.

---

## STEP 4 — TabPack + LM weights

| Check | Result |
|-------|--------|
| `tabpackage` pip install | **OK** (0.0.1, ~1.5s) |
| Fold-0 canary vs R4[f0] | TabPack solo F0 **0.94184** vs R4 F0 **0.95187**; best blend **w=0** (Δe5=0) → **FAIL** |
| Full `TabPackClassifier` retrain | Skipped (published seed-42 OOF already gated; retrain would not beat F0 gate) |
| Local LM weights for 24-col per-field LLR | **`NO_LOCAL_LM_WEIGHTS`** for gpt2; qwen F0 `.pt` under `out/v43_fold0_qwen/ckpts/` exist but no wired per-field LLR extractor → **SKIP** |

---

## STEP 5 — Portfolio summary & submission plan

### Hygiene table (test)

| Candidate | Public / OOF | SHA-256 | unique@12 | 1−ρ Pick1 | 1−ρ Pick2 |
|-----------|--------------|---------|-----------|-----------|-----------|
| **Tip `59142587`** (recommended Pick#1) | **LB 0.95799** | see `CANDIDATE_HYGIENE.json` | 299984 | ~0.00525 | ~0.0266 |
| Old tip `59103659` | LB 0.95794 | (unchanged file) | 299984 | 0 | ~0.0224 |
| Pick2 `59113526` | LB 0.95324 / OOF 0.952652 | (unchanged) | 299984 | ~0.0224 | 0 |
| R4 HOLD (research) | OOF 0.952758 | `0f222e76…` | 299984 | ~0.0263 | ~0.0035 |

### Recommended Slot actions (of remaining daily submits)

| Slot | Action | Why |
|------|--------|-----|
| **Selection Pick#1** | Prefer **`59142587`** over `59103659` | +5e-5 public; file `59103659` left untouched |
| **Selection Pick#2** | Keep **`59113526`** | Best honest-CV LB hedge |
| **New Kaggle submit today** | **NONE** | No gate-pass CV lift; tip follow-ups already tied 0.95799 |

### Auto-submit decision (`NO_SUBMIT=False` if increase)

**No submit.** Conditions not met:
- Wide-pool / SCAN4 / TabPack: **0** candidates with Δ≥+2e-5 and ≥4/5 vs R4.
- Public tip: no unscored artifact claiming **>0.95799**.

---

## Artifacts

| Path | Role |
|------|------|
| `artifacts/v55_recon/` | TabPack + wguesdon downloads |
| `scripts/v55_final_day/recon_and_gates.py` | Gate runner |
| `logs/v55_final_day/GATES_RESULTS.json` | Machine-readable results |
| `logs/v55_final_day/GATES_RUN.log` | Console log |
| `logs/v55_final_day/CANDIDATE_HYGIENE.json` | SHA / ρ hygiene |
| `logs/v55_final_day/FINAL_DAY_RECON_AND_GATES.md` | This report |
