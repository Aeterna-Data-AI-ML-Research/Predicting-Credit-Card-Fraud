# V55 Tip-Axis Execution Report — Final Day (2026-11-30)

**Constraint:** `$0` cloud / `0` pods / local only / exclude `._*`  
**Final-2 files not overwritten:** `59103659`, `59113526` (selection recommendation below)  
**Freeze:** ≥4h before deadline → **2026-11-30 19:59 UTC**

---

## 1. Executive verdict

Tip-refresh **worked**. Public pin moved from **0.95794 → 0.95799** (+5e-5).

| Ref | File | Public LB | Δ vs old pin |
|-----|------|-----------|--------------|
| **59142587** | `A_areeb95799_pct.csv` | **0.95799** | **+5e-5** |
| 59142593 | `B_areeb99_B2091_0.10pct.csv` | **0.95799** | +5e-5 |
| 59142596 | `D_areeb90_rish10.csv` | **0.95799** | +5e-5 |
| 59103659 | old Pick#1 `sub1_areeb95794_pct100.csv` | 0.95794 | 0 |
| 59113526 | Pick#2 honest CV | 0.95324 | — |
| 59141941 | I1_iter_best (earlier today) | 0.95293 | CV path; −31e-5 vs Pick#2 |

Ultra-dilute B2091 (0.10%) and tip–tip 90/10 **tied** the new tip — no further public lift, but also **no regression** (unlike prior 0.50% B2091 → 0.95793).

**Recommendation:** Select **`59142587`** as new Pick#1 (pure tip), keep **`59113526`** as Pick#2 private hedge. Do not promote I1/R4.

---

## 2. What was executed (mapped to suggestions)

### Suggestion 1 — Refresh the tip anchor

Pulled current high-claim public notebooks into `artifacts/public_notebooks_2026-11-30/`:

| Kernel | Claimed LB | Output used |
|--------|------------|-------------|
| `areebbb/s6e11-the-small-rank-shift-that-hit-0-95799` | **0.95799** | `submission.csv` |
| `rishabhbafnaiiitd/s6e11-beginner-to-sota-guide-lb-0-95798` | 0.95798 | `submission.csv` |
| `areebbb/...-lb-0-95782` (updated export) | same bytes as 0.95799 | `submission.csv` |
| `kalidenaiarys/s6e11-fraud-public-reference-and-holdout-blend` | — | `submission.csv` |
| `mathsonchain/s6e11-fraud-what-worked-what-didn-t` | — | `submission.csv` |

Local tip inventory vs old pin (`59103659`, avg-tie percentile of prior areeb 0.95794):

| Source | 1−ρ vs pin | Notes |
|--------|------------|-------|
| areeb 0.95799 raw/pct | 0.005253 | materially different ranking |
| rishabh 0.95798 pct | 0.005254 | near-clone of new areeb family |
| tarun AG 0.95762 | 0.001171 | older tip branch |
| B2091 clean | 0.057740 | orthogonal own residual |
| maths notebook | 0.041092 | farther from pin |

Applied the same **avg-tie percentile** recipe used for the old pin:
`U(x) = (rankdata(x, average) − 0.5) / n`.

Staged under `out/v55_tip_refresh/` and `submissions/tip_refresh_2026-11-30/`.

### Suggestion 2 — Ultra-dilute tip mixes (≤0.25%)

Built rank-space mixes on the **new** tip:

| Candidate | Recipe | Staged |
|-----------|--------|--------|
| `B_areeb99_B2091_0.10pct` | 99.90% areeb99 + 0.10% B2091 | submitted |
| `B_areeb99_B2091_0.15pct` | 99.85% / 0.15% | staged only |
| `B_areeb99_B2091_0.25pct` | 99.75% / 0.25% | staged only |
| `B_areeb99_tarun_0.10/0.25pct` | tip + tarun AG | staged only |
| `E_pin_B2091_0.10/0.25pct` | control on old pin | staged only |

Prior evidence: **0.50%** B2091 on old tip → **0.95793** (−1e-5).  
New result: **0.10%** B2091 on new tip → **0.95799** (tie; pin-safe).

### Suggestion 3 — Mine top-notebook mechanisms

From Areeb V32 notebook (claimed winner = middle-range disagreement shrink):

1. **Source stack** = earlier 0.95782 ranking + 98-model stack + smaller 34-model contribution.
2. **Winning correction:** subtract up to **16%** of the **clipped logit-rank gap** between the **0.95798 benchmark** and the **0.95794** file; correction strongest in the **middle of the active ranking**; **lowest 10.5%** of the source ranking preserved exactly.
3. Ablations on the same source: active-rank extrapolation **0.95798**, LM-tail residual **0.95796**, middle shrink **0.95799**.
4. Earlier ladder mechanics still in the notebook: capped logit-rank steps (e.g. 0.72× clipped gap), low-risk / zero-fraud zones, AG continuation, percentile recalibration.

Local mechanism probes (`C_middle_shrink_a08/16/24`) were staged as approximations; not submitted because the **exact hashed V32 `submission.csv`** was available and already claimed 0.95799 — submitting the authentic tip dominated reconstructing the shrink.

Board context: public notebooks top out near **~0.958**; competition LB leaders sit near **~0.970**. Those higher scores are not reproducible from the public notebook CSVs we could pull today.

---

## 3. Hygiene / integrity

All submitted CSVs: **299,984** rows, unique IDs aligned to `data/test.csv`, finite scores in (0,1) after percentile map, KS vs pin ≈ 0, disp ≈ 1.

| File | sha16 | unique@12dp |
|------|-------|-------------|
| A_areeb95799_pct | `faabc756db272efc` | 299984 |
| B_areeb99_B2091_0.10pct | `f7c45eeaac5299e0` | 299889 |
| D_areeb90_rish10 | `844f3a7a65727e9d` | 296471 |

---

## 4. Full staged candidate list

19 candidates written to `out/v55_tip_refresh/` (see `logs/v55_tip_refresh/STAGED_META.json`):

- **A_*** tip refreshes (areeb raw/pct, rishabh pct, n32/n34 artifacts, kaliden)
- **B_*** ultra-dilute B2091 / tarun on new tip
- **C_*** middle-shrink approximations (α ∈ {0.08, 0.16, 0.24})
- **D_*** tip–tip mixes (70/30, 90/10)
- **E_*** old-pin dilute controls

---

## 5. What did *not* help (context)

| Attempt | Result | Lesson |
|---------|--------|--------|
| I1_iter_best vs CV champ (+10e-5 OOF) | LB 0.95293 (−31e-5 vs Pick#2) | Clean OOF gains ≠ public tip gains |
| V54 architectures vs R4 | all Gate1 FAIL | No authentic new signal |
| Tip + hard Z1 / ZALL | tied 0.95794 | Zones already in tip upstream |
| Tip + 0.5% B2091 | 0.95793 | Own residual too loud |
| Tip + 0.1% B2091 (today) | tied 0.95799 | Dilute is pin-safe, not additive |

---

## 6. Portfolio / selection

| Slot | Current Final-2 | Recommended |
|------|-----------------|-------------|
| Pick#1 (public tip) | `59103659` @ 0.95794 | **`59142587` @ 0.95799** |
| Pick#2 (CV hedge) | `59113526` @ 0.95324 | **keep `59113526`** |

Do **not** select `59141941` (I1). Among the three new 0.95799 ties, prefer **pure tip** `59142587` over dilute/mix (least selection risk; residual/mix credit unproven).

---

## 7. Artifacts

| Path | Role |
|------|------|
| `artifacts/public_notebooks_2026-11-30/` | Downloaded tip notebooks + CSVs |
| `out/v55_tip_refresh/` | All staged candidates |
| `submissions/tip_refresh_2026-11-30/` | Submitted + high-priority copies |
| `logs/v55_tip_refresh/TIP_COMPARE.json` | Tip vs pin correlations |
| `logs/v55_tip_refresh/STAGED_META.json` | Full candidate metrics |
| `logs/v55_tip_refresh/SUBMIT_PLAN.json` | Pre-submit plan |
| `logs/v55_tip_refresh/PUBLIC_LB_RESULTS.json` | Scored results |
| `logs/v55_tip_refresh/DETAILED_REPORT.md` | This report |

---

## 8. Remaining headroom (honest)

- Public tip axis advanced **+5e-5** to **0.95799**. Further public notebook tips above that were **not** found as downloadable CSVs today.
- Gap to board leaders (~0.970) remains large and is outside the leak-free / public-notebook asset set available locally.
- Next EV before freeze (if any slots remain): only a **newer tip CSV claiming >0.95799**, or a **pin-safe** micro-edit that is hash-verified against a scored public recipe — not another CV residual hunt.
