# V45 Research Plan — Planned vs Execution vs Actual Results

**Date:** 2026-11-26  
**Competition:** Playground Series S6E11 — Predicting Credit Card Fraud  
**Public tip (frozen):** **0.95726** (monya1 / C1 / C3)  
**OOF ruler:** `z_modern_pub+Zr` = **0.952652**  
**Policy:** `NO_SUBMIT=True` unless nested KEEP (`ΔAUC ≥ +5e-5`, `pos ≥ 4/5`)  
**Submissions from V45 research:** **0** (no KEEP cleared)  
**GPU pods:** **0**

---

## 1. Executive verdict

| Question | Answer |
|----------|--------|
| Did V45 beat the OOF ruler? | **No.** Best Day-2/3 logit-fuse ≈ **−2.5e-5** (HPR). |
| Did V45 justify a Kaggle submit? | **No.** Gate never cleared. |
| Did the plan’s scientific shift happen? | **Partially.** Diagnostics + LLR/HPR/copula/subtype/domain/MoE were run; Days 4 packaging skipped (nothing to package). |
| Main empirical lesson | New inductive biases on the 24-feature competition table remain **spanned or harmful** when fused into the locked modern stack; public 0.95726 tip is still board-algebra, not OOF science. |

---

## 2. Plan overview (what was proposed)

The V45 brief argued the project had hit an **ensemble / public-algebra plateau**, and recommended shifting to:

1. Class-conditional likelihood ratios (Fraud-LLR)  
2. Hard-pair residual ranking (HPR)  
3. Latent fraud subtype mixtures  
4. Synthetic / orig20k distribution modeling  
5. Bayesian zones (not hard-zero)  
6. Conditional mixture of experts  
7. Private-safe validation discipline  
8. Copula dependence modeling  
9. Deprioritize LLM/BPE / public-board extrapolation  

**Stretch aspiration:** 0.958–0.960+ (research objective, not a forecast).  
**Day schedule:** Day1 diagnostics → Day2 HPR/LLR/copula → Day3 subtype/domain/MoE → Day4 confirm+package.

**KEEP policy (adopted):** nested ΔAUC ≥ **+5e-5**, ≥ **4/5** folds, tip frozen, no pods.

---

## 3. Execution matrix (planned → done → result)

### 3.1 Day 1 — Diagnostics, R1-A, zones

| Planned item | Executed? | Artifact | Actual result | vs plan |
|---|---|---|---|---|
| AUC error decomposition | **Yes** | `V45_AUC_ERROR_DECOMPOSITION.md` | Pair error **4.74%**; fraud rank p50=**0.985**; hardest regimes **low_vel / low_risk** | Done as specified |
| R1-A smoothed univariate LLR | **Yes** | `out/v45_day1/r1a_*` | Standalone AUC **0.936**; fuse Δe5 **−55.2**, pos **0/5** | **KILL** (plan hoped ≥+5e-5) |
| Bayesian zone risk | **Yes** | Day1 status table | ZALL β-mean ≈ **2.6e-5**; rule-of-3 upper ≈ **7.7e-5**; soft≈hard Δe5 **+5.4** vs raw U | Soft zone ≠ new edge over hard `Zr` without fold-safe rediscovery |
| Independent confirmation holdout (R7) | **No** | — | Not carved (labels already used in modern stack history) | Deferred; acknowledged limitation |
| Submit | No | — | — | Correct |

**Day1 headline:** Decomposition succeeded and redirected focus to **low_vel misses**. Univariate LLR is not incremental to `z_modern`.

---

### 3.2 Day 2 — R2 HPR, R1-B/E, R8 copula

| Planned item | Executed? | Artifact | Actual result (best fuse) | vs plan |
|---|---|---|---|---|
| R2 Hard-pair ranking | **Yes** | `r2_hpr_*` | U-fuse **−96.6e-5**; logit-fuse **−2.47e-5** (pos 1/5) | Built; **failed KEEP** |
| R1-B conditional pairwise LLR | **Yes** | `r1b_*` | Logit-fuse **−3.88e-5** | Failed KEEP |
| R1-E uLSIF/KLIEP | **Proxy only** | `r1e_*` | Logistic decision LLR proxy; logit-fuse **−2.87e-5** | Not full RuLSIF/KLIEP; still failed |
| R8 Gaussian copula LLR | **Yes (diag cov path)** | `r8_*` | Dependence-term LLR; logit-fuse **−3.79e-5** | Failed KEEP |
| Ablation grid (pairs 8–64, Ridge/GAM/MLP…) | **Partial** | 12 pairs/pos, LR on diffs | Single config for speed | Under-ablated vs plan |
| Tip inject CSV | Staged only | `V45_C1_plus_day2_resid.csv` | 1−ρ_nz vs C1 = 0.50e-4 | **Not submitted** |
| Submit if score ↑ | Gate checked | — | No KEEP → **0 submits** | Correct discipline |

**Day2 headline:** Plan-faithful **logit fusion** (`z_cal + λh`) is far less destructive than U-space unit injection, but still **no positive OOF lift**.

---

### 3.3 Day 3 — Subtype, domain, conditional MoE

| Planned item | Executed? | Artifact | Actual result | vs plan |
|---|---|---|---|---|
| R3 subtype GMM mixture K=2,3,4 | **Yes** | `r3_subtype_*` | Best standalone AUC **0.776** (K=2); logit-fuse **−3.67e-5**, pos 0/5 | Signal exists alone; **not incremental** to modern |
| R4 orig20k domain prior LLR | **Yes** | `r4_domain_*` from `/tmp/.../orig20k.csv` (20k, 339 frauds) | Logit-fuse **−3.48e-5**, pos 0/5 | Prior alone doesn’t help modern stack |
| R6 conditional MoE | **Yes** | `r6_moe_*` | Direct MoE probs **−654e-5**; as residual **−5.1e-5** | Failed (over-blend / calibration mismatch) |
| Hierarchical α(x) domain blend | **Partial** | Fixed α via λ grid | No learned α(x) field | Simplified |
| Submit | No | — | — | Correct |

**Day3 headline:** Generative subtype score is real (**0.78 AUC**) but already subsumed by the modern bank for ranking fusion purposes.

---

### 3.4 Day 4 — Nested confirmation & packaging

| Planned item | Executed? | Why |
|---|---|---|
| Locked confirmation holdout | **No** | No KEEP candidate to confirm |
| Private stress / adversarial validation suite | **No** | Deferred; no finalist |
| Qualified finalist packaging | **No** | Nothing passed KEEP |
| Public submit | **No** | Explicit gate |

---

### 3.5 Portfolio items not run (or only lightly)

| Rank / ID | Direction | Status | Note |
|-----------|-----------|--------|------|
| R1-C TAN | Tree-augmented NB | Not run | Day2 time box |
| R1-D/F richer mixtures | Copula+mixture variants | Partial via R3/R8 | |
| R1-G LLR residual fusion bank-wide | Not beyond fuse grids | | |
| R5 fold-safe zone rediscovery | Not run | Used public zone recipe only | |
| R7 Ladder / adversarial CV | Not run | | |
| R8 Student-t / vine | Not run | Gaussian only | |
| R9 TabPFN local | Not run | Correctly deprioritized | |
| Qwen / BPE revisit | Skipped | Per plan | |
| Public-board α continuation | Skipped | Per plan | |

---

## 4. Results scoreboard (all measured arms)

Baseline for Δ: **`z_modern_pub+Zr` OOF = 0.952652**.

| Phase | Arm | Standalone AUC (if any) | Best Δe5 vs baseline | pos/5 | KEEP |
|------:|-----|------------------------:|---------------------:|------:|:----:|
| 1 | R1-A univariate LLR | 0.93616 | −55.17 (U-fuse) | 0 | ❌ |
| 1 | Hard Zr vs raw | — | **+5.36** (raw→Zr) | — | n/a (already in ruler) |
| 2 | R2 HPR | — | **−2.47** (logit) | 1 | ❌ |
| 2 | R1-E uLSIF proxy | — | −2.87 | 1 | ❌ |
| 2 | R8 copula | — | −3.79 | 1 | ❌ |
| 2 | R1-B cond LLR | — | −3.88 | 0 | ❌ |
| 2 | HPR @ low_vel only | — | −3.21 | 0 | ❌ |
| 3 | R3 subtype K=2 | **0.77581** | −3.67 | 0 | ❌ |
| 3 | R4 orig20k domain | — | −3.48 | 0 | ❌ |
| 3 | R6 MoE (prob) | — | −654.4 | 0 | ❌ |
| 3 | R6 MoE as resid | — | −5.10 | 0 | ❌ |

**Best V45 attempt:** R2 HPR logit-fuse **−2.47e-5** — still below zero, far from +5e-5.

---

## 5. Planned vs actual outcomes (strategic)

| Plan claim / hope | Actual evidence |
|-------------------|-----------------|
| Generative LLR is a new axis vs trees/nets | Axes exist (R1/R3/R8 standalone structure) but **no positive incremental OOF** on modern |
| HPR repairs hard pairs → AUC↑ | Implemented; fuse slightly less bad than U-injection; **still negative** |
| Orig20k as statistical prior helps | Domain LLR fuse **negative** at small λ |
| Soft Bayesian zones safer than hard zero | Nested soft demote ≈ hard Zr; no new KEEP |
| Conditional MoE recovers discarded experts | MoE **hurt** badly when outputting raw blend probs |
| Stretch 0.958–0.960 | **Not approached** on OOF; public tip unchanged |
| Prefer independent private-safe champion | No candidate cleared gates to become one |
| Maintain NO_SUBMIT / 0 pods | **Honored** |

---

## 6. Diagnostics that *did* work (value retained)

From `V45_AUC_ERROR_DECOMPOSITION.md`:

1. **~4.74%** of PN pairs remain wrong under `z_modern` — headroom exists mathematically.  
2. **98.9%** of frauds already rank above median; misses are rare **low_vel / low_risk** specialists.  
3. Public−OOF gap **0.004608** is still **not** proof of OOF overfit alone (different populations).  
4. Hard zones contribute **~+5e-5** OOF vs raw modern — small but real for the ruler.  
5. Process discipline (KEEP, no panic submit) prevented burning quota on negative science.

---

## 7. Why execution didn’t convert to score

| Hypothesis | Support |
|------------|---------|
| Modern stack already spans 24-col generative structure | Strong: all fuses ≤0 at tiny λ |
| Pair/HPR signal overlaps bank ranking | Strong: HPR near-flat then negative |
| Orig20k ≠ competition conditional fraud mechanism | Supported by R4 fuse failure |
| MoE without careful calibration destroys ranks | Supported by −654e-5 |
| Public tip is board algebra; OOF science ≠ LB move | Consistent with V44 C1/C3 ΔLB=0 |

---

## 8. Submissions & tip status

| Item | Status |
|------|--------|
| V45 research submits | **0** |
| Live public tip | **0.95726** |
| Quota (unchanged by V45) | Still **6/10** from post-C3 state (verify live if needed) |
| Held pre-V45: C4 / C3p5 | Still hold — V45 did **not** strengthen them |
| Quarantine C2 / C5 | Unchanged |

---

## 9. Gaps vs the written 4-day plan

| Gap | Severity | Suggested fix if continuing |
|-----|----------|-----------------------------|
| Full RuLSIF/KLIEP not implemented | Medium | Use basis expansion + unconstrained LSIF |
| HPR ablation grid incomplete | Medium | GAM correction; more pair budgets; evaluate full AUC always (done) |
| No fold-safe zone rediscovery (R5) | Medium | Discover zones inside train folds only |
| No R7 adversarial / locked holdout | High for private claims | Need protocol that doesn’t peek modern training labels |
| No Day4 finalist | Expected | Nothing to promote |
| MoE used probability head poorly | High for R6 | Stick to logit residual experts + tiny λ |

---

## 10. Recommendation

1. **Do not submit** V45 Day2/3 CSVs.  
2. Keep **C1** as simplest public twin of 0.95726.  
3. If research continues, prioritize **only**:  
   - fold-safe **hard-pair GAM** with locked confirmation protocol, or  
   - **feature-space specialists** strictly on low_vel∩low_risk with nested discovery,  
   not another global LLR/MoE pass.  
4. Treat further public-board α moves as **out of V45 scope** unless a new scored public file appears.

---

## 11. Artifact index

| Path | Role |
|------|------|
| `logs/v45/V45_AUC_ERROR_DECOMPOSITION.md` | Day1 diagnostic |
| `logs/v45/V45_DAY1_STATUS.md` | Day1 KEEP/KILL |
| `logs/v45/V45_DAY2_STATUS.md` | Day2 + logit retest |
| `logs/v45/V45_DAY2_RESULT.json` / `V45_DAY2_LOGIT_FUSE.json` | Metrics |
| `logs/v45/V45_DAY3_STATUS.md` / `V45_DAY3_RESULT.json` | Day3 metrics |
| `logs/v45/V45_PLAN_VS_EXECUTION_REPORT.md` | This document |
| `scripts/v45_day1_*.py`, `v45_day2_*.py`, `v45_day3_*.py` | Reproducers |
| `out/v45_day{1,2,3}/` | OOF/test arrays + staged CSV (unfired) |

---

*V45 research closed for this sprint cycle: plan partially executed, all incremental OOF gates failed, zero submissions.*
