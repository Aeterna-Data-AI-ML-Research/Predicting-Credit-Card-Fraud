# V44 C3 LIVE + Phase 2 Report

**STRICT: Phase2 `NO_SUBMIT=True` · 0 GPU pods · quota locked 6/10 after C3. HARD STOP.**

## STEP A — C3 fire

### Pre-flight
- SHA-256: `6489ce11c4c295bf28c2a1c0e05a7a6dda321ab88e2fb13c8aba0b060213ed4e`
- rows=299984 · unique@12dp=299984 · 0 NaN/Inf · ids match sample
- ZALL=16730 strictly in `[0, 16730/N]` · Spearman vs C1 on ZALL ≈ 0.99935
- `1 − ρ_nz vs C1` = **0.4280085e-4**

### C3 formula
```
v4_u2 = U(AG) + 0.65*(U(AG)-U(A4))
r_top_u2 = 0.5*U(DEN+eps*AG) + 0.5*v4_u2
extr = r_top_u2 + α*(r_top_u2 - U(A4))     # α≈0.135546 → t_nz≈61.68e-4 vs AC
q = tanh(logit(U(extr))/12)*12               # logit-damped; no hard [0,1] clips
C3 = U(expit(q) - 2*ZALL*(max-min+1))
```

### Live LB
| | |
|---|---|
| ref | `58939384` |
| status | **COMPLETE** |
| **LB_C3** | **0.95726** |
| **ΔLB vs 0.95726** | **0.00000** |
| quota | **6/10** |
| C4 | **not submitted** |

## STEP B — Phase 2 (`scripts/v44_phase2_local_fwfm_ebm.py`)

- device: **MPS** (batched; full-tensor upload OOMed once → streamed)
- tokenizer: **tiktoken gpt2** (HF `GPT2TokenizerFast`/`tokenizers` fails on Py3.14)
- baseline `z_modern_pub+Zr` = **0.952652**
- Platt `mean(p_cal)` = **0.016727** (ȳ=0.016700)
- R² tip ref: **C3** (tied live LB with C1)

### Model 2A — FwFM_BPE (k=16, wd=1e-3, 4ep, bs=2048)

| metric | value |
|---|---:|
| vocab (train≥10 & test≥4) | 843 |
| ΔAUC e-5 | **-1621.28** |
| pos/5 | 0 |
| sf/25 | 0 |
| t25 | -11.02 |
| disp_raw | 1.2319 |
| KS_raw | 7.269e-06 |
| R²_nz vs C3 | 0.0031 |

Folds e-5: `[-1901.2, -1654.2, -1440.9, -1160.2, -1949.9]`

### Model 2B — EBM_GAM

| metric | value |
|---|---:|
| backend | `fallback_stepGAM` (`interpret` not installable → 12-bag Ridge pairwise step-GAM) |
| ΔAUC e-5 | **-1049.06** |
| pos/5 | 0 |
| sf/25 | 0 |
| t25 | -30.85 |
| disp_raw | 0.9903 |
| KS_raw | 5.022e-06 |
| R²_nz vs C3 | 0.0781 |

Folds e-5: `[-1023.4, -953.3, -1116.6, -1136.3, -1015.6]`

**Verdict:** neither residual clears the `z_modern_pub+Zr` gate (both strongly negative). Local tabular/BPE residuals remain spanned by the 0.952652 bank.

### Adaptive staging (`LB_C3 == 0.95726` → midpoint branch)

| file | sha12 | unique@12 |
|---|---|---:|
| `out/v44_step3_staged/C3p5_midpoint_plus_prop.csv` | `c16f22ba7695` | 299984 |

Construction: `Zr(0.5·L(C1)+0.5·L(C3))` then inject `u_prop_v44` to `1−ρ_nz ≈ 0.35e-4`. C4 held on disk (`8396ea8833f2`).

## HARD STOP
- Phase2 made **0** Kaggle submissions.
- Quota remains **6/10**.
- Hold C4; do not fire C3p5 until explicit command.
