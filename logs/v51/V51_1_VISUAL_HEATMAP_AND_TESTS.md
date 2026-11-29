# V51.1 — Visual Heatmap & Out-of-Subfold Falsification

**NO_SUBMIT=True** · **$0.00** · **0 pods** · Fold 0 only (`va0=139,992`)  
Baseline: `z_sovereign_v0[f0] = 0.951251`

---

## STEP 1 — 2D Residual-Error Heatmap

| Item | Value |
|------|-------|
| Grid | **15×15** quantile bins |
| X | `amount_usd` |
| Y | `merchant_risk_score` |
| PNG | `logs/v51/v51_f0_residual_heatmap.png` |
| JSON | `logs/v51/v51_f0_heatmap_summary.json` |

Panels: baseline MAE `|y−p_sov|`, mean `rank(vision)−rank(p_sov)`, `log1p(n_bin)`.

**Highest-error bins** cluster at high `merchant_risk_score` (top Y quantile) across low/mid amounts (top MAE ≈ **0.090**).

**Vision error reduction:** **`n_bins_with_lower_vis_rankproxy_mae = 0`**. No bin shows lower error under `vision_f0` vs calibrated `p_sov`.

Global ρ(vision, z_sov) ≈ **0.864** (heatmap summary correlations).

---

## STEP 2 — Leak-Free Out-of-Subfold Visual Tests

All fits on `tr_sf` only; score on `va_sf`. Gate: `mean ΔAUC ≥ +5.0e-5` and `≥4/5` pos.

| Method | Solo F0 AUC | mean Δe-5 | pos/5 | disp | KS | R² vs z_sov | Pass? |
|--------|-------------|-----------|-------|------|-----|-------------|-------|
| **v51_cnn** (LR blend) | 0.9363 | **−1465.0** | 0/5 | 1.002 | 0.003 | 0.961 | **NO** |
| **V1** Grid Ridge | 0.9074 | **−4373.3** | 0/5 | 1.006 | 0.003 | 0.353 | **NO** |
| **V2** Uncertainty gate | 0.9512 | **+0.08** | 4/5 | 1.002 | 0.003 | 0.9996 | **NO** (< +5e-5) |
| **V3** Shallow residual | 0.9462 | **−488.9** | 0/5 | 0.995 | 0.008 | 0.9994 | **NO** |

Raw vision solo remains **0.9289**. V2 is essentially a near-identity of the baseline (R²≈1); the tiny +0.08e-5 and 4/5 pos do **not** clear the +5e-5 bar.

Artifacts: `logs/v51/v51_1_visual_tests.json`

---

## STEP 3 — Falsification Verdict

# **NONE of the visual methods pass.**

Visual/image identification on the `4×8×8` grid **does not increase** Fold-0 score over `z_sovereign_v0` under leak-free out-of-subfold evaluation. Heatmap shows **zero** bins with reduced error under vision.

**Do not scale to Folds 1–4. Do not submit.**  
`NO_SUBMIT=True` · `$0` spend · HARD STOP.
