# V44 STEP 1 — Hardened Autopsy of Step_AG (0.95687) & monya1 (0.95726)
**STRICT `NO_SUBMIT=True` · 0 Kaggle submissions · 0 GPU pods · quota locked 8/10.**
Generated: 2026-11-26 07:58:24 IST
## 1. Artifact pull & integrity
| Artifact | n | SHA-256 (12) | sha_ok | unique@12dp | NaN/Inf |
|---|---:|---|---|---:|---|
| Step_AG | 299984 | `5a2c6e7bacb7` | True | 299984 | 0/0 |
| monya1 | 299984 | `4c0ac048ac30` | None | 299811 | 0/0 |
| Step_AC | 299984 | `f3acc7369091` | True | 299984 | 0/0 |
| Step_AB | 299984 | `3e1dba5d31e0` | None | 299984 | 0/0 |
| Step_AD | 299984 | `508db8e390c4` | None | 299984 | 0/0 |
| Step_AE | 299984 | `30a98a46a457` | None | 299984 | 0/0 |
| dennis | 299984 | `0431623428f1` | True | 297792 | 0/0 |
| Step_AF | — | — | — | — | {'present': False, 'note': 'daoviet AF 0.95603 not in goodpjw outputs; skipped letter'} |

### Metadata sources
- **goodpjw dataset_sources:** ['goodpjw2008/s6e11-board-model-pinned-inputs', 'goodpjw2008/s6e11-fraud-series-artifacts', 'goodpjw2008/s6e11-oof-bank', 'busyaprime/s6e11-33-own-members', 'asteriospanoras/s6e11-public-board-files', 'amanatar/s6e11-rank1-q17-meta-bundle']
- **goodpjw kernel_sources:** ['yekenot/ps-s6-e11-realmlp-pytorch', 'yekenot/ps-s6-e11-realmlp-pytabkit']
- **monya kernel_sources:** ['asteriospanoras/s6e11-lb-0-95552-will-the-top-survive-private', 'goodpjw2008/s6e11-board-model-realmlp-lb-0-95687', 'dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements']
- **monya dataset_sources:** [] (kernel-only inputs)

### ≥0.9568 scan (competition scoreDescending)
- monya1/s6e11-zero-fraud-zones-and-rank-extrapolation (0.95726)
- dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements (~0.9569)
- mzishran/credit-card-fraud-extending-step-ag (pending/extend AG)
- goodpjw2008/s6e11-board-model-realmlp-lb-0-95687 (0.95687)
- areebbb/s6e11-which-signals-rank-fraud-lb-0-95687 (0.95687 audit)

## 2. Exact reproduction
### Step_AG
```python
# verbatim goodpjw v49
CURVE = np.load('board_rate_curve.npy')
DIR3  = np.load('board_direction_ag.npy')  # 244 scored files; 0 on ZALL
def rate(u):
    q = logit(u); qc = clip(q, CURVE[0,0], CURVE[0,-1])
    return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5*(q-qc))
FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * DIR3)
```
- Repro vs published CSV: `max_abs_diff=0.000e+00`, `byte_exact_ok=True`, rank_identical=True

### monya1
```python
# verbatim monya cell 5
v4_core = clip(r_ag + 0.65*(r_ag - r_a4), 0, 1)
r_top = 0.5*r_dennis + 0.5*v4_core
raw_extrap = clip(r_top + 0.06*(r_top - r_a4), 0, 1)  # ALPHA=0.06, U-rank space
final_pred = U(raw_extrap - 2.0 * z_te)  # Zone AFTER Extrapolate
```
- Repro: `max_abs_diff=0.000e+00`, byte_exact_ok=True, dennis_sha_ok=True, a4_sha_ok=True
- Commutator: **Zone(Extrapolate(.))  — zone applied AFTER extrapolation**
- Within-zone: NOT flat-zero; `U(raw-2z)` preserves raw_extrap order inside the bottom band.

## 3. Two-hop physics
### Hop 1 — Step_AB (0.95569) → Step_AG (0.95687) = +118 ticks
- Zones: **NONE — ZALL identical (Z1-Z4 already in AB via Zr); Z_AG == Z_goodpjw_16730** (n_test=16730)
- Non-zone OLS: R²(L(AG)|L(AB))_nz = **0.996632**
- Distance: 1−ρ_all=13.0625e-4, 1−ρ_nz=15.5117e-4
- Path: {'AB': 0.95569, 'AC': 0.9557, 'AD': 0.95582, 'AE': 0.95597, 'AF_external_daoviet': 0.95603, 'AG': 0.95687}
- **Dominant driver:** offline board-model direction on 244 public scored files + rate-curve sort (NOT new zones).

### Hop 2 — Step_AG → monya1 (0.95726) = +39 ticks
- Z_monya \ Z_AG = **0** rows (identical Z1–Z4 union).
- Zone sub-order: {'method': 'U(raw - 2*z) → zones form contiguous bottom band; WITHIN-zone order = order of raw_extrap (NOT flat zero)', 'n_unique_in_zone_ranks': 16613, 'flat_zero_ties': False, 'eps_U_base': False}
- Extrapolation parents: dennis⊕AG residual vs asterios A4; α=0.06 in U-rank space; clip[0,1].
- Distance vs AG: 1−ρ_all=13.2147e-4, 1−ρ_nz=15.6397e-4

## 4. Non-circular zone validation

**Critical:** no zone clears `E_frauds > 10` (structural-zero bar). ZALL expects only **2.65** Platt frauds; Z2/Z3/Z4 are **SMALL_SAMPLE_RISK** (`E < 1.5`). On **orig20k**, **Z1 contains 3 frauds** (1112 rows) — the synthetic train zero does **not** transfer to the original distribution. Boundary OOF refit: Z2 leak=1, Z4 leak=1 across folds.

Platt OOF on `z_modern_pub`: AUC=0.952598, mean(p_cal)=0.016727 (ȳ=0.016700).

| Rule | n_train | frauds | E_frauds | p_poisson | verdict | n_test | boundary leaks |
|---|---:|---:|---:|---:|---|---:|---:|
| Z1 | 12736 | 0 | 2.07 | 0.12652531686965043 | OK_ZERO | 5467 | 0 |
| Z2 | 7436 | 0 | 0.55 | 0.5796405238429464 | SMALL_SAMPLE_RISK | 3225 | 1 |
| Z3 | 22573 | 0 | 0.03 | 0.9698101312956963 | SMALL_SAMPLE_RISK | 9700 | 0 |
| Z4 | 12446 | 0 | 0.01 | 0.9868857808074813 | SMALL_SAMPLE_RISK | 5368 | 1 |
| ZALL | 39149 | 0 | 2.65 | 0.07040003147319694 | OK_ZERO | 16730 | — |

### OOF ΔAUC (e-5) zone packs on z_modern_pub
- **Z_goodpjw_ZALL**: Δe5=5.41 pos=5/5 folds=[5.45322177527563, 5.066259842956278, 4.904997110122267, 3.915049004676874, 7.68872123972919]
- **flat_bottom_constant**: Δe5=5.41 pos=?/5 folds=None
- **eps_U_base_suborder**: Δe5=5.41 pos=5/5 folds=[5.45322177527563, 5.066259842956278, 4.904997110122267, 3.915049004676874, 7.68872123972919]
- **tiered_confidence**: Δe5=5.31 pos=5/5 folds=[5.333234110371787, 4.982987372048608, 4.820792484705461, 3.87154846017701, 7.539576515736002]
- **Zr_style_ZALL**: Δe5=5.41 pos=5/5 folds=[5.45322177527563, 5.066259842956278, 4.904997110122267, 3.915049004676874, 7.68872123972919]

## 5. Divergence matrices (×1e-4)
### Global 1−ρ
| |Diag_A_095569|Step_AB_095569|Step_AC_095570|Step_AE_095597|Step_AG_095687|Step_AG_plus_Zmonya_only|monya_095726|
|---|---|---|---|---|---|---|---|
| Diag_A_095569 |0.000|0.150|0.257|1.574|13.144|13.144|44.825|
| Step_AB_095569 |0.150|0.000|0.294|1.561|13.063|13.063|45.073|
| Step_AC_095570 |0.257|0.294|0.000|1.229|12.812|12.812|44.282|
| Step_AE_095597 |1.574|1.561|1.229|0.000|8.990|8.990|36.603|
| Step_AG_095687 |13.144|13.063|12.812|8.990|0.000|0.000|13.215|
| Step_AG_plus_Zmonya_only |13.144|13.063|12.812|8.990|0.000|0.000|13.215|
| monya_095726 |44.825|45.073|44.282|36.603|13.215|13.215|0.000|

### Non-zone 1−ρ
| |Diag_A_095569|Step_AB_095569|Step_AC_095570|Step_AE_095597|Step_AG_095687|Step_AG_plus_Zmonya_only|monya_095726|
|---|---|---|---|---|---|---|---|
| Diag_A_095569 |0.000|0.178|0.300|1.865|15.609|15.609|53.176|
| Step_AB_095569 |0.178|0.000|0.345|1.850|15.512|15.512|53.471|
| Step_AC_095570 |0.300|0.345|0.000|1.460|15.219|15.219|52.544|
| Step_AE_095597 |1.865|1.850|1.460|0.000|10.679|10.679|43.423|
| Step_AG_095687 |15.609|15.512|15.219|10.679|0.000|0.000|15.640|
| Step_AG_plus_Zmonya_only |15.609|15.512|15.219|10.679|0.000|0.000|15.640|
| monya_095726 |53.176|53.471|52.544|43.423|15.640|15.640|0.000|

### Top-10% contested tail (U(AG)>0.90) 1−ρ
| |Diag_A_095569|Step_AB_095569|Step_AC_095570|Step_AE_095597|Step_AG_095687|Step_AG_plus_Zmonya_only|monya_095726|
|---|---|---|---|---|---|---|---|
| Diag_A_095569 |0.000|1.406|1.773|244.536|193.043|193.043|671.854|
| Step_AB_095569 |1.406|0.000|2.241|244.191|193.179|193.179|677.267|
| Step_AC_095570 |1.773|2.241|0.000|235.215|185.719|185.719|656.453|
| Step_AE_095597 |244.536|244.191|235.215|0.000|118.398|118.398|337.475|
| Step_AG_095687 |193.043|193.179|185.719|118.398|0.000|0.000|185.459|
| Step_AG_plus_Zmonya_only |193.043|193.179|185.719|118.398|0.000|0.000|185.459|
| monya_095726 |671.854|677.267|656.453|337.475|185.459|185.459|0.000|

## 6. Proprietary unspanned signal (non-zone R²)
- **B_xgb_llr**: {'R2_nz_vs_AG': 0.9531826835340214, 'R2_nz_vs_monya': 0.9460873507862373, 'corr_nz_rank_AG': 0.9748894216557287}
- **delta1_v4**: {'R2_nz_vs_AG': 8.062996910473963e-06, 'R2_nz_vs_monya': 3.0579777313466394e-05, 'corr_nz_rank_AG': 0.007404783895216811}
- **soft_diff**: {'R2_nz_vs_AG': 0.0009539024529849893, 'R2_nz_vs_monya': 0.0009949504288212507, 'corr_nz_rank_AG': 0.030924308127524565}
- **U5_gini10**: {'R2_nz_vs_AG': 0.00031007905023872073, 'R2_nz_vs_monya': 0.0003380061604149054, 'corr_nz_rank_AG': -0.05438321374832142}
- **l7_R5**: {'R2_nz_vs_AG': 0.017908728864290735, 'R2_nz_vs_monya': 0.01809548091910662, 'corr_nz_rank_AG': -0.18199940379814195}
- **gpt2_med**: {'skipped': 'pickle_npy', 'path': '/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud/preds/gpt2_med_4ep/._test_2.npy'}
- **l7_s2026**: {'R2_nz_vs_AG': 0.9136791501901202, 'R2_nz_vs_monya': 0.9088758506389459, 'corr_nz_rank_AG': 0.9477808471446718}

## HARD STOP
- `NO_SUBMIT=True` — **zero** submissions executed by this step.
- Quota remains **8/10** (policy lock).
- **0 GPU pods**.
- JSON twin: `logs/v44/V44_STEP1_HARDENED_AUTOPSY.json`.
