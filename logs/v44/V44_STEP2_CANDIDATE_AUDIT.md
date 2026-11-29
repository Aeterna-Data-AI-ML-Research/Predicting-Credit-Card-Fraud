# V44 STEP 2 — Candidate Audit (NO_SUBMIT)

**STRICT `NO_SUBMIT=True` · 0 GPU pods · quota locked 8/10. Awaiting single-slot fire.**

## 1. Recipe unpack

### dennis6886 (current kernel)
- Current dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements ONLY copies a parent submission.csv with SHA 0431623428f150... (assert + shutil.copyfile). No four-refinement algebra remains.
- Ties: unique@12dp=**297792** (extra 2192); n_at_min=102, n_at_max=39.
- Cause: Hard [0,1]-style compression leaves 102 identical floor scores and 39 identical ceiling scores; remaining ~2k ties are mid-rank collisions from clipped/quantized fusion. U(rankdata) does NOT break identical raw values into unique ranks under average-rank policy → unique U stays 297792.
- Exact tie lines: Live kernel: assert sha==043162…; shutil.copyfile(parent_submission) — no algebra. Tie scar is in the copied CSV itself: 102 rows share exact floor, 39 share exact ceiling; U() average-rank leaves unique@12dp=297792 (=299984-2192).
- Historical four refinements (from goodpjw docs):
  - `R1 (0.95554): MED=median([L(R)-LT, L(S)-LT, L(CV_led)-LT]); CAPD=q96(|MED|); D554=L(LT + 0.12*clip(MED,-CAPD,CAPD))`
  - `R2 (0.95562 dennis clip): move step Z back toward Y by 0.26 with 99th-percentile |gap| clip`
  - `R3: (historical) fusion residual probes around step T/U neighbors — source notebook now stub-only`
  - `R4: (historical) further rank-fusion on same lineage — live kernel is SHA 043162… stub copy; algebra not recoverable from current .ipynb`

### goodpjw Step_AC / AD / AE / AG
- **AC:** `FILE_AC = Zr(L(FILE_AB) + 1.5*(0.225*CLIP43 + 1.875*EARLIER - 0.525*(MOVE43-CLIP43) - 0.5*RECENT - 0.1125*AXIS - 0.15*MOVE6 + 0.2*MSTEP))`
- **AD:** `FILE_AD = Zr(U(FILE_AC) + 0.008 * board_direction_ad.npy)  # 238 scored files, 0 on ZALL`
- **AE:** `FILE_AE = Zr(U(FILE_AD) + 0.03 * board_direction_ae.npy)   # 239 scored files`
- **AG:** `FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * DIR3)  # DIR3=board_direction_ag.npy`
- **rate():**
```python
def rate(u):
    q = logit(u); qc = np.clip(q, CURVE[0, 0], CURVE[0, -1])
    return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5 * (q - qc))
```
- CURVE=board_rate_curve.npy (OOF rate-vs-logit PCHIP fit); DIR3 fitted offline on 244 scored public files, assert abs(DIR3[ZALL]).max()<1e-6; both pinned in goodpjw2008/s6e11-board-model-pinned-inputs (board model itself not shipped).

### areebbb / mzishran
- areeb: {'role': 'AG replay/audit (copies goodpjw submission.csv SHA 5a2c6e7b...)', 'probes_around_AG': ['extrap α=0.45 → 0.95692', 'extrap α=0.60 → 0.95674', '70/30 or 30/70 weight on four-refinement source → 0.95700', 'remove both / only upper / only lower clip bounds → 0.95700', '80/20 rank mix + low-risk zones → 0.95701 (published best in that notebook)'], 'earlier_probes_near_95559': 'six residual probes tied 0.95558–0.95559'}
- mzishran: {'formula': 'gap = L(AG)-L(AC); cap=q99(|gap|[~zones]); preds = Zr(L(AG) + 0.45*clip(gap,-cap,cap)); default USE_EXPERIMENTAL_VARIANT=False', 'claimed': 'reproduces daoviet-style continuation; SHA assert 672aad3025cf... for default export', 'clipped_sibling': 'mzishran/credit-card-fraud-clipped-rank-extrapolation (output present; Spearman vs AG ≈ 0.99979)'}

## 2. Clip damage & DIR3 OOF transfer

- Bank streams used for Ridge: **269** (merged stage9/phaseA/v4p/stage7 + props; `.`_* filtered).
- `R²_test(DIR3 | Bank)_nz` = **0.0733**

| β | Δe5 | pos/5 | t25 |
|---:|---:|---:|---:|
| 0.05 | 0.21 | 3 | 0.20 |
| 0.15 | -1.26 | 3 | -0.37 |
| 0.30 | -6.33 | 2 | -0.89 |
| 0.50 | -16.62 | 2 | -1.43 |
| 0.80 | -34.68 | 1 | -2.14 |

### Clip counts
```json
{
  "dennis_r_dennis": {
    "n_raw_ge_1": 0,
    "n_raw_le_0": 0,
    "n_changed_by_clip": 0,
    "mean_rate_ag_on_top_clipped": null,
    "mean_rate_ag_on_bot_clipped": null,
    "unique12": 297792,
    "n_at_min": 102,
    "n_at_max": 39,
    "note": "CSV already compressed; floor/ceiling multiplicity is the clip scar"
  },
  "monya_v4_core": {
    "n_raw_ge_1": 39,
    "n_raw_le_0": 111,
    "n_changed_by_clip": 150,
    "mean_rate_ag_on_top_clipped": 0.9738962412704322,
    "mean_rate_ag_on_bot_clipped": 1.2698142928283172e-06
  },
  "monya_raw_extrap": {
    "n_raw_ge_1": 23,
    "n_raw_le_0": 123,
    "n_changed_by_clip": 145,
    "mean_rate_ag_on_top_clipped": 0.973477331668305,
    "mean_rate_ag_on_bot_clipped": 1.2245805402564975e-06
  }
}
```

## 3. u_prop_v44
- Kept: **['gpt2_med_4ep_5f', 'delta1_v4', 'U_C_tab', 'l7_R5', 'U5_gini10']**
- `gpt2_med_4ep_5f`: {'gate': {'mean_e5': 0.0845791029280285, 'pos': 3, 'sf5': 3, 't25': 1.0263963938794776, 'folds': [0.388716515409282, -0.06462938041407185, 0.08467070268247667, 0.07426164381207911, -0.0601239668496234], 'alpha': 0.12, 'sign': -1}, 'R2_nz_vs_monya': 0.0037703104544294804, 'disp': 0.9999999999997967, 'KS': 4.349394776892446e-06, 'kept': True}
- `delta1_v4`: {'gate': {'mean_e5': 0.03812029731875555, 'pos': 3, 'sf5': 3, 't25': 0.46164919717797726, 'folds': [-0.0573516170332411, 0.2644211668956231, -0.21175443624121826, 0.15473765113682703, 0.04054872183578695], 'alpha': 0.12, 'sign': 1}, 'R2_nz_vs_monya': 1.0016369449063163e-07, 'disp': 1.0, 'KS': 2.3810630435661118e-06, 'kept': True}
- `U_C_tab`: {'gate': {'mean_e5': 0.06958920799826629, 'pos': 3, 'sf5': 3, 't25': 0.9247738534536508, 'folds': [0.23080528802621458, -0.1354731242741991, -0.04396662175443211, 0.048472035274471637, 0.24810846271927645], 'alpha': 0.12, 'sign': -1}, 'R2_nz_vs_monya': 0.0032326355501084837, 'disp': 0.9999999999999992, 'KS': 3.3335111205845536e-06, 'kept': True}
- `l7_R5`: {'gate': {'mean_e5': 0.06908369426295025, 'pos': 4, 'sf5': 4, 't25': 0.9555580900436482, 'folds': [0.13133364874517994, 0.25572105799565037, 0.08591357538723088, -0.18674162316489884, 0.05919181235158888], 'alpha': 0.12, 'sign': 1}, 'R2_nz_vs_monya': 1.1485898215221322e-05, 'disp': 0.9999999999891495, 'KS': 1.2085487502755399e-05, 'kept': True}
- `U5_gini10`: {'gate': {'mean_e5': 0.048893521640280824, 'pos': 4, 'sf5': 4, 't25': 0.8369707373064214, 'folds': [0.20873501807017192, 0.07488308017000733, 0.03247004929374242, -0.15287334208524683, 0.08125280275272928], 'alpha': 0.08, 'sign': 1}, 'R2_nz_vs_monya': 5.161174717836352e-07, 'disp': 1.0, 'KS': 2.3810630435661118e-06, 'kept': True}
- `_combined`: {'R2_nz_vs_monya': 8.743130680952823e-07, 'gate': {'mean_e5': 0.1483982896499647, 'pos': 4, 'sf5': 4, 't25': 2.1748475087838237, 'folds': [0.36105096573590956, 0.1914023957882982, 0.002330386317250799, -0.0031071817563343984, 0.19031488216469938], 'alpha': 0.12}, 'kept': True, 'members': ['gpt2_med_4ep_5f', 'delta1_v4', 'U_C_tab', 'l7_R5', 'U5_gini10']}

## 4. Staged candidates (`out/v44_step2/`)

| name | sha12 | unique@12 | 1−ρ_all vs AG e4 | 1−ρ_nz vs AG | 1−ρ_top10 vs AG | 1−ρ_all vs monya | 1−ρ_nz vs monya | 1−ρ_top10 vs monya | t_nz vs AC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Step_AG | `5a2c6e7bacb7` | 299984 | 0.000 | 0.000 | 0.000 | 13.215 | 15.640 | 185.459 | 15.219 |
| monya1 | `4c0ac048ac30` | 299811 | 13.215 | 15.640 | 185.459 | 0.000 | 0.000 | 0.000 | 52.544 |
| C1_monya_unclipped | `f5cbee297509` | 299984 | 13.215 | 15.640 | 185.459 | 0.000 | 0.000 | 0.000 | 52.544 |
| C2_rate_DIR3_dennis_clean | `85c652589d91` | 299984 | 15.006 | 17.797 | 239.823 | 11.916 | 14.149 | 227.814 | 57.493 |
| C3_apex_crest_t7p88 | `6489ce11c4c2` | 299984 | 17.931 | 21.224 | 248.870 | 0.361 | 0.428 | 4.756 | 61.682 |
| C4_C1_plus_prop_orth | `8396ea8833f2` | 299984 | 13.923 | 16.481 | 178.476 | 0.295 | 0.350 | 2.122 | 53.876 |
| C5_Private_Fortress_SoftZone | `5bb8cb24cf3d` | 299984 | 159.727 | 188.876 | 1466.074 | 192.517 | 227.769 | 1973.747 | 171.654 |

- C3 crest fit: `{'alpha_or_a': 0.13554621848739495, 't_nz_1mrho_ac_e4': 61.68206511111496, '1mrho_nz_vs_c1_e4': 0.42800849213153747, '1mrho_nz_vs_monya_e4': 0.4280078728968739, 'target_ac_e4': 61.5, 'err': 4.814014158325733}`
- C5 soft-zone OOF: `{'oof_vs_zmodern_zr': {'mean_e5': -3.0693138821735744, 'pos': 0, 'sf5': 0, 't25': -7.892418156731982, 'folds': [-3.0592191815337344, -2.7669453481204975, -2.7556041347631677, -2.233752959879265, -4.531047786571207]}, 'hard_ZALL_baseline_delta0': {'mean_e5': 0.0, 'pos': 0, 'sf5': 0, 't25': 0.0, 'folds': [0.0, 0.0, 0.0, 0.0, 0.0]}, 'DIR3_beta': 0.05}`
- C1 Spearman-matches monya1 on nz (1−ρ=0) but **unique@12dp=299984** (monya1=299811) — unclipped algebra + U breaks the 173 clip-ties.
- All C1–C5: `ZALL` (16730) strictly bottom; 0 NaNs; unique@12dp=299984.

## HARD STOP
- `NO_SUBMIT=True` — **zero** submissions.
- Quota remains **8/10**.
- **Await single-slot fire command** naming C1–C5.
