# Final-Day Research Summary

**Champion OOF:** 0.952652
**Evaluated:** 34 · **Gate-pass staged:** 2
**Final-2 untouched:** 59103659, 59113526

## Top candidates vs 0.952652

| name | OOF | Δe5 | pos | sf | disp | KS | gate |
|------|-----|-----|-----|----|------|----|------|
| `I1_iter_best` | 0.952759 | +10.06 | 5/5 | 15/25 | 1.0000 | 0.0000 | True |
| `R4_LOMO` | 0.952758 | +10.01 | 5/5 | 15/25 | 1.0000 | 0.0000 | True |
| `P_super_v8_part12_rect_oof` | 0.952597 | -6.03 | 2/5 | 11/25 | 1.0000 | 0.0000 | False |
| `P_super_v9_frontier_rect_oof` | 0.952588 | -6.70 | 1/5 | 9/25 | 1.0000 | 0.0000 | False |
| `P_super_v7_oof` | 0.952570 | -9.66 | 1/5 | 11/25 | 1.0000 | 0.0000 | False |
| `P_super_v7_regime_only_oof` | 0.952545 | -12.16 | 1/5 | 11/25 | 1.0000 | 0.0000 | False |
| `P_super_v6_grandmaster_oof` | 0.952528 | -13.81 | 1/5 | 6/25 | 1.0000 | 0.0000 | False |
| `P_super_v7_cpu_oof` | 0.952528 | -13.81 | 1/5 | 6/25 | 1.0000 | 0.0000 | False |
| `P_wide_v5_rect_oof` | 0.952520 | -14.59 | 1/5 | 7/25 | 1.0000 | 0.0000 | False |
| `P_super_v7_master_oof` | 0.952486 | -18.01 | 1/5 | 10/25 | 1.0000 | 0.0000 | False |
| `P_restack_own_oof` | 0.952449 | -18.45 | 0/5 | 6/25 | 1.0589 | 0.0188 | False |
| `P_restack_pub_oof` | 0.952461 | -18.97 | 0/5 | 3/25 | 1.0008 | 0.0037 | False |
| `P_super_v7_clean_oof` | 0.952453 | -21.32 | 1/5 | 10/25 | 1.0000 | 0.0000 | False |
| `P_super_v7_clean_reg_oof` | 0.952437 | -22.87 | 1/5 | 11/25 | 1.0000 | 0.0000 | False |
| `P_super_v5p5_rect_oof` | 0.952390 | -26.99 | 0/5 | 6/25 | 1.0000 | 0.0000 | False |
| `P_super_v5_rect_oof` | 0.952374 | -28.67 | 0/5 | 7/25 | 1.0000 | 0.0000 | False |
| `e4_pillar_moe_oof` | 0.952340 | -31.22 | 1/5 | 4/25 | 0.9997 | 0.0008 | False |
| `P_super_v5_harvest_oof` | 0.952340 | -31.64 | 0/5 | 6/25 | 1.0000 | 0.0000 | False |
| `P_super_v5p5_clean_oof` | 0.952340 | -31.64 | 0/5 | 6/25 | 1.0000 | 0.0000 | False |
| `P_super_v4p_hc_oof` | 0.952307 | -35.78 | 0/5 | 4/25 | 1.0000 | 0.0000 | False |

## Staged CSVs (`out/v53_final_day/`)

- **I1_iter_best** OOF 0.952759 (Δ+10.06e-5) → `/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud/out/v53_final_day/STAGE_I1_iter_best.csv` sha `97d0af910b4cc71b…`
- **R4_LOMO** OOF 0.952758 (Δ+10.01e-5) → `/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud/out/v53_final_day/STAGE_R4_LOMO.csv` sha `0f222e76d386f85d…`

## Submit decision input

- Best staged OOF: **0.952759**
- Beats champion 0.952652: **True**
- Final-2 selections are NOT modified by a new LB submit.


## Submission

- Submitted **I1_iter_best** → Kaggle ref `59141941` (OOF 0.952759, Δ+10.06e-5).
- Final-2 unchanged: `59103659`, `59113526`.


## LB audit (`59141941`)

| ref | role | public LB | local OOF | OOF→LB gap |
|-----|------|-----------|-----------|------------|
| 59103659 | Final Pick#1 | **0.95794** | tip (not CV) | — |
| 59113526 | Final Pick#2 | **0.95324** | 0.952652 | +58.8e-5 |
| **59141941** | I1_iter_best (new) | **0.95293** | 0.952759 | +17.1e-5 |

- vs Pick2 public: **−31e-5** (local predicted **+10e-5** over champ OOF — did not transfer)
- Hygiene: 299984 rows/IDs/finite OK; ρ(stage, iter_best_test)=1.0 (maxabs ~3e-6 export)
- vs Pick2: 1−ρ≈0.0037; disp/KS non-extreme
- Final-2 selections unchanged (new submit is not a selection overwrite)
- **Decision:** keep Final-2; do not promote I1 — local gain was real but tiny and LB-regressed vs Pick2
