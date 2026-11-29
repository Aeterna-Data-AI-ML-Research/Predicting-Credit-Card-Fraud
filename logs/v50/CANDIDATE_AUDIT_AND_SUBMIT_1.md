# Candidate Audit & Submit-1 Log

**When:** 2026-11-29 evening  
**Outcome:** **STOP — 0 eligible** · no Kaggle submit · **4/4** daily slots still available (authorized 1-of-4 not used)  
**RunPod:** $0.00/hr · **0 pods**

## Final-2 anchors (untouched)

| Ref | Public | Role |
|-----|--------|------|
| **59103659** | **0.95794** | Pick #1 tip |
| **59113526** | **0.95324** | Pick #2 honest CV (OOF 0.952652) |

## Audit Table

| File | SHA-256 (12) | OOF / fold status | unique@12 | 1−ρ vs 59103659 | 1−ρ vs 59113526 | Verdict | Reason |
|------|--------------|-------------------|-----------|-----------------|-----------------|---------|--------|
| `HOLD_tip_plus_cartoonist005.csv` | `9ce9e4de0a36` | NO-GO +0.039e-5; PROVENANCE_FAIL | 299617 | ~0 | 0.02242 | **QUARANTINE** | PROVENANCE_FAIL; OOF_NO_GO; UNIQUE12_FAIL |
| `HOLD_tip95794_hard_ZALL.csv` | `f93e66f99e27` | primary NO-GO +7.04e-5; LB 0.95794 already | 299984 | ~0 | 0.02242 | **QUARANTINE** | ALREADY_SUBMITTED:59105768; OOF_NO_GO |
| `HOLD_tip_disagreement90_own005.csv` | `104d3833e177` | tip←own NO-GO −0.32e-5 (2/4) | 299902 | ~0 | 0.02231 | **QUARANTINE** | OOF_NEGATIVE; UNIQUE12_FAIL; NO_MATCHED_OOF_DISP_KS |
| `HOLD_tip_plus_own_overrank_w05.csv` | `5426fd6b62e8` | tip←own overrank NO-GO / not tip-beat | 296248 | 0.00006 | 0.02144 | **QUARANTINE** | OOF_NO_GO; UNIQUE12_FAIL; NO_MATCHED_OOF_DISP_KS |
| `HOLD_B2091_hard_ZALL.csv` | `f60d4a90b588` | vs B2091 PASS +11.61e-5 4/4; projected ~0.950 pub | 299984 | 0.04975 | 0.02929 | **QUARANTINE** | KNOWN_PUBLIC_REGRESSION_VS_FINAL2; CLEAN_SLOT_ONLY; NO_MATCHED_OOF_DISP_KS |
| `pick2_honest_cv_zmodern_Zr_095265.csv` | `24f0cdc66177` | OOF 0.952652 (banked Pick #2) | 299984 | 0.02243 | 0 | **QUARANTINE** | ALREADY_SUBMITTED:59113526; FINAL2_ANCHOR_LOCKED |
| `sub1_areeb95794_pct100.csv` | `a932bed25f58` | tip pin (banked Pick #1) | 299984 | 0 | 0.02243 | **QUARANTINE** | ALREADY_SUBMITTED:59103659; FINAL2_ANCHOR_LOCKED |
| `Fortress_v50_HOLD.csv` | — | V50 Δ=−31.9e-5; never staged | — | — | — | **QUARANTINE** | MISSING_FILE; negative OOF |

Quarantine families (`gb_soft_bag3`, `v10_lgb_d3_bag5`, `idf_p3`, `clean035`, `uid_catboost`, `v41_d27_eb_zone`): preds exist as npy diagnostics only — **no staged CSV candidates** promoted.

## Ranking / Submit

- Eligible after hygiene + provenance + OOF + Final-2 rules: **0**
- **No submission executed.**
- Remaining daily slots: **4/4**

## Notes

- Vision V51 / V51.1 falsified on Fold 0 — not submission material.
- Machine-readable audit: `logs/v50/CANDIDATE_AUDIT_FULL.json` (B2091 marked QUARANTINE).

**HARD STOP.**
