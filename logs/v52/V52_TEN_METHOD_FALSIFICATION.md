# V53 Full Execution Report — All Methods + Codex Iterate

**NO_SUBMIT=True** · **$0** · champion OOF **0.952652** · Final-2 locked (59103659 + 59113526)

## Executive verdict

| Result | Detail |
|--------|--------|
| Best verified OOF lift | **P1 R4 LOMO** **+10.01e-5** (Scale-PASS, 5/5) |
| After Codex iterate | I1 tiny regime add **+10.06e-5** (+0.05 over R4) — **below** advance bar (+12.01) |
| 10 Fold-0 canaries | **All FAIL** (hurt Fold-0) |
| P2 / P4 / P5 | **KILL** |
| Codex Batch5 | **Stop cached-stack research**; R4 is practical ceiling until a new independent signal |

---

## V53 priority path (full 5-fold vs champ)

| Method | Best | Δe5 | pos | screen | scale | Codex |
|--------|------|-----|-----|--------|-------|-------|
| **P1** cached ensemble | `R4_LOMO_drop_P_super_v6` | **+10.01** | 5/5 | PASS | PASS | **KEEP** |
| **P2** HGB rank specialist | `w=0.05` | −50.03 | 0/5 | FAIL | FAIL | **KILL** |
| **P3** hist recovery | `P_super_v7_regime_only` w=0.15 | +6.47 | 5/5 | PASS | PASS | ITERATE→exhausted |
| **P4** cond MoE (P2 resid) | `g_always a0.05` | −50.03 | 0/5 | FAIL | FAIL | **KILL** |
| **P4-fixed** regime mid_risk | `a0.2` | +6.34 | 5/5 | PASS | PASS | < R4 |
| **P5** FORGE 12 hyps | `H4_vpn_x_mismatch` | −4.53 | 0/5 | FAIL | FAIL | **KILL** |

P1 members: v8_part12, v9_frontier, v7, v7_regime_only (+ champ).  
CI e-5: **[3.68, 18.33]**. ρ vs `z_modern_pub` ≈ **0.998**.

---

## Fold-0 canaries (10 methods) — all FAIL

| # | Method | F0 Δe5 | sf | solo F0 | Verdict |
|---|--------|--------|----|---------|---------|
| M1 | FTT-proxy MLP | −8.54 | 0/5 | 0.9260 | KILL |
| M2 | SCARF-proxy | −24.98 | 0/5 | 0.9116 | KILL |
| M3 | VIME-proxy | −31.19 | 0/5 | 0.9111 | KILL |
| M4 | FORGE H1 amount×risk | −298.48 | 0/5 | 0.6254 | KILL |
| M5 | Venn–Abers approx | −8.69 | 0/5 | 0.9250 | KILL |
| M6 | CQR-as-gate | −17.95 | 0/5 | 0.9512 | KILL |
| M7 | TabNet-proxy | −19.25 | 0/5 | 0.9235 | KILL |
| M8 | BorutaSHAP-lite | −9.47 | 0/5 | 0.9358 | KILL |
| M9 | SAINT-proxy | −18.20 | 0/5 | 0.9219 | KILL |
| M10 | GNN kNN-proxy | −59.39 | 0/5 | 0.8635 | KILL |

Note: M1–M3/M7/M9 are **CPU proxies** (MLP / corruption / gating), not full paper implementations — still falsified as complementary lifts vs champion on Fold-0.

---

## Codex loop

| Batch | Action | Outcome |
|-------|--------|---------|
| 4 | Review all-method results | KEEP P1; ITERATE P3; KILL P2/P4/P5 + all M*; NEXT = R4+α·(P3−champ), primary α=0.10, advance if ≥+2e-5 over R4 |
| 5 | After NEXT_CMD + I1–I4 | **STOP** cached stack; R4 ceiling; NO_SUBMIT |

### Codex NEXT_CMD results (R4 + α·P3Δ)

| α | vs_champ Δe5 | vs_R4 Δe5 | pos vs R4 | Advance? |
|---|--------------|-----------|-----------|----------|
| 0.05 | +9.97 | −0.04 | 1/5 | No |
| **0.10** | +9.92 | −0.08 | 2/5 | **No** |
| 0.20 | +9.80 | −0.21 | 1/5 | No |

Best broader iterate: `I1_P1+regime_w0.05` = **+10.06e-5** (+0.05 over R4 only).

---

## Final-2 (unchanged)

1. **59103659** — tip / public **0.95794**
2. **59113526** — honest CV **0.95324** (OOF 0.952652)

Exploratory artifact (not submitted): `out/v52_v53/HOLD_R4_LOMO_Psuper_EXPLORATORY_NOSUBMIT.csv`

---

## Artifacts

- `logs/v52/ALL_METHODS_SUMMARY.json` · `ALL_METHODS_RUN.log`
- `logs/v52/P2_RANK_SPECIALIST.json` · `P3_HIST_RECOVERY.json` · `P4_CONDITIONAL_MOE.json` · `P5_FORGE_ERROR.json`
- `logs/v52/FOLD0_TEN_METHOD_CANARIES.json`
- `logs/v52/CODEX_NEXT_R4_P3.json` · `ITERATE_P1_P3.json`
- `logs/v52/CODEX_BATCH4_REVIEW.txt` · `CODEX_BATCH5_REVIEW.txt`
- Scripts: `scripts/v52_methods/{common_gate,run_all_methods,iterate_p1_p3,p1_*}.py`
