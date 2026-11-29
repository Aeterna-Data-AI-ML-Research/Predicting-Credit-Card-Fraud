# V51 Vision Fold-0 Canary Report

**NO_SUBMIT=True** · **$0.00 cloud** · **0 pods** · local MPS/CPU CompactCNN2D

## Setup
- Grids: `4×8×8` leak-free ranks/cats/flags (fit on `tr0 = folds!=0` only)
- Train: CompactCNN2D, Fold 0 only (`va0=139992`, `test=299984`)
- Gate baseline: `z_sovereign_v0` Fold-0 (target ~0.951251; measured **0.951251**)
- Also recorded: `z_modern_pub` Fold-0 = **0.951780**

## Metrics
| Metric | Value | Gate |
|--------|-------|------|
| solo Fold-0 ROC-AUC | **0.928917** | ≥ 0.9475 → False |
| disp_raw | **1.0021** | ∈ [0.92, 1.08] → True |
| KS_raw | **0.0030** | < 0.015 → True |
| R² vs z_sov | **0.2563** | < 0.85 → True |
| 1−ρ vs z_sov | **0.1363** | (info) |
| mean ΔAUC_f0 (e-5) | **-1464.98** | ≥ +5.0 → False |
| pos subfolds | **0/5** | ≥ 4 → False |
| subfold Δe-5 | -1224.23, -1638.40, -1604.23, -1630.80, -1227.22 | |

## Verdict
# **FAIL / NO_SCALE**

Do **NOT** launch Folds 1–4. Stop.

Artifacts: `preds/v51_vision_f0/vision_f0_{oof,test}.npy`, `vision_f0_meta.json`, `vision_f0_gate.json`
