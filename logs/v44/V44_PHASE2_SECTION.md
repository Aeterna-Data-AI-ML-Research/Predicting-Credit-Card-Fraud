# Phase 2

- device: `mps`
- baseline z_modern_pub+Zr: **0.952652**
- Platt mean(p_cal): **0.016727**
- tip ref for R²: **C3** (LB_C3=0.95726)

## FwFM_BPE
`{
  "gate": {
    "mean_e5": -1621.2755566483695,
    "pos": 0,
    "sf5": 0,
    "t25": -11.023390574628424,
    "folds": [
      -1901.205327383937,
      -1654.1986234613225,
      -1440.8994518098516,
      -1160.1502001714837,
      -1949.9241804152523
    ]
  },
  "disp_raw": 1.231887962538876,
  "KS_raw": 7.26903160422343e-06,
  "R2_nz_vs_tip": 0.003094370039215129,
  "tip_ref": "C3",
  "vocab": 843
}`

## EBM_GAM
`{
  "kind": "fallback_stepGAM",
  "gate": {
    "mean_e5": -1049.0559237800692,
    "pos": 0,
    "sf5": 0,
    "t25": -30.8503904975555,
    "folds": [
      -1023.4405384263013,
      -953.3178505366612,
      -1116.6373823072395,
      -1136.3215340509437,
      -1015.5623135791991
    ]
  },
  "disp_raw": 0.9903493937836237,
  "KS_raw": 5.022421509293107e-06,
  "R2_nz_vs_tip": 0.07811383385780747,
  "tip_ref": "C3"
}`

## Staged
`{
  "C3p5_midpoint_plus_prop": {
    "path": "/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud/out/v44_step3_staged/C3p5_midpoint_plus_prop.csv",
    "sha256": "c16f22ba7695b711d0a70e3d2d15456f662afb2d59c5239a6216b8a288b8af9a",
    "unique12": 299984
  }
}`
