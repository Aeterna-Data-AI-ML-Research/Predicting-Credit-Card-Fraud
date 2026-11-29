# V45 Day 2 — HPR / Density Ratio / Copula

**Research complete. Submit only if KEEP clears.**

Baseline `z_modern+Zr` = **0.952652**

| arm | Δe5 | pos/5 | α | sign | KEEP |
|---|---:|---:|---:|---:|---|
| R2_HPR | -96.57 | 0 | 0.02 | 1.0 | False |
| R1B_cond | -163.36 | 0 | 0.02 | 1.0 | False |
| R1E_ulsif | -90.87 | 0 | 0.02 | 1.0 | False |
| R8_copula | -128.33 | 0 | 0.02 | -1.0 | False |
| BEST_R1E_ulsif | -90.87 | 0 | 0.02 | 1.0 | False |

Tip candidate: `V45_C1_plus_day2_resid.csv` sha=`d3e4eae10e64` 1−ρ_nz vs C1 = 0.500e-4

**Submit gate:** False

## Logit-space fusion retest (`s = z_cal + λ h`)

| arm | Δe5 | pos/5 | λ |
|---|---:|---:|---:|
| HPR | -2.47 | 1 | 0.01 |
| R1B | -3.88 | 0 | 0.01 |
| R1E | -2.87 | 1 | 0.01 |
| R8 | -3.79 | 1 | 0.01 |
| HPR_lowvel | -3.21 | 0 | 0.05 |

**KEEP:** none (threshold +5e-5, ≥4/5 folds).

## Submission decision
- **No submission.** Day-2 arms do not increase nested OOF vs `z_modern+Zr`.
- Public tip remains **0.95726** (C1/C3). Quota untouched.
- Next: Day-3 subtype mixture / domain priors / conditional MoE — still NO_SUBMIT until KEEP.
