# V45 Day 1 Status

**NO_SUBMIT=True · 0 pods · frozen public champion 0.95726**

## Done
- AUC error decomposition → `V45_AUC_ERROR_DECOMPOSITION.md`
- R1-A univariate LLR: standalone AUC=0.936160, best fuse Δe5=-55.17, pos=0/5, KEEP=False
- Bayesian zone audit (fixed public zones; nested rates)

## Bayesian zones

| zone | n | k | mle | beta_mean | rule-of-3 upper |
|---|---:|---:|---:|---:|---:|
| Z1 | 12736 | 0 | 0.00000000 | 0.00007815 | 0.00023555 |
| Z2 | 7436 | 0 | 0.00000000 | 0.00013341 | 0.00040344 |
| Z3 | 22573 | 0 | 0.00000000 | 0.00004418 | 0.00013290 |
| Z4 | 12446 | 0 | 0.00000000 | 0.00007996 | 0.00024104 |
| ZALL | 39149 | 0 | 0.00000000 | 0.00002550 | 0.00007663 |

Soft demote Δe5 vs raw U: **5.41** · Hard Zr Δe5: **5.41**

## KEEP/KILL
- R1-A: **KILL / weak — below +5e-5 or <4/5 folds**
- Soft-zone (this recipe): not a KEEP vs hard Zr without fold-safe rediscovery

## Next (Day 2)
- R1-B/E conditional + uLSIF/KLIEP
- R2 hard-pair residual ranking
- R8 Gaussian copula LLR
