# Methodology

How candidate stacks are validated, built and audited in this repository. The reference implementation
is `src/s6e11/engine.py`; the notebook `notebooks/s6e11_private_recovery_094985` demonstrates every step
on checked-in data.

## 1. Validation protocol

- **One primary split:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 699,960
  training rows (11,689 positives). Fold ids are fixed once and shared by every base model and stacker.
  A second split (`random_state=7`) is used only as a sanity check.
- **Metric:** pooled out-of-fold ROC-AUC (`fast_auc`, exact and tie-aware), plus per-fold AUC.
- **Gate for adopting a change** (`paired_gate_check`): pooled delta >= +1e-5, at least 4 of 5 folds
  improve, and the 5th percentile of a 200-draw paired bootstrap of the AUC difference is > 0.
  A **copy control** (the champion plus a 1%-noise clone of its strongest column) must *fail* the gate,
  which guards against gains caused only by duplicating a column.
- **Do not trust the public leaderboard for selection.** It is 20% of test (~1,000 positives) and
  fits noise quickly. Track `Public - CV`: stable and small for honest stacks, erratic for leaked or
  public-tuned files.

## 2. Building the stack

1. **Pool audit.** Collect OOF/test prediction pairs from our models and public notebooks. Keep only
   "pure L1" models trained with the shared folds; **quarantine** anything pseudo-labelled, Stage-2,
   10-fold or otherwise using information from validation rows (83 items here).
2. **Scale audit** (`xin_feng_consistency_audit`). Compare each column's OOF and test distributions;
   fix OOF-logit / test-rank mismatches by empirical-CDF quantile alignment.
3. **Transforms.** `LogitRank` (default), `UniformRank`, `ProbitRank`, or quantile-aligned native logits.
4. **Stacker.** L2-regularised logistic regression (`fit_l2_logreg_newton`, exact chunked Newton) with a
   per-column penalty `reg_j = group_size**0.35 / C`, where groups come from **greedy centroid
   clustering** at correlation >= 0.995 (single-linkage chains unrelated models together and hurt).
5. **Extras that passed the gate:** 37 orthogonal partial-signal columns at strong L2, `C`-bagging over
   `{0.005, 0.01, 0.02}` (borderline, see the notebook), removing TabPFN columns.
6. **Zero-fraud zone.** Rows with `merchant_risk_score < 13.1` contain no fraud in training; they are
   ranked at the very bottom (`apply_zero_zones`). Zones fitted inside each fold are required: cutoffs fit
   on the full training set leak.

## 3. Things that looked good and were rejected

| Idea | Why it was rejected |
|---|---|
| Adding Stage-2 / pseudo-label / 10-fold predictions to the stack | OOF +63.6e-5 but private -140e-5: leakage |
| 30% blend with a public "sovereign" file | OOF/public up, private down; mismatched folds |
| Wide zero zones `Z1..Z4` refitted in-fold | caught 2 held-out frauds; bootstrap p05 = -6.5e-5 |
| Chasing public-board gradients | public 0.95800 became private 0.94609 |

## 4. Known weaknesses

See the notebook's Section 6. In short: the final choice was made with private feedback available, top
variants are within noise, and ~91% of stack weight sits on models taken from public notebooks.
