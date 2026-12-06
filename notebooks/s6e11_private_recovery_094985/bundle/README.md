# S6E11 recovery notebook: data bundle

Small, self-contained inputs for `s6e11-winning-recovery-private-lb-0-94985.ipynb`
(Kaggle Playground Series S6E11, *Predicting Credit Card Fraud*, metric ROC-AUC).
Everything here is derived from our own pipeline outputs or captured with the Kaggle CLI on
2026-12-06; no competition raw data (`train.csv` / `test.csv`) is included, only labels,
fold ids, test ids and `merchant_risk_score`.

Integrity: `MANIFEST.json` lists the SHA-256 and size of every file. The notebook verifies it on load.

| File | Description |
|---|---|
| `meta_slim.npz` | `y` (int8 labels), `folds` (int8, `StratifiedKFold(5, shuffle=True, random_state=42)`), `te_id`, `tr_risk`, `te_risk` (`merchant_risk_score`, float32) |
| `pool_meta.json` | descriptors (name, origin, family, solo AUC) of the 380 clean, 40 partial and 83 quarantined models |
| `experiments_report.json` | results of the stacker experiments (sections A-F) |
| `champion_report.json` | results of the champion variants and gates |
| `champion_diagnostics.json` | weight shares per family/origin, top weights, 12x12 test Spearman matrix |
| `scale_audit.json` | per-model OOF / Test `min, max, mean, std` for the 380 clean models |
| `champ_noTab_orth37_cbag_oof.npy` | champion out-of-fold predictions, float32, 699,960 rows |
| `final_submission_18_champ_Z1_lt_131.csv` | the submitted file (`id,is_fraud`, 299,984 rows) |
| `late_submissions_scores.json` | Kaggle public/private scores of our 20 late submissions |
| `historical_milestones.json` | refs and CV notes of earlier milestones (scores read from the snapshot when available) |
| `kaggle_snapshot/submissions_snapshot.csv` | our 200 most recent submissions as listed by the Kaggle CLI |
| `kaggle_snapshot/private_leaderboard.csv` | final private leaderboard (3,769 teams) |
| `kaggle_snapshot/public_leaderboard.csv` | public leaderboard at snapshot time |
| `s6e11_engine.py` | pure-NumPy engine: exact L2 logistic regression, tie-aware AUC, paired-bootstrap gate, zero-zone parking |

Regenerate with `python scripts/build_notebook_bundle.py` from the repository root.
Provenance of the heavy intermediate matrices (700k x 380 OOF/Test predictions) is described in the
notebook's *Reproducibility & provenance* section; they are intentionally not included.
