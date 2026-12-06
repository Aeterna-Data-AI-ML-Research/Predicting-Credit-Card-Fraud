# Results

All scores are ROC-AUC from Kaggle. Source of truth: `notebooks/s6e11_private_recovery_094985/bundle/`
(`late_submissions_scores.json`, `kaggle_snapshot/`), captured with `scripts/fetch_kaggle_snapshots.py`
on 2026-12-06. The notebook recomputes the derived numbers and fails if any quoted figure disagrees
with the data.

## Headline

| | Public LB (20%) | Private LB (80%) | Private rank equivalent |
|---|---:|---:|---|
| **Final submission** `18_champ_Z1_lt_131.csv` (Kaggle ref `59439199`) | 0.95309 | **0.94985** | 5th of 3,769 |
| Competition winner (Millky) | 0.95306 | 0.95019 | 1st |
| Our public-board peak `K_95801_full.csv` (ref `59159027`) | 0.95800 | 0.94609 | 1,763rd |

Caveats (details in the notebook, Sections 0 and 6):

- The final file was scored as a **late submission** after the deadline, so it is not ranked; the rank is
  the number of final-board teams with a strictly higher private score, plus one.
- The 20 late submissions were scored against the private labels. The *final pick* is the highest-OOF clean
  candidate, but which ideas we explored and the zero-zone threshold were informed by private feedback.
  Treat 0.94985 as "in the top-5 band", not as an unbiased estimate.
- The unpaired standard error of one AUC near 0.95 on the private split is about 240e-5, so differences of
  1-5e-5 among the top variants carry no ranking information.

## The 20 late submissions

| File | Description | Public | Private |
|---|---|---:|---:|
| `01_pub_muhakabartay_own_only.csv` | public notebook: own-models-only, 5-fold CV 0.95135 | 0.95155 | 0.94819 |
| `02_pub_nilanjansaha123_trie_gpt2.csv` | public notebook: 96-key digit trie + GPT-2 hybrid | 0.95158 | 0.94823 |
| `03_pub_davutkursun_wall_92mem.csv` | public notebook: 92-member stack | 0.95325 | 0.94952 |
| `04_pub_davutkursun_what_worked.csv` | public notebook: wide + stack + Z12 | 0.95338 | 0.94926 |
| `05_pub_amanatar_sovereign_095340.csv` | public file: Amanatar "sovereign" reference | 0.95340 | 0.94852 |
| `06_own32_logit_rank_Z1_128.csv` | our 32 pure L1 models, LogitRank, Z1 < 12.8 | 0.95217 | 0.94942 |
| `07_pub348_logit_rank.csv` | 348 public clean L1 models, LogitRank (OOF 0.952641) | 0.95301 | 0.94981 |
| `08_all380_uniform_rank.csv` | all 380 clean L1, UniformRank (OOF 0.951647) | 0.95207 | 0.94892 |
| `09_all380_native_logit_std.csv` | all 380 clean L1, NativeLogitStd (OOF 0.952627) | 0.95296 | 0.94984 |
| `10_all380_logit_rank.csv` | all 380 clean L1, LogitRank (OOF 0.952663) | 0.95294 | 0.94980 |
| `11_all380_tranbadat_cbag.csv` | all 380 clean L1, `C`-bagging (OOF 0.952674) | 0.95292 | 0.94980 |
| `12_laps16_uniformR.csv` | 16-seed LAPS on UniformRank (OOF 0.952165) | 0.95195 | 0.94940 |
| `13_altan_fixed_S1_L.csv` | tight centroid clusters + group-sum columns (OOF 0.952663) | 0.95292 | 0.94981 |
| `14_altan_85S1_15LAPS_L.csv` | 85% S1 + 15% LAPS-L blend (OOF 0.952681) | 0.95283 | 0.94983 |
| `15_opp25_global75.csv` | 25% hard-row + 75% global stacker (OOF 0.952627) | 0.95299 | 0.94984 |
| `16_champ_noTab_orth37_cbag_noZ.csv` | champion core, no zero zone (OOF 0.952726) | 0.95306 | 0.94981 |
| `17_champ_Z1_lt_128.csv` | champion + Z1 < 12.8 (OOF 0.952749) | 0.95309 | 0.94984 |
| **`18_champ_Z1_lt_131.csv`** | **champion + Z1 < 13.1 (OOF 0.952753)** | **0.95309** | **0.94985** |
| `19_champ_Z1_128_hedge_ama30.csv` | 70% champion + 30% Amanatar hedge (OOF 0.952853) | 0.95334 | 0.94975 |
| `20_quarantine_tainted_leak.csv` | clean pool + 83 quarantined items (OOF 0.953299) | 0.95135 | 0.94840 |

## Lessons the table supports

- **Public-board chasing does not transfer.** The public peak (0.95800) scored 1,191e-5 lower on private
  than on public; the clean stacks (files 07, 09-11, 13-18) show a public-minus-private gap of only
  300-325e-5.
- **A better CV is not always better.** The leaked stack has the highest OOF (0.953299) and the lowest
  private score of the rebuilt files (0.94840). The Amanatar hedge also improved OOF and public yet lost
  private.
- **Clean stacks cluster tightly.** Files 07, 09-11, 13-18 all land in 0.94980-0.94985 private.
