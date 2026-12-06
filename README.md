# Predicting Credit Card Fraud: Kaggle Playground S6E11

Stacking pipeline, validation gates and audit tools for the Kaggle competition
[Playground Series S6E11 - Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)
(metric: ROC-AUC; 699,960 training rows, 299,984 test rows, 1.67% fraud).

The repository documents one lesson in particular: **chasing the public leaderboard failed** (public 0.95800 became
private 0.94609), and rebuilding the stack with strict out-of-fold validation recovered a **private 0.94985**,
which is a **5th-place equivalent** of 3,769 teams (late submission, so not officially ranked; the winner scored
0.95019).

| Submission | Public LB | Private LB |
|---|---:|---:|
| Public-board peak (`K_95801_full.csv`) | 0.95800 | 0.94609 |
| **Final, `18_champ_Z1_lt_131.csv`** | 0.95309 | **0.94985** |

> **Read before quoting the number.** The 20 late submissions were scored against the private labels, so the
> choice of ideas was informed by private feedback, and gaps of a few `1e-5` among the top variants are far
> below the noise of the private split. See [docs/RESULTS.md](docs/RESULTS.md) and the notebook's
> Sections 0 and 6.

## Repository layout

```
src/s6e11/engine.py      pure-NumPy engine: exact AUC, rank transforms, L2 logistic stacker (Newton),
                         paired-bootstrap gate, zero-fraud-zone parking, scale audit
scripts/                 pipeline stages (make_meta -> build_pool -> ... -> build_notebook); see docs/PIPELINE.md
notebooks/stacking_recovery/
    *.ipynb              executed, self-contained analysis notebook
    bundle/              12 MB checksummed data bundle the notebook runs on (also a Kaggle dataset)
    kernel-metadata.json Kaggle kernel descriptor
tests/                   unit tests for the engine; integrity tests for the bundle, submission and notebook
docs/                    METHODOLOGY.md, PIPELINE.md, RESULTS.md, archive/ (older research notes)
docker/gpt2_storyteller/ CPU Docker image replicating the public GPT-2 + GReaT approach locally
```

**On Kaggle:** [notebook](https://www.kaggle.com/code/moranzavdi/s6e11-stacking-recovery-private-0-94985) and [data bundle](https://www.kaggle.com/datasets/moranzavdi/s6e11-recovery-bundle-0-94985), both public.

Competition data, prediction banks, caches and submission CSVs are **not** committed (they live in git-ignored
local directories, see [docs/PIPELINE.md](docs/PIPELINE.md)).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # numpy, pytest, nbformat
pytest                           # 21 tests, about 2 s
python scripts/build_notebook.py # re-executes the notebook from bundle/ (about 40 s)
```

Use the engine directly:

```python
import numpy as np
from s6e11 import fast_auc, paired_gate_check, apply_zero_zones

meta = np.load("notebooks/stacking_recovery/bundle/meta_slim.npz")
oof = np.load("notebooks/stacking_recovery/bundle/champ_noTab_orth37_cbag_oof.npy")
y, folds = meta["y"].astype(int), meta["folds"].astype(int)

print(fast_auc(y, oof))                                          # 0.952726
parked = apply_zero_zones(oof, [meta["tr_risk"] < 13.1])         # park fraud-free rows at the bottom
print(paired_gate_check(y, folds, oof, parked))                  # +2.76e-5, 5/5 folds, p05 +2.41e-5
```

## Method in one paragraph

Base models (our own GBDT / GPT-2 language-model / GLM members plus public-notebook OOF banks) are audited for
leakage and OOF-vs-test scale mismatches, ranked-transformed, and combined by an L2-regularised logistic
regression whose per-column penalty grows with the size of a correlation cluster of near-duplicate models.
Orthogonal partial-signal columns, `C`-bagging and a conservative zero-fraud zone
(`merchant_risk_score < 13.1`, no fraud in training) complete the champion. Every change must clear a gate on
a fixed `StratifiedKFold(5, shuffle=True, random_state=42)`: pooled delta, fold wins and a paired bootstrap.
Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Reproducibility

- **From a clean clone:** the notebook, tests and bundle rebuild need only NumPy. Every bundle file is verified
  against `bundle/MANIFEST.json`, and the notebook fails if any number quoted in its text disagrees with the data.
- **Regenerating the stacker experiments** requires the full 700k x 380 OOF/test matrices built from local and
  public-notebook predictions, which are not distributed here. The exact steps, directories and timings are in
  [docs/PIPELINE.md](docs/PIPELINE.md).
- Earlier research code, logs and notebooks were removed from the working tree but remain in git history:
  `git checkout archive/pre-cleanup-2026-12-06`.

## Credits

The stack builds on the public work of the Kaggle community and on the write-ups of the top teams: 2nd place
[Altan Sener](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution),
4th place [Ole-Jakob](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/4th-place-solution-writeup),
and the 7th, 10th and 41st place write-ups listed in the notebook. Public notebook authors whose OOF banks
populate the pool include goodpjw2008, megayak, yukuo14, davutkursun, xiffly, masayakawamata, malyshevdanil,
muhakabartay, areebbb and amanatar. Please upvote their work.

## License

Apache-2.0 for the code in this repository (see [LICENSE](LICENSE)). Upstream notebooks and datasets keep
their own licenses, and Kaggle competition rules apply to any use or redistribution of predictions.
