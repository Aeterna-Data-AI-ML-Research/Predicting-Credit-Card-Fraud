# Reproducing the pipeline

There are two levels of reproducibility.

## Level 1: from a clean clone (minutes, NumPy only)

Everything downstream of the stacker fits is reproducible from the checked-in data bundle.

```bash
pip install -e ".[dev]"        # numpy + pytest + nbformat
pytest                         # engine unit tests + bundle/notebook integrity tests
python scripts/build_notebook.py   # re-executes the notebook (~40 s) and rewrites the .ipynb
```

The notebook (`notebooks/s6e11_private_recovery_094985/`) only reads `bundle/`, verifying every file
against `bundle/MANIFEST.json`. It also runs on Kaggle: upload `bundle/` as a dataset (see
`bundle/dataset-metadata.json`) and attach it; the notebook searches `/kaggle/input`.

## Level 2: regenerating the stacker results (hours, needs local data)

The experiments need the full 700k x 380 OOF/test prediction matrices. These are built from our own
prediction files plus OOF banks published in public Kaggle notebooks, **none of which are in this
repository** (size and licensing). The scripts expect these git-ignored directories, relative to the
repository root:

| Directory | Contents |
|---|---|
| `data/`, `original/` | competition files from `kaggle competitions download -c playground-series-s6e11` |
| `preds/`, `out/` | our OOF/test banks (`*_oof.npy`, `*_test.npy`) |
| `external/`, `artifacts/public_outputs_*` | downloaded public notebook outputs and OOF banks |
| `tmp/dec6_cache/` | intermediate matrices written by the pipeline (about 4 GB) |
| `logs/dec6/` | JSON reports written by the pipeline |
| `submissions/dec6_late/` | the 20 submission CSVs |

Run from the repository root, in order:

| # | Script | Output |
|---|---|---|
| 0 | `scripts/make_meta.py --folds <folds42.npy>` | `tmp/dec6_cache/meta.npz`: labels, folds, ids, raw features (drop `--folds` if scikit-learn is installed; both routes give identical folds) |
| 1 | `scripts/build_pool.py` | audited clean / partial / quarantine pools in `tmp/dec6_cache/` (about 12 min) |
| 2 | `scripts/precompute_caches.py` | rank / logit / probit caches (run once; needs RAM for one matrix at a time) |
| 3 | `scripts/run_experiments.py` | `logs/dec6/experiments_report.json` and candidate OOF/test files (about 50 min) |
| 4 | `scripts/build_champion.py` | `logs/dec6/champion_report.json` and the 20 CSVs in `submissions/dec6_late/` (about 6 min) |
| 5 | `scripts/analyze_champion.py` | `logs/dec6/champion_diagnostics.json` |
| 6 | `scripts/submit_late.py` | submits the CSVs with the Kaggle CLI, writes `logs/dec6/late_submissions_scores.json` |
| 7 | `scripts/fetch_kaggle_snapshots.py` | leaderboard / submission snapshots in `tmp/lb_dl/` |
| 8 | `scripts/build_notebook_bundle.py` | refreshes `notebooks/.../bundle/` and its checksums |
| 9 | `scripts/build_notebook.py` | re-executes and saves the notebook |

Notes:

- Steps 6-7 need the Kaggle CLI and credentials (`pip install kaggle`; optionally set `KAGGLE_BIN`).
  Step 6 uses Kaggle submissions; the competition is closed, so these count as late submissions.
- Timings are from an Apple-silicon laptop. Memory is tight: never load more than one ~1.5 GB float32
  matrix at once, and keep the working directory on a fast disk (column-strided `mmap` on exFAT stalls).
- Folds are `StratifiedKFold(5, shuffle=True, random_state=42)` over the training labels; `make_meta.py`
  stores them in `meta.npz`, and every later stage reuses that array.

## Earlier work

The ~400 earlier research scripts, logs, notebooks and submission files that preceded this pipeline were
removed from the working tree. They are intact in git history:

```bash
git checkout archive/pre-cleanup-2026-12-06   # full tree before the cleanup
```

Short research notes from that period are kept in `docs/archive/`.
