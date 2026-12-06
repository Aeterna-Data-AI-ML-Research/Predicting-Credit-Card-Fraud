# Contributing

Thanks for looking at this project. It is a research repository for one Kaggle competition, kept small and
reproducible.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Ground rules

- **Validation first.** A change to the stack is only claimed as an improvement if it passes the gate in
  `docs/METHODOLOGY.md` (pooled delta, fold wins and paired bootstrap on the fixed 5-fold split). Never select on
  the public leaderboard.
- **No large or competition data in git.** Raw data, prediction banks, caches and submission CSVs stay in the
  git-ignored local directories listed in `docs/PIPELINE.md`. The only data committed is the small, checksummed
  notebook bundle.
- **Keep the notebook honest.** Numbers quoted in markdown must be covered by the notebook's consistency-check
  cell, which fails the run on any mismatch. After changing pipeline outputs run `make bundle notebook test`.
- **Code style:** type hints and short docstrings on public functions; NumPy only in `src/s6e11`.
- Add or update tests in `tests/` for any change to `src/s6e11/engine.py`.

## Reporting issues

Please include the command you ran, the Python and NumPy versions, and the full traceback.
