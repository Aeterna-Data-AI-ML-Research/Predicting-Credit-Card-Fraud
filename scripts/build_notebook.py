#!/usr/bin/env python3
"""Build, live-execute, validate, and export the S6E11 Dec-6 recovery notebook.

The notebook is self-contained: it only needs the ``bundle/`` folder produced by
``scripts/build_notebook_bundle.py`` (also publishable as a Kaggle dataset) plus NumPy.
This script writes the ``.ipynb``, executes every code cell in-process (so outputs are stored
in the file without needing Jupyter/pandas/matplotlib), validates it with ``nbformat`` and
copies the verified ``submission.csv`` next to it.
"""

from __future__ import annotations

import contextlib
import io
import os
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "stacking_recovery"
NB_PATH = NB_DIR / "stacking_recovery.ipynb"


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


def build_cells():
    cells = []

    # ------------------------------------------------------------------ 0. Title / overview
    cells.append(md(r"""
# S6E11 | Stacking Recovery: Private LB 0.94985 (late submission, 5th-place equivalent)

**Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) · **Metric:** ROC-AUC · **Task:** rank 299,984 test transactions by fraud risk (`id,is_fraud` submission).

**Code & docs:** [GitHub repository](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud) (engine `src/s6e11/engine.py`, [pipeline](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/main/docs/PIPELINE.md), [methodology](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/main/docs/METHODOLOGY.md), [results](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud/blob/main/docs/RESULTS.md)) · **Data bundle:** [Kaggle dataset](https://www.kaggle.com/datasets/moranzavdi/s6e11-recovery-bundle-0-94985)

## TL;DR

During the competition our public-board-chasing submissions fell hard on the private leaderboard (public `0.95800` → private `0.94609`). After the deadline we rebuilt the stack using the validation discipline described in the top-placed write-ups, scored 20 *late* submissions, and reached **Private `0.94985` / Public `0.95309`** with `18_champ_Z1_lt_131.csv`. On the final private leaderboard (3,769 teams) that score is **5th-place equivalent**: four teams scored higher, and the next one below was `0.94982`.

> **Read this before trusting the headline number.** Late submissions are not ranked, and the rank is only an *equivalent*. The 20 late submissions were scored against the private labels, so the *ordering of ideas* in this notebook was informed by private feedback (details in Section 0). Differences of a few `1e-5` between the top variants are far below the noise level of the private split (Section 6). Treat `0.94985` as "in the top-5 band", not as an unbiased estimate.

## Contents

| # | Section | What it shows |
|---|---|---|
| – | Reproducibility & provenance | what is recomputed live vs. loaded from logs; how to regenerate |
| 0 | Selection protocol & disclosure | how the final file was chosen, and what that means for the score |
| 1 | Shake-up forensics | why the public peak collapsed; Public−CV diagnostics |
| 2 | Scale audit | OOF-vs-Test scale mismatches; LogitRank vs NativeLogit |
| 3 | Family ablations & cluster penalties | what the stack actually relies on |
| 4 | Champion architecture & gates | gate scoreboard, zero-fraud zone, ablation ladder |
| 5 | Rank-correlation anatomy & final export | correlations between submissions; verified `submission.csv` |
| 6 | Limitations | what this analysis can and cannot claim |
| – | References & change log | sources, and corrections to earlier versions of this notebook |

## Ideas borrowed from the write-ups (with links)

- **2nd place — Altan Sener** ([write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution); private `0.95006`): a single strict `StratifiedKFold(5, shuffle, rs=42)` validation gate (≥ `+1e-5` over a near-copy control, ≥ 4/5 fold wins, 95% paired-bootstrap `p05 > 0`, 2nd-seed check), per-cluster regularisation of near-duplicate recipes, `LAPS` (bootstrap pair forward selection) and a conservative zero-fraud zone (`merchant_risk_score < 12.8`).
- **4th place — Ole-Jakob** ([write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/4th-place-solution-writeup); private `0.94989`): native-logit precision in the fraud tail, orthogonal partial-signal columns under strong L2, and rejecting wide zero-zones / public-tuned artifacts.
- **7th place** (MILANFX on the leaderboard; [write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/7th-place-solution-a-simple-logreg-blender)): an OOF-vs-Test rank/scale consistency audit before stacking.
- **10th place** (credited to Oppenheimer in our notes; [write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/10th-place-one-small-trick-that-held-up-on-privat)): hard-row (`0.05 < p < 0.95`) stacker weighting.
- **41st place** ([write-up](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/41st-place-silver-provenance-checked-oof-stack)): provenance-checked OOF stacks and `C`-bagging across regularisation strengths (credited to Tranbadat in our notes). Tail-weighted loss comes from gtuli (31st on the private board).

*Attribution of each technique to its write-up follows our notes of those write-ups; we did not re-check every detail against the full texts.*
"""))

    # ------------------------------------------------------------------ 1. Reproducibility
    cells.append(md(r"""
## Reproducibility & provenance

**Runtime:** a few seconds on CPU, < 1 GB RAM, **NumPy only** (no pandas / sklearn / matplotlib; figures are inline SVG). No internet, GPU or Kaggle credentials needed.

**Inputs:** the `bundle/` folder (≈ 12 MB), found automatically in this order: `$S6E11_BUNDLE`, `./bundle`, `../bundle`, any folder under `/kaggle/input/` that contains `MANIFEST.json`. Every bundle file is verified against its SHA-256 in `MANIFEST.json` before use.

| Bundle file | What it is | Origin |
|---|---|---|
| `meta_slim.npz` | train labels, 5-fold ids (`StratifiedKFold(5, shuffle=True, random_state=42)`), test ids, `merchant_risk_score` for train/test | competition data + fold file `out/v52_v53/folds42.npy` |
| `pool_meta.json` | the 380 clean + 40 partial + 83 quarantined model descriptors (name, origin, family, solo AUC) | `scripts/build_pool.py` |
| `experiments_report.json`, `champion_report.json`, `champion_diagnostics.json` | stacker experiment results, champion variants, weight/correlation diagnostics | `scripts/run_experiments.py`, `build_champion.py`, `analyze_champion.py` |
| `scale_audit.json` | per-model OOF / Test `min, max, mean, std` | `scripts/build_notebook_bundle.py` |
| `champ_noTab_orth37_cbag_oof.npy` | champion out-of-fold predictions (700k rows) | `build_champion.py` |
| `final_submission_18_champ_Z1_lt_131.csv` | the submitted file | `build_champion.py` |
| `late_submissions_scores.json`, `kaggle_snapshot/*` | Kaggle scores for our 20 late submissions; private/public leaderboards and our submission list, captured with the Kaggle CLI on 2026-12-06 | `scripts/submit_late.py`, `kaggle competitions leaderboard/submissions` |
| `s6e11_engine.py` | pure-NumPy engine (exact L2 logistic regression, AUC, paired bootstrap gate, zero-zone parking) | `src/s6e11/engine.py` |

**What this notebook recomputes live vs. what it only reports**

| Computed live in this notebook | Loaded from earlier pipeline runs (reported, not re-run here) |
|---|---|
| OOF AUC and per-fold AUC of the champion; the zero-zone paired-bootstrap gates; scale-mismatch detection; Public−CV diagnostics; leaderboard rank equivalents; gate scoreboard; submission schema / SHA-256 / zero-zone checks; cross-checks that every number quoted in the text matches the data | the fitting of the 380-model L2 stacks, family leave-one-out, LAPS, clustering, hedge and quarantine experiments. They need the full 700k × 380 OOF/Test matrices built from public notebook outputs (≈ 50 min for the experiments, ≈ 6 min for the champion on an Apple-silicon laptop) and are *not* part of the bundle. |

To regenerate the loaded results from the repository, run in order: `scripts/build_pool.py` → `precompute_caches.py` → `run_experiments.py` → `build_champion.py` → `analyze_champion.py` → `submit_late.py` → `build_notebook_bundle.py` → `build_notebook.py`.

**Determinism:** there is no stochastic fitting in this notebook. The paired bootstrap uses `seed=42`, `n_boot=200`. Upstream stackers are deterministic exact Newton L2-logistic regressions; folds are fixed by `random_state=42` (second-seed check uses `random_state=7`).
"""))

    # ------------------------------------------------------------------ A. Setup
    cells.append(code(r"""
# ---- Setup: imports, bundle discovery, integrity checks, data loading -------------------
import csv
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

# Inline-HTML helper: real Jupyter renders it; the offline builder captures it as an output.
_HTML_BUFFER = []
def show_html(html_str: str) -> None:
    _HTML_BUFFER.append(html_str)
    try:
        from IPython.display import display, HTML
        display(HTML(html_str))
    except ImportError:
        pass


def html_table(headers, rows, caption=None):
    # Render a small table; first column left-aligned, the others right-aligned.
    th = "".join(
        f"<th style='text-align:{'left' if i == 0 else 'right'};padding:4px 10px;border-bottom:2px solid #cbd5e1;white-space:nowrap'>{h}</th>"
        for i, h in enumerate(headers)
    )
    body = ""
    for r in rows:
        tds = "".join(
            f"<td style='text-align:{'left' if i == 0 else 'right'};padding:3px 10px;border-bottom:1px solid #f1f5f9;white-space:nowrap'>{c}</td>"
            for i, c in enumerate(r)
        )
        body += f"<tr>{tds}</tr>"
    cap = f"<caption style='caption-side:top;text-align:left;font-weight:600;padding:4px 0'>{caption}</caption>" if caption else ""
    return (f"<table style='border-collapse:collapse;font-family:system-ui,sans-serif;font-size:12px'>{cap}"
            f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")


def find_bundle() -> Path:
    # Locate the data bundle (local checkout, env override, or an attached Kaggle dataset).
    cands = []
    if os.environ.get("S6E11_BUNDLE"):
        cands.append(Path(os.environ["S6E11_BUNDLE"]))
    here = Path.cwd()
    cands += [here / "bundle", here.parent / "bundle"]
    kin = Path("/kaggle/input")
    if kin.exists():
        cands += [p.parent for p in sorted(kin.glob("**/MANIFEST.json"))]
    for c in cands:
        if (c / "MANIFEST.json").exists():
            return c
    raise FileNotFoundError("bundle/ with MANIFEST.json not found; set S6E11_BUNDLE or attach the bundle dataset. /kaggle/input has: " + str([str(p) for p in kin.glob("**/*")][:20]))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BUNDLE = find_bundle()
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()

manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
for rel, info in manifest.items():
    assert sha256_of(BUNDLE / rel) == info["sha256"], f"checksum mismatch: {rel}"

sys.dont_write_bytecode = True  # keep the bundle folder free of __pycache__
sys.path.insert(0, str(BUNDLE))
from s6e11_engine import apply_zero_zones, fast_auc, paired_gate_check  # noqa: E402

meta = np.load(BUNDLE / "meta_slim.npz")
y = meta["y"].astype(np.int64)
folds = meta["folds"].astype(np.int64)
tr_risk = meta["tr_risk"].astype(np.float64)
te_risk = meta["te_risk"].astype(np.float64)
te_id = meta["te_id"].astype(np.int64)


def load_json(name):
    return json.loads((BUNDLE / name).read_text())


pool_meta = load_json("pool_meta.json")
exp_rep = load_json("experiments_report.json")
champ_rep = load_json("champion_report.json")
champ_diag = load_json("champion_diagnostics.json")
late_scores = load_json("late_submissions_scores.json")
scale_audit = load_json("scale_audit.json")
historical = load_json("historical_milestones.json")

clean_meta = pool_meta["clean_models"]
part_meta = pool_meta["partial_models"]
quar_meta = pool_meta.get("quarantine_models", [])
A_SEC = exp_rep["sections"]["A_pool_and_family_loo"]
B_SEC = exp_rep["sections"]["B_scales_and_tranbadat"]
C_SEC = exp_rep["sections"]["C_winning_stackers"]
D_SEC = exp_rep["sections"]["D_partial_signals"]
E_SEC = exp_rep["sections"]["E_zero_fraud_zones"]
F_SEC = exp_rep["sections"]["F_public_hedge_and_quarantine"]

# Structural sanity checks on the inputs
assert len(y) == len(folds) == len(tr_risk) == 699_960 and len(te_id) == len(te_risk) == 299_984
assert set(np.unique(folds)) == {0, 1, 2, 3, 4}

n_own = sum(1 for m in clean_meta if m["origin"] == "own")
n_pub = sum(1 for m in clean_meta if m["origin"] == "public")
print(f"Python {platform.python_version()} | NumPy {np.__version__} | bundle: {BUNDLE} ({len(manifest)} files, checksums OK)")
print(f"Train rows     : {len(y):,} | positives (is_fraud=1): {int(y.sum()):,} ({100*y.mean():.4f}%)")
print(f"Test rows      : {len(te_id):,}")
print(f"Clean L1 pool  : {len(clean_meta)} models ({n_own} own, {n_pub} public)")
print(f"Partial pool   : {len(part_meta)} columns (37 orthogonal partial signals + 3 vetoed)")
print(f"Quarantine pool: {len(quar_meta)} items (Stage-2 / WideLM / 10-fold / pseudo-label) excluded from clean CV")
print("5-fold (rows, positives):", [(int((folds == k).sum()), int(y[folds == k].sum())) for k in range(5)])
print("Top 5 solo L1 models:")
for m in sorted(clean_meta, key=lambda r: -r["auc"])[:5]:
    print(f"  {m['name']:36s} | origin={m['origin']:6s} | family={m['family']:14s} | AUC={m['auc']:.6f}")
"""))

    # ------------------------------------------------------------------ Section 0 text
    cells.append(md(r"""
## 0. Selection protocol & disclosure

How the numbers in this notebook came about, in order:

1. **Competition period (to 2026-11-30).** We submitted within the daily limit and, over time, drifted into public-board chasing (e.g. `K_95801_full.csv`). Those submissions are the "historical" rows below.
2. **After the deadline (2026-12-06)** we rebuilt the stack from an audited pool (380 clean "pure L1" models, 40 partial-signal columns, 83 quarantined items excluded) and scored **20 late submissions** — each submission shows its public *and* private score immediately. They are listed in full in Section 1; none were dropped.
3. **A CV-only rule gives the same final file.** Among the clean candidates (files 06–18), the highest 5-fold OOF AUC (`SKF(5, rs=42)`) belongs to `18_champ_Z1_lt_131` (checked in Section 4). We did not pre-register this rule, but it shows that the final *pick among the 20 files* does not need private labels.
4. **What did depend on private feedback:** which families of ideas we kept exploring (e.g. keeping the quantile-aligned `NativeLogit` scale around, rejecting the Amanatar hedge, the quarantine verdict) and the `<12.8` → `<13.1` zone threshold. We had seen the private scores of the earlier late submissions when we made those calls. The final score is therefore **not** an unbiased out-of-sample estimate of the method.

The headline "rank equivalent" counts how many of the 3,769 teams on the final private leaderboard scored strictly higher than a given private score; ties do not count against us.
"""))

    # ------------------------------------------------------------------ B. Headline table
    cells.append(code(r"""
# ---- Headline milestones: scores come from the Kaggle snapshots, not from typed-in numbers ----
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

snap_dir = BUNDLE / "kaggle_snapshot"
subs_snap = {r["ref"]: r for r in read_csv(snap_dir / "submissions_snapshot.csv")}
priv_lb = read_csv(snap_dir / "private_leaderboard.csv")
pub_lb = read_csv(snap_dir / "public_leaderboard.csv")
priv_scores = np.array([float(r["score"]) for r in priv_lb])
N_TEAMS = len(priv_lb)

def rank_equiv(private_score: float) -> int:
    # 1 + number of teams whose final private score is strictly higher.
    return 1 + int((priv_scores > private_score + 1e-12).sum())

# Cross-check: every late-submission score in the log must match Kaggle's own submission list.
for row in late_scores:
    snap = subs_snap[row["ref"]]
    assert snap["fileName"] == row["file"], (snap["fileName"], row["file"])
    assert abs(float(snap["publicScore"]) - row["publicScore"]) < 1e-9
    assert abs(float(snap["privateScore"]) - row["privateScore"]) < 1e-9
assert len(late_scores) == 20

# Historical milestones: scores from the snapshot when the ref is still in Kaggle's 200-row window.
hist_rows = []
for h in historical:
    if h["ref"] in subs_snap:
        pub, priv, verified = float(subs_snap[h["ref"]]["publicScore"]), float(subs_snap[h["ref"]]["privateScore"]), True
    else:
        pub, priv, verified = h["public"], h["private"], False
    hist_rows.append({**h, "public": pub, "private": priv, "verified": verified})

by_file = {r["file"]: r for r in late_scores}
oof_lookup = {
    "01_pub_muhakabartay_own_only.csv": 0.951350,   # CV quoted in the Kaggle submission description
    "02_pub_nilanjansaha123_trie_gpt2.csv": 0.951100,
    "03_pub_davutkursun_wall_92mem.csv": 0.952610,
    "04_pub_davutkursun_what_worked.csv": 0.952690,
    "05_pub_amanatar_sovereign_095340.csv": None,   # external file, no honest OOF
    "06_own32_logit_rank_Z1_128.csv": A_SEC["own_32_logit_rank_c01"]["oof_auc"],   # OOF is before the Z1 parking
    "07_pub348_logit_rank.csv": A_SEC["public_348_logit_rank_c01"]["oof_auc"],
    "08_all380_uniform_rank.csv": B_SEC["uniform_rank_c05"]["oof_auc"],
    "09_all380_native_logit_std.csv": A_SEC["all_380_native_logit_std_c02"]["oof_auc"],
    "10_all380_logit_rank.csv": A_SEC["all_380_logit_rank_c01"]["oof_auc"],
    "11_all380_tranbadat_cbag.csv": B_SEC["tranbadat_L_cbag"]["oof_auc"],
    "12_laps16_uniformR.csv": C_SEC["laps16_uniformR"]["oof_auc"],
    "13_altan_fixed_S1_L.csv": champ_rep["models"]["altan_fixed_S1_L_noTab"]["oof_auc"],
    "14_altan_85S1_15LAPS_L.csv": champ_rep["models"]["altan_fixed_85_laps15"]["oof_auc"],
    "15_opp25_global75.csv": C_SEC["oppenheimer_blend_w25"]["oof_auc"],
    "16_champ_noTab_orth37_cbag_noZ.csv": champ_rep["models"]["champ_cbag_noZ"]["oof_auc"],
    "17_champ_Z1_lt_128.csv": champ_rep["models"]["champ_Z1_128"]["oof_auc"],
    "18_champ_Z1_lt_131.csv": champ_rep["models"]["champ_Z1_131"]["oof_auc"],
    "19_champ_Z1_128_hedge_ama30.csv": champ_rep["models"]["champ_Z1_128_hedge_ama30"]["oof_auc"],
    "20_quarantine_tainted_leak.csv": F_SEC["quarantine_tainted_L_c01"]["oof_auc"],
}
hist_cv = {h["key"]: h["cv"] for h in hist_rows}

def fmt_cv(cv):
    return f"{cv:.6f}" if cv is not None else "&mdash;"

headline = []
for h in hist_rows:
    gap = f"{1e5*(h['public']-h['private']):+.0f}"
    mark = "" if h["verified"] else " &dagger;"
    headline.append([h["label"] + mark, fmt_cv(h["cv"]), f"{h['public']:.5f}", f"{h['private']:.5f}", gap, f"{rank_equiv(h['private']):,}"])
for fn, label in [
    ("06_own32_logit_rank_Z1_128.csv", "Dec 6 late 06: own 32 models + Z1&lt;12.8"),
    ("09_all380_native_logit_std.csv", "Dec 6 late 09: all 380 clean, NativeLogitStd"),
    ("10_all380_logit_rank.csv", "Dec 6 late 10: all 380 clean, LogitRank"),
    ("18_champ_Z1_lt_131.csv", "<b>Dec 6 late 18: champion (submitted file)</b>"),
]:
    r = by_file[fn]
    headline.append([label, fmt_cv(oof_lookup[fn]), f"{r['publicScore']:.5f}", f"{r['privateScore']:.5f}",
                     f"{1e5*(r['publicScore']-r['privateScore']):+.0f}", f"{rank_equiv(r['privateScore']):,}"])
show_html(html_table(
    ["Submission", "5-fold OOF AUC", "Public LB", "Private LB", "Public&minus;Private (e-5)", f"Private rank equiv. (of {N_TEAMS:,})"],
    headline, caption="Milestones (scores from the Kaggle snapshots in bundle/kaggle_snapshot)"))

champ_priv = by_file["18_champ_Z1_lt_131.csv"]["privateScore"]
print("\nFinal private leaderboard, top 8 (snapshot):")
for i, r in enumerate(priv_lb[:8], 1):
    print(f"  {i}. {r['teamName']:24s} {float(r['score']):.5f}")
print(f"Champion private {champ_priv:.5f}: {rank_equiv(champ_priv - 1e-12) - 1} teams strictly higher "
      f"-> rank equivalent {rank_equiv(champ_priv)} of {N_TEAMS:,} (late submissions are not ranked).")
top_pub = pub_lb[0]
print(f"Public-board leader at snapshot time: {top_pub['teamName']} {float(top_pub['score']):.5f} "
      f"(our best public file scored {max(r['publicScore'] for r in late_scores + [{'publicScore': h['public']} for h in hist_rows]):.5f}).")
print("\n† ref 58078477 is older than Kaggle's 200-row submission window; its scores are carried over from earlier records and could not be re-verified.")
"""))

    # ------------------------------------------------------------------ Section 1 text
    cells.append(md(r"""
## 1. Shake-up forensics: why `0.95800` public collapsed to `0.94609` private

The public split is 20% of the test rows (about 60k rows, roughly 1,000 positives); the private split is the other 80%. Chaining small public gains (`0.9549 → 0.9579 → 0.95800`) fit the noise of the small public split, so the best public file lost ~1,200e-5 on private.

Three observations from the 20 late submissions (all numbers in the table and checks below come straight from the data):

1. **Leaked stack inflates CV and loses on private.** Adding the 83 quarantined predictions (pseudo-labelled / Stage-2 / WideLM / 10-fold items) to the 5-fold stack raised OOF AUC by about `+63.6e-5` (`0.953299`) but **lowered** private to `0.94840`, −140e-5 below the clean all-380 LogitRank stack (`0.94980`).
2. **Public − CV as a health indicator.** For the clean stacks the public score sits a *small, stable* amount above the OOF AUC (printed below: +15e-5 to +37e-5 for files 07, 09, 10, 11, 13–18). The leaked file shows the opposite sign (CV *above* public by ~195e-5), and the Amanatar hedge shows the largest positive gap (+49e-5). We use this as a *heuristic*, not a proof: an earlier version of this notebook quoted a narrower range and an Altan "+0.00043 benchmark" that we could not reproduce from the data, so those statements were removed.
3. **A public-looking hedge lost private.** Blending 30% of the public `Amanatar` file into the champion (file 19) added `+10.4e-5` OOF and `+25e-5` public over file 17, but lost `−9e-5` private (`0.94975` vs `0.94984`). This is consistent with the write-ups' warning about mixing in public artifacts with mismatched folds, although one pair of submissions cannot establish it.
"""))

    # ------------------------------------------------------------------ C. Trajectory + scatter
    cells.append(code(r"""
# ---- All 24 scored files: OOF CV, Public, Private, Public-CV; then a Public-vs-Private scatter ----
rows_all = []
for h in hist_rows:
    rows_all.append(("HIST: " + h["label"].split("(")[0].strip(), h["cv"], h["public"], h["private"]))
for r in late_scores:
    rows_all.append((r["file"], oof_lookup.get(r["file"]), r["publicScore"], r["privateScore"]))

print(f"{'Submission':52s} | {'OOF CV':>8s} | {'Public':>7s} | {'Private':>7s} | {'Pub-Priv(e-5)':>13s} | {'Pub-CV(e-5)':>11s}")
print("-" * 112)
for name, cv, pub, priv in rows_all:
    cvs = f"{cv:.6f}" if cv else "   -    "
    pc = f"{1e5*(pub-cv):+11.1f}" if cv else "          -"
    print(f"{name:52s} | {cvs:>8s} | {pub:7.5f} | {priv:7.5f} | {1e5*(pub-priv):+13.1f} | {pc}")

CLEAN_STACKS = ["07_pub348_logit_rank.csv", "09_all380_native_logit_std.csv", "10_all380_logit_rank.csv",
                "11_all380_tranbadat_cbag.csv", "13_altan_fixed_S1_L.csv", "14_altan_85S1_15LAPS_L.csv",
                "15_opp25_global75.csv", "16_champ_noTab_orth37_cbag_noZ.csv", "17_champ_Z1_lt_128.csv",
                "18_champ_Z1_lt_131.csv"]
gaps = {f: 1e5 * (by_file[f]["publicScore"] - oof_lookup[f]) for f in CLEAN_STACKS}
GAP_MIN, GAP_MAX = min(gaps.values()), max(gaps.values())
LEAK_GAP = 1e5 * (by_file["20_quarantine_tainted_leak.csv"]["publicScore"] - oof_lookup["20_quarantine_tainted_leak.csv"])
HEDGE_GAP = 1e5 * (by_file["19_champ_Z1_128_hedge_ama30.csv"]["publicScore"] - oof_lookup["19_champ_Z1_128_hedge_ama30.csv"])
print(f"\nPublic-CV on {len(CLEAN_STACKS)} clean stacks: {GAP_MIN:+.1f}e-5 .. {GAP_MAX:+.1f}e-5 | hedge(19): {HEDGE_GAP:+.1f}e-5 | leak(20): {LEAK_GAP:+.1f}e-5")

# ---- Scatter: Public (x) vs Private (y). Point list is a display subset of the table above. ----
POINTS = [  # (label, public, private, colour, kind)
    ("Nov30 public peak", hist_rows[0]["public"], hist_rows[0]["private"], "#dc2626", "trap"),
    ("Nov07 best (&dagger;)", hist_rows[3]["public"], hist_rows[3]["private"], "#64748b", "hist"),
    ("Nov30 Stage-I1", hist_rows[2]["public"], hist_rows[2]["private"], "#64748b", "hist"),
]
for fn, label, col, kind in [
    ("01_pub_muhakabartay_own_only.csv", "01 Muhakabartay", "#94a3b8", "pub"),
    ("03_pub_davutkursun_wall_92mem.csv", "03 Davut92", "#0284c7", "pub"),
    ("04_pub_davutkursun_what_worked.csv", "04 DavutWideZ12", "#f59e0b", "trap"),
    ("05_pub_amanatar_sovereign_095340.csv", "05 Amanatar", "#dc2626", "trap"),
    ("06_own32_logit_rank_Z1_128.csv", "06 Own32+Z1", "#0d9488", "clean"),
    ("08_all380_uniform_rank.csv", "08 UniformR", "#94a3b8", "clean"),
    ("09_all380_native_logit_std.csv", "09 NativeLogit", "#16a34a", "clean"),
    ("10_all380_logit_rank.csv", "10 LogitRank", "#22c55e", "clean"),
    ("14_altan_85S1_15LAPS_L.csv", "14 Altan 85/15", "#16a34a", "clean"),
    ("18_champ_Z1_lt_131.csv", "18 Champion", "#15803d", "champ"),
    ("19_champ_Z1_128_hedge_ama30.csv", "19 Hedge Ama30", "#f59e0b", "trap"),
    ("20_quarantine_tainted_leak.csv", "20 Quarantine", "#dc2626", "trap"),
]:
    POINTS.append((label, by_file[fn]["publicScore"], by_file[fn]["privateScore"], col, kind))

def nice_range(vals, pad):
    lo, hi = min(vals), max(vals)
    return lo - pad, hi + pad

W, H = 740, 340
ml, mr, mt, mb = 72, 24, 34, 46
x0, x1 = nice_range([p[1] for p in POINTS], 0.0005)
y0, y1 = nice_range([p[2] for p in POINTS] + [priv_scores[1]], 0.0003)
sx = lambda v: ml + (v - x0) / (x1 - x0) * (W - ml - mr)
sy = lambda v: H - mb - (v - y0) / (y1 - y0) * (H - mt - mb)

svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:740px;font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">']
svg.append(f'<text x="{ml}" y="22" font-size="13" font-weight="600" fill="#0f172a">Public LB (x) vs final Private LB (y)</text>')
for gx in np.linspace(x0, x1, 6):
    svg.append(f'<line x1="{sx(gx):.1f}" y1="{mt}" x2="{sx(gx):.1f}" y2="{H-mb}" stroke="#f1f5f9"/>')
    svg.append(f'<text x="{sx(gx):.1f}" y="{H-mb+16}" text-anchor="middle" font-size="10" fill="#64748b">{gx:.4f}</text>')
for gy in np.linspace(y0, y1, 6):
    svg.append(f'<line x1="{ml}" y1="{sy(gy):.1f}" x2="{W-mr}" y2="{sy(gy):.1f}" stroke="#f1f5f9"/>')
    svg.append(f'<text x="{ml-8}" y="{sy(gy)+3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{gy:.4f}</text>')
alt = next(r for r in priv_lb if r["teamName"] == "Altan Sener")
for ref_y, lbl, col in [(priv_scores[4], "5th on final private board", "#0f766e"), (float(alt["score"]), "2nd: Altan Sener", "#6366f1")]:
    svg.append(f'<line x1="{ml}" y1="{sy(ref_y):.1f}" x2="{W-mr}" y2="{sy(ref_y):.1f}" stroke="{col}" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{W-mr-4}" y="{sy(ref_y)-4:.1f}" text-anchor="end" font-size="9.5" fill="{col}">{lbl} ({ref_y:.5f})</text>')
OFFS = {"18 Champion": (10, -8), "09 NativeLogit": (-10, -12), "14 Altan 85/15": (-12, 12), "10 LogitRank": (10, 12),
        "06 Own32+Z1": (8, -6), "19 Hedge Ama30": (8, 4), "04 DavutWideZ12": (8, 4), "03 Davut92": (8, -4),
        "05 Amanatar": (8, 4), "20 Quarantine": (8, 4), "Nov30 public peak": (-12, -10), "Nov07 best (&dagger;)": (8, 10),
        "Nov30 Stage-I1": (8, 12), "08 UniformR": (-8, 14), "01 Muhakabartay": (8, 4)}
for lbl, pxv, pyv, col, kind in POINTS:
    cx, cy = sx(pxv), sy(pyv)
    dx, dy = OFFS.get(lbl, (8, 4))
    svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{6.5 if kind == "champ" else 4.5}" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
    svg.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{"end" if dx < 0 else "start"}" font-size="9.5" font-weight="{700 if kind == "champ" else 400}" fill="#1e293b">{lbl}</text>')
svg.append(f'<text x="{(ml+W-mr)/2:.1f}" y="{H-8}" text-anchor="middle" font-size="11" fill="#334155">Public leaderboard ROC-AUC (20% of test)</text>')
svg.append(f'<text x="16" y="{(mt+H-mb)/2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 16 {(mt+H-mb)/2:.1f})">Final private ROC-AUC (80% of test)</text>')
svg.append("</svg>")
show_html("".join(svg))
"""))

    # ------------------------------------------------------------------ Section 2 text
    cells.append(md(r"""
## 2. Scale audit: OOF-vs-Test mismatches and tail precision (`NativeLogit` vs `LogitRank`)

A stacker trained on OOF predictions silently breaks if a column's **test** predictions live on a different scale than its OOF predictions. Auditing the 380 clean columns (below, from per-column min/max statistics) shows:

- **58** columns store OOF predictions outside `[0, 1]` (logit-space values). That is harmless when the test column is on the same scale.
- **6** columns have a *hard* mismatch: OOF in raw logits (e.g. `[-20, +13]`) but test predictions stored as uniform ranks in `[0, 1]` (five `own::gb_gpt2_*` columns and `megayak::target_first_lm`).
- The pool builder recorded how each column was aligned: 304 probability-matched, 48 logit-matched, 18 rank-to-logit and **10 quantile-aligned** (the Test column is mapped onto the empirical OOF quantiles, which keeps logit tail spacing).

Rank-invariant transforms (`UniformRank`, `LogitRank`, `ProbitRank`) remove the mismatch by construction; the quantile alignment is what lets the `NativeLogitStd` stack run at all.

**Does preserving logit tails help?** `NativeLogitStd` had a *lower* OOF AUC than `LogitRank` (−3.6e-5 on seed 42, −3.3e-5 on seed 7) but a *higher* private score (`0.94984` vs `0.94980`, +4e-5). This agrees in direction with the 4th-place write-up's argument that uniform ranks clip the confident fraud tail, but it is a single pair of submissions, and a 4e-5 gap is inside the noise level (Section 6) — **suggestive, not established**.
"""))

    # ------------------------------------------------------------------ D. Scale audit code
    cells.append(code(r"""
# ---- Live scale audit from the per-model OOF/Test statistics ----
unbounded, hard_mismatch = [], []
for s in scale_audit:
    o, t = s["oof"], s["test"]
    if o["min"] < -0.001 or o["max"] > 1.001:
        unbounded.append(s["name"])
        test_is_rank01 = t["min"] >= 0.0 and t["max"] <= 1.0
        if test_is_rank01 and (o["min"] < -1.0 or o["max"] > 2.0):
            hard_mismatch.append(s)
N_UNBOUNDED, N_HARD = len(unbounded), len(hard_mismatch)
print(f"{len(scale_audit)} clean columns audited | OOF outside [0,1] (logit-like): {N_UNBOUNDED} | hard OOF-logit / Test-rank01 mismatch: {N_HARD}")
print(f"{'Model':34s} | {'OOF [min, max]':>18s} | {'Test [min, max]':>18s}")
print("-" * 80)
for s in hard_mismatch:
    o, t = s["oof"], s["test"]
    print(f"{s['name']:34s} | [{o['min']:7.2f}, {o['max']:6.2f}] | [{t['min']:7.4f}, {t['max']:6.4f}]")
print("Pool-builder alignment counts:", exp_rep["meta"]["scale_stats"])

print("\nScale transform comparison (all 380 clean models; same C grid, same folds):")
scale_rows = [  # label, OOF, file with a Kaggle score (or None)
    ("UniformRank (C=0.05)", B_SEC["uniform_rank_c05"]["oof_auc"], "08_all380_uniform_rank.csv", "#94a3b8"),
    ("ProbitRank (C=0.02)", B_SEC["probit_rank_c02"]["oof_auc"], None, "#64748b"),
    ("LogitRank (C=0.01)", A_SEC["all_380_logit_rank_c01"]["oof_auc"], "10_all380_logit_rank.csv", "#2563eb"),
    ("Tranbadat C-bag, LogitRank", B_SEC["tranbadat_L_cbag"]["oof_auc"], "11_all380_tranbadat_cbag.csv", "#0284c7"),
    ("NativeLogitStd (C=0.02, quantile-aligned)", A_SEC["all_380_native_logit_std_c02"]["oof_auc"], "09_all380_native_logit_std.csv", "#16a34a"),
]
for label, cv, fn, _ in scale_rows:
    sc = f"Pub/Priv = {by_file[fn]['publicScore']:.5f} / {by_file[fn]['privateScore']:.5f}" if fn else "(CV probe only, not submitted)"
    print(f"  {label:42s} | OOF = {cv:.6f} | {sc}")
seed7 = B_SEC["seed7_check"]
print(f"  seed-7 check: LogitRank {seed7['logit_rank_c01_s7']:.6f} vs NativeLogitStd {seed7['native_std_c02_s7']:.6f} ({seed7['delta_N_vs_L_s7_e5']:+.2f}e-5)")

plotted = [(l, c, by_file[f]["privateScore"], col) for l, c, f, col in scale_rows if f]
xmin, xmax = min(p[2] for p in plotted) - 0.0002, max(p[2] for p in plotted) + 0.00005
W, H = 740, 195
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:740px;font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">']
svg.append(f'<text x="20" y="22" font-size="12.5" font-weight="600" fill="#0f172a">Scale transform vs final private LB (bars start at {xmin:.4f}: axis is truncated)</text>')
for idx, (lbl, cv, priv, col) in enumerate(plotted):
    yp = 42 + idx * 32
    bw = max(4.0, (priv - xmin) / (xmax - xmin) * 250)
    svg.append(f'<text x="255" y="{yp+14}" text-anchor="end" font-size="11" fill="#1e293b">{lbl}</text>')
    svg.append(f'<rect x="265" y="{yp}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>')
    svg.append(f'<text x="{273+bw:.1f}" y="{yp+14}" font-size="10.5" font-weight="600" fill="#0f172a">{priv:.5f} (OOF {cv:.6f})</text>')
svg.append("</svg>")
show_html("".join(svg))
"""))

    # ------------------------------------------------------------------ Section 3 text
    cells.append(md(r"""
## 3. Family leave-one-out, cluster penalties and stack-weight anatomy

1. **Family leave-one-out** (L2-LR on all-380 `LogitRank`, drop one model family, paired against the full stack; the "folds" column is how many of the 5 folds *improved*):
   - dropping the **true GPT-2 language models (15 columns)** costs `−24.5e-5` (0/5 folds): the largest single non-GBDT source of signal;
   - dropping **neural nets + transformers (46)** costs `−14.8e-5`; dropping **linear GLMs (34)** costs `−9.6e-5`;
   - dropping the **3 TabPFN columns improves** OOF by `+1.7e-5` (4/5 folds, `p05 = +0.96e-5`), which is why the champion uses the **377 non-TabPFN** models.
2. **Non-chaining clusters.** Near-duplicate models (many seeds of one recipe) must share one regularisation budget. Single-linkage clustering at `r ≥ 0.992` (121 groups) with group-sum columns scored **`−23.9e-5`** vs the plain LogitRank stack (0/5 folds). Greedy AUC-descending *centroid* clustering at `r ≥ 0.995` (a model joins a leader only if it correlates ≥ 0.995 with the leader itself) gave **205 groups (50 multi-member, largest 21)**, regularised as `reg_j = group_size**0.35 / C`.
3. **Where the weight goes.** `GLM_Boost_GBDT` is 176 of the 414 stack columns and 38% of total `|w|`, but five of the six largest positive weights belong to GPT-2-family language models (`LM_GPT2`: 17 columns = 4.1% of columns, 9.0% of `|w|`). Also note — see Section 6 — that **public-notebook models carry ~91% of `|w|`**, and our own 32 models carry a net *negative* weight.
"""))

    # ------------------------------------------------------------------ E. Family LOO code
    cells.append(code(r"""
# ---- Family leave-one-out table, cluster summary, champion weight anatomy ----
base_oof = A_SEC["all_380_logit_rank_c01"]["oof_auc"]
loo_keys = [
    ("minus_TabPFN", "Drop TabPFN (3 cols)"),
    ("minus_EBM", "Drop EBM (15 cols)"),
    ("public_348_logit_rank_c01", "Drop own 32 (keep 348 public)"),
    ("minus_GLM_Linear", "Drop linear GLMs (34 cols)"),
    ("minus_NN_and_Transformer", "Drop neural nets + transformers (46 cols)"),
    ("minus_true_GPT2_LMs", "Drop true GPT-2 LMs (15 cols)"),
]
print(f"Family leave-one-out vs all-380 LogitRank baseline (OOF {base_oof:.6f}):")
loo_plot = []
for k, label in loo_keys:
    rec = A_SEC[k]; vb = rec["vs_base"]
    print(f"  {label:42s} | OOF={rec['oof_auc']:.6f} | d={vb['delta_e5']:+6.2f}e-5 ({vb['fold_wins']}/5 folds up) p05={vb['boot_p05_e5']:+6.2f}e-5")
    loo_plot.append((label, vb["delta_e5"]))
print(f"  (own-32-only stack: OOF={A_SEC['own_32_logit_rank_c01']['oof_auc']:.6f}, "
      f"{A_SEC['own_32_logit_rank_c01']['vs_base']['delta_e5']:+.1f}e-5 vs all-380)")

print("\nClustering: single-linkage r>=0.992 ->", C_SEC["cluster_info"],
      "| altan_s1_logitL vs baseline:", C_SEC["altan_s1_logitL"]["vs_base"]["delta_e5"], "e-5")
print("Champion greedy-centroid clustering:", champ_rep["cluster_summary"])

fam_shares = sorted(champ_diag["family_weight_shares"].items(), key=lambda kv: -kv[1]["share_pct"])
n_stack_cols = sum(d["count"] for _, d in fam_shares)
print(f"\nChampion L2-LR family weight attribution ({n_stack_cols} columns = 377 L1 + 37 partial):")
for fam, d in fam_shares:
    print(f"  {fam:20s} | cols={d['count']:3d} | |w| share={d['share_pct']:5.2f}% | net sum_w={d['sum_w']:+7.4f} | (+{d['n_pos']}/-{d['n_neg']})")
print("\nOrigin of |w|:", {k: f"{v['share_pct']}% ({v['count']} cols, net w {v['sum_w']:+.2f})" for k, v in champ_diag["origin_weight_shares"].items()})
top6 = champ_diag["top15_positive_weight"][:6]
N_LM_TOP6 = sum(1 for m in top6 if m["family"] == "LM_GPT2")
print(f"\nTop 10 positive weights ({N_LM_TOP6} of the top 6 are LM_GPT2):")
for m in champ_diag["top15_positive_weight"][:10]:
    print(f"  {m['name']:38s} | {m['family']:16s} | solo AUC={m['solo_auc']:.5f} | w={m['mean_w']:+.4f} ({m['share_pct']:.2f}%)")

# Dual-panel SVG: leave-one-out deltas (left), family weight shares (right). All values are data-driven.
W, H = 740, 270
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:740px;font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">']
svg.append('<text x="16" y="22" font-size="12" font-weight="600" fill="#0f172a">Leave-one-out delta (e-5 OOF AUC)</text>')
svg.append('<text x="392" y="22" font-size="12" font-weight="600" fill="#0f172a">Champion weight share (% of total |w|)</text>')
zx, scale = 310, 145 / max(abs(v) for _, v in loo_plot)
for i, (lbl, val) in enumerate(loo_plot):
    yp = 42 + i * 34
    bw = abs(val) * scale
    col = "#16a34a" if val > 0 else ("#dc2626" if val < -20 else "#f59e0b" if val < -5 else "#94a3b8")
    svg.append(f'<text x="155" y="{yp+14}" text-anchor="end" font-size="10" fill="#1e293b">{lbl.split(" (")[0]}</text>')
    svg.append(f'<rect x="{(zx if val >= 0 else zx-bw):.1f}" y="{yp}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
    tx, anc = ((zx + bw + 4), "start") if val >= 0 else ((zx - bw - 4), "end")
    svg.append(f'<text x="{tx:.1f}" y="{yp+13}" text-anchor="{anc}" font-size="10" font-weight="600" fill="#0f172a">{val:+.2f}</text>')
svg.append(f'<line x1="{zx}" y1="36" x2="{zx}" y2="245" stroke="#475569"/>')
top_fams = fam_shares[:7]
smax = top_fams[0][1]["share_pct"]
for i, (fam, d) in enumerate(top_fams):
    yp = 42 + i * 30
    bw = d["share_pct"] / smax * 175
    col = "#2563eb" if d["sum_w"] >= 0 else "#dc2626"
    svg.append(f'<text x="520" y="{yp+13}" text-anchor="end" font-size="10.5" fill="#1e293b">{fam} ({d["count"]})</text>')
    svg.append(f'<rect x="526" y="{yp}" width="{bw:.1f}" height="17" rx="3" fill="{col}" opacity="0.88"/>')
    svg.append(f'<text x="{531+bw:.1f}" y="{yp+13}" font-size="10" font-weight="600" fill="#0f172a">{d["share_pct"]:.1f}%</text>')
svg.append("</svg>")
show_html("".join(svg))
"""))

    # ------------------------------------------------------------------ Section 4 text
    cells.append(md(r"""
## 4. Champion architecture, gate scoreboard and the zero-fraud zone

**Champion (`18_champ_Z1_lt_131`)** = L2-logistic-regression stack on

1. 377 clean pure-L1 models (`LogitRank`, TabPFN removed) with centroid-cluster penalties `group_size**0.35 / C`;
2. 37 orthogonal partial-signal columns (uncertainty, kNN density/distance, IDF-Bayes, graph and order-tensor columns) at `reg = 1500–2000`;
3. Tranbadat `C`-bagging over `C ∈ {0.005, 0.01, 0.02}`;
4. **Z1 zero-fraud parking:** rows with `merchant_risk_score < 13.1` are ranked at the very bottom. In the training data *no* fraud occurs below that threshold (12,736 rows, 0 positives), and 5,467 test rows are parked.

**A gate passed is not a guarantee, and a gate failed was sometimes overridden.** The scoreboard below applies the Altan-style gate (`Δ ≥ +1e-5`, ≥ 4/5 folds up, paired-bootstrap `p05 > 0`) mechanically to every recorded comparison. Notable outcomes: the orthogonal columns, TabPFN removal and Z1 zones pass; the leaked quarantine stack and the Amanatar hedge *also* pass on CV (and lost private); the in-fold-refit wide zone `Z1..Z4` fails; and the **`C`-bagging step and the fully assembled champion do not clear `p05 > 0` on their own** (`p05 ≈ 0` and `−1.1e-5`). We kept them anyway because they won 5/5 folds with tiny positive deltas — a judgement call, not a gate pass.

The wide zones deserve a note: fitting the cutoffs on the *full* training set (`Z1_Z4_fulltrain_leak`) looks great (`+5.3e-5`, `p05 +4.5e-5`) but is leakage; refitting the cutoffs inside each fold catches 2 held-out frauds and fails the bootstrap, so we used only the conservative Z1 zone.
"""))

    # ------------------------------------------------------------------ F. Gates + zone + ladder
    cells.append(code(r"""
# ---- Live check of the Z1 zero-zone gates on the champion OOF ----
oof_champ_raw = np.load(BUNDLE / "champ_noTab_orth37_cbag_oof.npy").astype(np.float64)
oof_z128 = apply_zero_zones(oof_champ_raw, [tr_risk < 12.8])
oof_z131 = apply_zero_zones(oof_champ_raw, [tr_risk < 13.1])
gate_128 = paired_gate_check(y, folds, oof_champ_raw, oof_z128, n_boot=200, seed=42)
gate_131 = paired_gate_check(y, folds, oof_champ_raw, oof_z131, n_boot=200, seed=42)

auc_raw, auc_z131 = fast_auc(y, oof_champ_raw), fast_auc(y, oof_z131)
fold_aucs = [fast_auc(y[folds == k], oof_z131[folds == k]) for k in range(5)]
print(f"Champion OOF AUC (live): no zone {auc_raw:.6f} | Z1<13.1 {auc_z131:.6f} "
      f"(reported {champ_rep['models']['champ_Z1_131']['oof_auc']:.6f}) | folds {[f'{a:.6f}' for a in fold_aucs]}")
print("\nZero-fraud zone verification (train 699,960 rows / test 299,984 rows):")
for thresh, tr_m, te_m, g in [(12.8, tr_risk < 12.8, te_risk < 12.8, gate_128), (13.1, tr_risk < 13.1, te_risk < 13.1, gate_131)]:
    print(f"  risk < {thresh}: train rows={int(tr_m.sum()):6d} (frauds={int(y[tr_m].sum())}) | test parked={int(te_m.sum()):5d} "
          f"| dOOF={g['delta_e5']:+.2f}e-5 ({g['fold_wins']}/5) p05={g['boot_p05_e5']:+.2f}e-5")

cc = champ_rep["models"]["champ_copy_control"]["vs_base"]
print(f"\nCopy control (champion + 1%-noise clone of the #1 column): d={cc['delta_e5']:+.2f}e-5 ({cc['fold_wins']}/5) p05={cc['boot_p05_e5']:+.2f}e-5  -> no gain, as intended")
print(f"2nd split SKF(5, rs=7): champion {champ_rep['models']['champ_seed7']['oof_auc']:.6f} vs LogitRank baseline {B_SEC['seed7_check']['logit_rank_c01_s7']:.6f}")

# ---- Gate scoreboard: Altan-style rule applied mechanically to every recorded comparison ----
def gate_row(label, vb, note=""):
    ok = vb["delta_e5"] >= 1.0 and vb["fold_wins"] >= 4 and vb["boot_p05_e5"] > 0
    return [label, f"{vb['delta_e5']:+.2f}", f"{vb['fold_wins']}/5", f"{vb['boot_p05_e5']:+.2f}", "PASS" if ok else "fail", note], ok

GATES = [
    ("Drop TabPFN (3 cols)", A_SEC["minus_TabPFN"]["vs_base"], "kept: champion uses 377 models"),
    ("+37 orthogonal partial columns (reg 2000)", D_SEC["plus_orth37_part_reg2000"]["vs_base"], "kept"),
    ("Tranbadat C-bag (LogitRank)", B_SEC["tranbadat_L_cbag"]["vs_base"], "kept despite p05 ~ 0 (judgement call)"),
    ("Champion assembled, no zone", champ_rep["models"]["champ_cbag_noZ"]["vs_base"], "p05 < 0 vs LogitRank baseline"),
    ("Champion + Z1 < 12.8", champ_rep["models"]["champ_Z1_128"]["vs_base"], ""),
    ("Champion + Z1 < 13.1 (submitted)", champ_rep["models"]["champ_Z1_131"]["vs_base"], ""),
    ("Copy control (1% noise clone)", champ_rep["models"]["champ_copy_control"]["vs_base"], "must fail"),
    ("Z1..Z4 zones, in-fold refit", E_SEC["Z1_Z4_infold_refit"]["vs_base"], "rejected: caught 2 held-out frauds"),
    ("Z1..Z4 zones, full-train cutoffs", E_SEC["Z1_Z4_fulltrain_leak"]["vs_base"], "rejected: leakage"),
    ("Hedge +30% Amanatar (vs LogitRank base)", champ_rep["models"]["champ_Z1_128_hedge_ama30"]["vs_base"], "rejected: public artifact; lost private"),
    ("Add 83 quarantined items", F_SEC["quarantine_tainted_L_c01"]["vs_base"], "rejected: leakage; lost private"),
]
gate_rows, gate_ok = [], {}
for label, vb, note in GATES:
    row, ok = gate_row(label, vb, note)
    gate_rows.append(row); gate_ok[label] = ok
show_html(html_table(["Comparison (vs its baseline)", "&Delta; OOF (e-5)", "Folds up", "Bootstrap p05 (e-5)", "Gate", "Outcome / note"],
                     gate_rows, caption="Gate scoreboard: &Delta;&ge;+1e-5, &ge;4/5 folds, p05&gt;0 (recorded comparisons; baselines differ per row)"))

# ---- Is the submitted champion the highest-OOF clean candidate? (selection rule from Section 0) ----
CLEAN_CANDIDATES = [f for f in oof_lookup if oof_lookup[f] is not None and f[:2] in {f"{i:02d}" for i in range(6, 19)}]
best_clean = max(CLEAN_CANDIDATES, key=lambda f: oof_lookup[f])
print(f"\nHighest-OOF clean candidate among files 06-18: {best_clean} (OOF {oof_lookup[best_clean]:.6f})")

# ---- Ablation ladder (data-driven) ----
ladder_files = [
    ("06_own32_logit_rank_Z1_128.csv", "06 Own-32 + Z1<12.8", "#0d9488"),
    ("12_laps16_uniformR.csv", "12 LAPS-16 UniformRank", "#64748b"),
    ("10_all380_logit_rank.csv", "10 All-380 LogitRank", "#2563eb"),
    ("13_altan_fixed_S1_L.csv", "13 S1 centroid clusters", "#0284c7"),
    ("14_altan_85S1_15LAPS_L.csv", "14 85% S1 + 15% LAPS-L", "#0ea5e9"),
    ("09_all380_native_logit_std.csv", "09 All-380 NativeLogitStd", "#10b981"),
    ("15_opp25_global75.csv", "15 Oppenheimer 25/75 blend", "#10b981"),
    ("16_champ_noTab_orth37_cbag_noZ.csv", "16 Champion core, no zone", "#16a34a"),
    ("17_champ_Z1_lt_128.csv", "17 Champion + Z1<12.8", "#15803d"),
    ("18_champ_Z1_lt_131.csv", "18 Champion + Z1<13.1 [SUBMITTED]", "#14532d"),
    ("19_champ_Z1_128_hedge_ama30.csv", "19 + 30% Amanatar hedge (rejected)", "#f59e0b"),
    ("20_quarantine_tainted_leak.csv", "20 + 83 quarantined (leak)", "#dc2626"),
]
xmin = min(by_file[f]["privateScore"] for f, _, _ in ladder_files) - 0.0002
xmax = max(by_file[f]["privateScore"] for f, _, _ in ladder_files) + 0.00003
W, H = 740, 360
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:740px;font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">']
svg.append(f'<text x="18" y="22" font-size="12.5" font-weight="600" fill="#0f172a">Ablation ladder: final private LB (bars start at {xmin:.4f}: axis is truncated)</text>')
for i, (fn, lbl, col) in enumerate(ladder_files):
    yp = 38 + i * 26
    priv = by_file[fn]["privateScore"]
    bw = max(4.0, (priv - xmin) / (xmax - xmin) * 300)
    fw = "700" if "SUBMITTED" in lbl else "400"
    svg.append(f'<text x="235" y="{yp+13}" text-anchor="end" font-size="10.5" font-weight="{fw}" fill="#1e293b">{lbl}</text>')
    svg.append(f'<rect x="245" y="{yp}" width="{bw:.1f}" height="17" rx="3" fill="{col}"/>')
    cvs = f"{oof_lookup[fn]:.6f}" if oof_lookup[fn] else "-"
    svg.append(f'<text x="{252+bw:.1f}" y="{yp+13}" font-size="10" font-weight="{fw}" fill="#0f172a">{priv:.5f} (OOF {cvs})</text>')
svg.append("</svg>")
show_html("".join(svg))
"""))

    # ------------------------------------------------------------------ Section 5 text
    cells.append(md(r"""
## 5. Rank-correlation anatomy and the exported `submission.csv`

1. **Clean architectures agree; public-chasing files do not.** Test-set Spearman correlations between the clean stacks (`Champion`, `NativeLogit`, `LogitRank`, `Altan 85/15`) are very high (printed below) and their private scores sit within `0.94980–0.94985`. The November public peak correlates only ~0.967 with the champion and the quarantine-leak file ~0.988. This is *consistent with* those files having moved away from the signal that generalises, but correlation alone does not prove it.
2. **Offline blend check.** A 75/25 rank-style blend of the champion with `NativeLogitStd` reaches OOF `0.952756` (+0.3e-5 over the champion) — a difference too small to act on, and it could not be verified on Kaggle (the 20-submission late budget was used up), so the **Kaggle-verified `18_champ_Z1_lt_131.csv` is exported unchanged**.

The final cell checks the schema (`id,is_fraud`, 299,984 rows, ids identical to the test ids in order), that all scores are finite in `[0, 1]`, that the 5,467 parked zero-zone rows sit strictly below every other row, and prints the SHA-256.
"""))

    # ------------------------------------------------------------------ G. Correlation + export
    cells.append(code(r"""
# ---- Offline blend sensitivity + Spearman heat-map (precomputed on the 299,984 test rows) ----
print("Offline blend sensitivity (champion + NativeLogitStd), OOF AUC:")
for k, v in champ_diag["champ_vs_nativelogit_mix_oof"].items():
    print(f"  {k}: {v:.6f}")

labels = champ_diag["corr_labels"]
mat = np.array(champ_diag["spearman_corr_matrix"], dtype=np.float64)
idx = {lab.split(" (")[0]: i for i, lab in enumerate(labels)}
clean_names = ["Champ_Z1_131", "NativeLogit", "LogitRank", "Altan85_15"]
clean_pairs = [mat[idx[a], idx[b]] for i, a in enumerate(clean_names) for b in clean_names[i + 1:]]
CORR_CLEAN_MIN, CORR_CLEAN_MAX = min(clean_pairs), max(clean_pairs)
CORR_PEAK = mat[idx["Champ_Z1_131"], idx["Nov30_PublicPeak"]]
CORR_LEAK = mat[idx["Champ_Z1_131"], idx["Quarantine_Leak"]]
print(f"Spearman among clean stacks: {CORR_CLEAN_MIN:.4f} .. {CORR_CLEAN_MAX:.4f} | champion vs Nov30 public peak: {CORR_PEAK:.4f} | vs quarantine leak: {CORR_LEAK:.4f}")

m = len(labels)
cell, ox, oy = 28, 195, 165
W, H = ox + m * cell + 20, oy + m * cell + 20
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:600px;font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">']
svg.append('<text x="16" y="22" font-size="12.5" font-weight="600" fill="#0f172a">Test-set Spearman rank correlation (299,984 rows); label = final private LB</text>')
for j, lbl in enumerate(labels):
    cx = ox + j * cell + cell / 2
    svg.append(f'<text x="{cx:.1f}" y="{oy-6}" font-size="9.5" fill="#1e293b" transform="rotate(-45 {cx:.1f} {oy-6})">{lbl}</text>')
for i, lbl in enumerate(labels):
    ry = oy + i * cell
    svg.append(f'<text x="{ox-8}" y="{ry+18}" text-anchor="end" font-size="9.5" fill="#1e293b">{lbl}</text>')
    for j in range(m):
        val = mat[i, j]
        t = float(np.clip((val - 0.960) / 0.040, 0.0, 1.0))
        rgb = (int(239 * (1 - t) + 21 * t), int(68 * (1 - t) + 128 * t), int(68 * (1 - t) + 61 * t))
        cx = ox + j * cell
        tc = "#ffffff" if t < 0.35 or t > 0.72 else "#0f172a"
        svg.append(f'<rect x="{cx}" y="{ry}" width="{cell-1}" height="{cell-1}" rx="2" fill="rgb{rgb}" opacity="0.88"/>')
        svg.append(f'<text x="{cx+cell/2:.1f}" y="{ry+17}" text-anchor="middle" font-size="7.5" fill="{tc}">{val:.3f}</text>')
svg.append("</svg>")
show_html("".join(svg))

# ---- Export and verify the submission written by this notebook ----
FINAL_FILE = "18_champ_Z1_lt_131.csv"
final_src = BUNDLE / "final_submission_18_champ_Z1_lt_131.csv"
sub_out = OUT_DIR / "submission.csv"
shutil.copyfile(final_src, sub_out)

with open(sub_out, newline="") as f:
    reader = csv.reader(f)
    hdr = next(reader)
    ids_l, preds_l = [], []
    for row in reader:
        ids_l.append(int(row[0])); preds_l.append(float(row[1]))
ids_arr, preds_arr = np.asarray(ids_l, dtype=np.int64), np.asarray(preds_l, dtype=np.float64)

assert hdr == ["id", "is_fraud"], f"bad header {hdr}"
assert len(preds_arr) == 299_984, f"bad row count {len(preds_arr)}"
assert np.array_equal(ids_arr, te_id), "test id alignment mismatch"
assert np.all(np.isfinite(preds_arr)) and preds_arr.min() >= 0.0 and preds_arr.max() <= 1.0
z131_mask = te_risk < 13.1
z131_max, non_z_min = float(preds_arr[z131_mask].max()), float(preds_arr[~z131_mask].min())
assert z131_max < non_z_min, "zero-zone parking violated"
SHA = sha256_of(sub_out)
assert SHA == manifest["final_submission_18_champ_Z1_lt_131.csv"]["sha256"]

print(f"\nFinal submission ({FINAL_FILE}; Kaggle ref {by_file[FINAL_FILE]['ref']}, public {by_file[FINAL_FILE]['publicScore']:.5f}, private {by_file[FINAL_FILE]['privateScore']:.5f})")
print(f"  Written to    : {sub_out}")
print(f"  Rows / header : {len(preds_arr):,} | {hdr}")
print(f"  Score range   : [{preds_arr.min():.8f}, {preds_arr.max():.8f}] | NaNs: 0")
print(f"  Z1<13.1 check : {int(z131_mask.sum()):,} rows parked at the bottom (max {z131_max:.8f} < min of rest {non_z_min:.8f})")
print(f"  SHA-256       : {SHA}")
"""))

    # ------------------------------------------------------------------ H. Claims check
    cells.append(code(r"""
# ---- Noise level for Section 6: Hanley-McNeil standard error of one AUC near 0.95 (unpaired) ----
A = 0.95
n_priv = 0.8 * len(te_id)
n1 = n_priv * float(y.mean())          # assumes the test prevalence equals the train prevalence
n2 = n_priv - n1
q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
se = float(np.sqrt((A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n2 - 1) * (q2 - A * A)) / (n1 * n2)))

# ---- Consistency check: every number quoted in the narrative above is compared with the data ----
CHECKS = []
def check(desc, quoted, actual, tol):
    CHECKS.append((desc, quoted, actual, tol, abs(quoted - actual) <= tol))

e5 = lambda v: 1e5 * v
check("Champion private score (headline)", 0.94985, champ_priv, 1e-9)
check("Champion public score", 0.95309, by_file[FINAL_FILE]["publicScore"], 1e-9)
check("Teams on final private board", 3769, N_TEAMS, 0)
check("Champion private rank equivalent", 5, rank_equiv(champ_priv), 0)
check("Quarantine OOF gain vs LogitRank (e-5)", 63.6, e5(oof_lookup["20_quarantine_tainted_leak.csv"] - oof_lookup["10_all380_logit_rank.csv"]), 0.1)
check("Quarantine private minus LogitRank private (e-5)", -140, e5(by_file["20_quarantine_tainted_leak.csv"]["privateScore"] - by_file["10_all380_logit_rank.csv"]["privateScore"]), 0.5)
check("Public-CV min over clean stacks (e-5)", 15, GAP_MIN, 1.0)
check("Public-CV max over clean stacks (e-5)", 37, GAP_MAX, 1.0)
check("Public-CV of leaked file (e-5)", -195, LEAK_GAP, 1.0)
check("Public-CV of Amanatar hedge (e-5)", 49, HEDGE_GAP, 1.0)
check("Hedge OOF gain vs file 17 (e-5)", 10.4, e5(oof_lookup["19_champ_Z1_128_hedge_ama30.csv"] - oof_lookup["17_champ_Z1_lt_128.csv"]), 0.1)
check("Hedge public gain vs file 17 (e-5)", 25, e5(by_file["19_champ_Z1_128_hedge_ama30.csv"]["publicScore"] - by_file["17_champ_Z1_lt_128.csv"]["publicScore"]), 0.5)
check("Hedge private change vs file 17 (e-5)", -9, e5(by_file["19_champ_Z1_128_hedge_ama30.csv"]["privateScore"] - by_file["17_champ_Z1_lt_128.csv"]["privateScore"]), 0.5)
check("Columns with OOF outside [0,1]", 58, N_UNBOUNDED, 0)
check("Hard OOF-logit/Test-rank mismatches", 6, N_HARD, 0)
check("Quantile-aligned columns (pool builder)", 10, exp_rep["meta"]["scale_stats"]["quantile_aligned"], 0)
check("NativeLogit minus LogitRank OOF, seed 42 (e-5)", -3.6, e5(oof_lookup["09_all380_native_logit_std.csv"] - oof_lookup["10_all380_logit_rank.csv"]), 0.1)
check("NativeLogit minus LogitRank OOF, seed 7 (e-5)", -3.3, B_SEC["seed7_check"]["delta_N_vs_L_s7_e5"], 0.1)
check("NativeLogit minus LogitRank private (e-5)", 4, e5(by_file["09_all380_native_logit_std.csv"]["privateScore"] - by_file["10_all380_logit_rank.csv"]["privateScore"]), 0.5)
check("Drop GPT-2 LMs delta (e-5)", -24.5, A_SEC["minus_true_GPT2_LMs"]["vs_base"]["delta_e5"], 0.05)
check("Drop NN+Transformer delta (e-5)", -14.8, A_SEC["minus_NN_and_Transformer"]["vs_base"]["delta_e5"], 0.05)
check("Drop linear GLM delta (e-5)", -9.6, A_SEC["minus_GLM_Linear"]["vs_base"]["delta_e5"], 0.06)
check("Drop TabPFN delta (e-5)", 1.7, A_SEC["minus_TabPFN"]["vs_base"]["delta_e5"], 0.05)
check("Drop TabPFN folds up", 4, A_SEC["minus_TabPFN"]["vs_base"]["fold_wins"], 0)
check("Single-linkage groups at r>=0.992", 121, C_SEC["cluster_info"]["n_groups"], 0)
check("Single-linkage stack delta (e-5)", -23.9, C_SEC["altan_s1_logitL"]["vs_base"]["delta_e5"], 0.05)
check("Centroid groups at r>=0.995", 205, champ_rep["cluster_summary"]["n_groups"], 0)
check("Centroid multi-member groups", 50, champ_rep["cluster_summary"]["n_multi_groups"], 0)
check("Largest centroid group", 21, max(champ_rep["cluster_summary"]["top10_sizes"]), 0)
check("Stack columns (377 L1 + 37 partial)", 414, n_stack_cols, 0)
check("GLM_Boost_GBDT columns", 176, champ_diag["family_weight_shares"]["GLM_Boost_GBDT"]["count"], 0)
check("GLM_Boost_GBDT |w| share (%)", 38, champ_diag["family_weight_shares"]["GLM_Boost_GBDT"]["share_pct"], 0.5)
check("LM_GPT2 columns", 17, champ_diag["family_weight_shares"]["LM_GPT2"]["count"], 0)
check("LM_GPT2 |w| share (%)", 9.0, champ_diag["family_weight_shares"]["LM_GPT2"]["share_pct"], 0.05)
check("LM_GPT2 among top-6 positive weights", 5, N_LM_TOP6, 0)
check("Public-notebook |w| share (%)", 91, champ_diag["origin_weight_shares"]["public"]["share_pct"], 0.5)
check("Own-model net weight is negative (sum_w < 0)", 1, int(champ_diag["origin_weight_shares"]["own"]["sum_w"] < 0), 0)
check("Z1<13.1 train rows", 12736, int((tr_risk < 13.1).sum()), 0)
check("Z1<13.1 train frauds", 0, int(y[tr_risk < 13.1].sum()), 0)
check("Z1<13.1 test rows parked", 5467, int((te_risk < 13.1).sum()), 0)
check("Z1<13.1 gate delta (e-5)", 2.76, gate_131["delta_e5"], 0.01)
check("Z1<13.1 gate p05 (e-5)", 2.41, gate_131["boot_p05_e5"], 0.01)
check("Champion live OOF AUC (Z1<13.1)", champ_rep["models"]["champ_Z1_131"]["oof_auc"], auc_z131, 2e-6)
check("Wide-zone in-fold held-out frauds caught", 2, E_SEC["Z1_Z4_infold_refit"]["heldout_frauds_caught"], 0)
check("Wide-zone in-fold p05 (e-5)", -6.46, E_SEC["Z1_Z4_infold_refit"]["vs_base"]["boot_p05_e5"], 0.01)
check("Champion core (no zone) gate p05 (e-5)", -1.1, champ_rep["models"]["champ_cbag_noZ"]["vs_base"]["boot_p05_e5"], 0.01)
check("Orthogonal-37 delta (e-5)", 6.95, D_SEC["plus_orth37_part_reg2000"]["vs_base"]["delta_e5"], 0.01)
check("Champion seed-7 OOF", 0.952786, champ_rep["models"]["champ_seed7"]["oof_auc"], 1e-9)
check("Blend 75/25 OOF", 0.952756, champ_diag["champ_vs_nativelogit_mix_oof"]["w_nat_0.25"], 1e-9)
check("Highest-OOF clean candidate is the submitted file", 1, int(best_clean == FINAL_FILE), 0)
check("Spearman: champion vs Nov30 public peak", 0.967, CORR_PEAK, 0.001)
check("Spearman: champion vs quarantine leak", 0.988, CORR_LEAK, 0.001)
check("Unpaired AUC standard error near 0.95 (e-5)", 240, 1e5 * se, 10)

rows = [[d, f"{q:g}", f"{a:.6g}", "ok" if ok else "<b style='color:#dc2626'>MISMATCH</b>"] for d, q, a, t, ok in CHECKS]
show_html(html_table(["Quantity quoted in the text", "Quoted", "Recomputed / recorded", "Status"], rows,
                     caption=f"Narrative-vs-data consistency check ({sum(c[4] for c in CHECKS)}/{len(CHECKS)} ok)"))
bad = [c for c in CHECKS if not c[4]]
assert not bad, f"{len(bad)} quoted numbers disagree with the data: {[b[0] for b in bad]}"
print(f"{len(CHECKS)}/{len(CHECKS)} quoted numbers match the data.")

print(f"\nHanley-McNeil SE of one AUC near 0.95 on ~{n_priv:,.0f} private rows (~{n1:,.0f} positives): {1e5*se:.0f}e-5 (unpaired).")
"""))

    # ------------------------------------------------------------------ Section 6 limitations
    cells.append(md(r"""
## 6. Limitations — what this notebook can and cannot claim

- **Private-feedback selection.** The final file was the highest-OOF clean candidate, but the *set* of ideas, the Z1 threshold and the verdicts on the hedge/quarantine were made after seeing private scores of earlier late submissions (Section 0). `0.94985` is optimistic as an out-of-sample estimate.
- **Differences among top variants are within noise.** One AUC near 0.95 on ~240k private rows with ~4k positives has an *unpaired* standard error of roughly 240e-5, i.e. about 0.0024 (computed in the last code cell with the Hanley–McNeil formula, assuming the train prevalence). The submissions are highly correlated, so the *paired* error is much smaller, but we have no private labels to measure it. Gaps of 1–5e-5 between files 09, 10, 14, 17 and 18 are 50–240× smaller than that unpaired bound and should not be read as ranking evidence.
- **Single comparisons.** Statements such as "NativeLogit beat LogitRank on private" or "the hedge lost private" rest on one pair of submissions each.
- **The champion did not clear every gate.** See the gate scoreboard: `C`-bagging and the assembled champion fail `p05 > 0` against the LogitRank baseline.
- **Dependence on public artifacts.** About 91% of the stack's absolute weight sits on models taken from public notebooks (and our own 32 models carry a net negative weight). The result is only as sound as those public OOF/Test files; we audited scale and provenance (quarantining 83 items) but cannot rule out subtler leakage in the "clean" pool. The heavy stacker experiments are not re-run here (see Reproducibility).
- **Late submissions are unranked.** The "5th-place equivalent" only counts teams strictly above `0.94985` on the final private board (3,769 teams); it is not an official placement.
- **Public leaderboard values** (e.g. `0.95800` for our peak vs. a public-board leader above `0.98`) come from a 2026-12-06 snapshot and mostly reflect how far the public split can be overfit, not model quality.
"""))

    # ------------------------------------------------------------------ References / change log
    cells.append(md(r"""
## References & change log

**Repository:** [https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud](https://github.com/Aeterna-Data-AI-ML-Research/Predicting-Credit-Card-Fraud) — full pipeline scripts (`scripts/`), unit and integrity tests (`tests/`), and documentation (`docs/`). Pre-cleanup research history is preserved under the git tag `archive/pre-cleanup-2026-12-06`.

**Sources:** the competition write-ups linked in the overview; public notebooks whose OOF/Test predictions populate the "public" part of the pool (credited by prefix in `pool_meta.json`, e.g. `megayak`, `yukuo14`, `davut`, `goodpjw`, `xiffly`, `masaya`, `maly_v9`); Kaggle CLI snapshots in `bundle/kaggle_snapshot/`.

**Changes relative to the earlier version of this notebook**

- Made self-contained: reads a checksummed `bundle/` instead of repository paths, scripts and 1.5 GB caches; added overview, reproducibility, provenance, limitations and references.
- Replaced hard-coded Kaggle scores, leaderboard positions and plot values with data read from the snapshots and reports; added a narrative-vs-data consistency check that fails the run on any mismatch.
- **Corrected claims:** the earlier text said honest submissions kept `Public − CV` in a "tight `+0.00028` to `+0.00044`" band and quoted an Altan `+0.00043` benchmark — neither reproduces from the data (the clean stacks span about +15e-5 to +37e-5, and the leaked file has *negative* gap); the "161 models chained" statement was dropped because it is not in the logged results; "proving mathematically" / "confirmed" were softened to "consistent with" / "suggestive"; "10th Oppenheimer" and "31st/41st" placements were replaced by verifiable ones (31st = `gtuli`, 7th = `MILANFX`) and the write-up links; the leaderboard size is now 3,769 (snapshot) instead of 3,784.
- Added the selection-protocol disclosure, the gate scoreboard (including the gates the champion did not clear), and the noise-level estimate.
"""))

    return cells


def main() -> None:
    t0 = time.time()
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = new_notebook(
        cells=build_cells(),
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14", "pygments_lexer": "ipython3"},
        },
    )

    # Execute from the notebook folder so that ./bundle is found; run outputs go to the same folder.
    os.chdir(NB_DIR)
    ns: dict = {"__name__": "__main__"}
    exec_count = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        exec_count += 1
        cell["execution_count"] = exec_count
        cell["outputs"] = []
        buf = io.StringIO()
        ns["_HTML_BUFFER"] = []
        with contextlib.redirect_stdout(buf):
            exec(compile(cell["source"], f"<cell_{idx}>", "exec"), ns)
        stdout_txt = buf.getvalue()
        if stdout_txt:
            cell["outputs"].append(new_output(output_type="stream", name="stdout", text=stdout_txt))
        for html_frag in ns.get("_HTML_BUFFER", []):
            cell["outputs"].append(
                new_output(output_type="display_data", data={"text/html": html_frag, "text/plain": "<figure or table>"}, metadata={})
            )
        print(f"Executed code cell {exec_count} (idx={idx}): {len(stdout_txt)} chars stdout, {len(ns.get('_HTML_BUFFER', []))} HTML outputs")

    nbformat.validate(nb)
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"Saved validated & executed notebook -> {NB_PATH} ({NB_PATH.stat().st_size:,} bytes) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
