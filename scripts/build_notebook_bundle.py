#!/usr/bin/env python3
"""Assemble the small, self-contained data bundle used by the S6E11 recovery notebook.

The notebook (``notebooks/s6e11_private_recovery_094985``) must be runnable by someone
who does NOT have this repository, the 1.5 GB OOF/Test prediction matrices, or our
Kaggle credentials.  This script copies / derives every small input the notebook needs
into ``<notebook dir>/bundle`` and writes a ``MANIFEST.json`` with SHA-256 checksums that
the notebook verifies at start-up.

Inputs (read-only, produced by the earlier Dec-6 pipeline scripts):
    tmp/dec6_cache/{meta.npz, pool_meta.json, O_clean_f32.npy, T_clean_f32.npy}
    tmp/dec6_cache/candidates/G_champ_noTab_orth37_cbag_oof.npy
    logs/dec6/{experiments_report,champion_report,champion_diagnostics,late_submissions_scores}.json
    submissions/dec6_late/18_champ_Z1_lt_131.csv
    src/s6e11/engine.py   (copied to the bundle as s6e11_engine.py)
    tmp/lb_dl/{submissions_all.csv, private_leaderboard.csv,
               playground-series-s6e11-publicleaderboard-*.csv}   (Kaggle CLI snapshots, 2026-12-06)

Outputs:
    notebooks/s6e11_private_recovery_094985/bundle/*
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "s6e11_private_recovery_094985"
BUNDLE = NB_DIR / "bundle"
CACHE = ROOT / "tmp" / "dec6_cache"
LOGS = ROOT / "logs" / "dec6"
LB = ROOT / "tmp" / "lb_dl"

# Older, hand-recorded milestones.  Public/Private values for the three refs that are still
# inside Kaggle's 200-row submission window are cross-checked against the snapshot by the
# notebook; ref 58078477 is older than that window and cannot be re-verified (flagged "unverified").
HISTORICAL = [
    {
        "key": "nov30_public_peak",
        "label": "Nov 30 public-board peak (K_95801_full.csv)",
        "ref": "59159027",
        "cv": None,
        "cv_note": "no honest CV (board-ladder submission)",
    },
    {
        "key": "nov29_pick2",
        "label": "Nov 29 final pick 2 (pick2_honest_cv_zmodern_Zr)",
        "ref": "59113526",
        "cv": 0.952652,
        "cv_note": "OOF recorded in the Kaggle submission description",
    },
    {
        "key": "nov30_stage_i1",
        "label": "Nov 30 final pick 1 (STAGE_I1_iter_best)",
        "ref": "59141941",
        "cv": 0.952759,
        "cv_note": "OOF recorded in the Kaggle submission description",
    },
    {
        "key": "nov07_prop_ridge",
        "label": "Nov 7 personal best (sub_w2_pure_prop_ridge)",
        "ref": "58078477",
        "cv": None,
        "cv_note": "older than the 200-row submission window",
        "public": 0.95233,
        "private": 0.94938,
        "verified": False,
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def column_stats(path: Path) -> list[dict]:
    """Per-column (min, max, mean, std) of a (rows x models) float32 matrix, one load only."""
    mat = np.load(path)
    out = []
    for j in range(mat.shape[1]):
        c = mat[:, j].astype(np.float64)
        out.append(
            {"min": float(c.min()), "max": float(c.max()), "mean": float(c.mean()), "std": float(c.std())}
        )
    del mat
    return out


def main() -> None:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    (BUNDLE / "kaggle_snapshot").mkdir(exist_ok=True)

    # 1. Slim fold/label/risk arrays (drops unused velocity/cvv/disp/flag columns).
    meta = np.load(CACHE / "meta.npz")
    np.savez_compressed(
        BUNDLE / "meta_slim.npz",
        y=meta["y"].astype(np.int8),
        folds=meta["folds"].astype(np.int8),
        te_id=meta["te_id"].astype(np.int64),
        tr_risk=meta["tr_risk"].astype(np.float32),
        te_risk=meta["te_risk"].astype(np.float32),
    )

    # 2. JSON result artifacts, copied verbatim.
    for src in [
        CACHE / "pool_meta.json",
        LOGS / "experiments_report.json",
        LOGS / "champion_report.json",
        LOGS / "champion_diagnostics.json",
        LOGS / "late_submissions_scores.json",
    ]:
        shutil.copyfile(src, BUNDLE / src.name)

    # 3. Champion OOF (needed for the live zero-zone gate) and final submission.
    shutil.copyfile(
        CACHE / "candidates" / "G_champ_noTab_orth37_cbag_oof.npy",
        BUNDLE / "champ_noTab_orth37_cbag_oof.npy",
    )
    shutil.copyfile(
        ROOT / "submissions" / "dec6_late" / "18_champ_Z1_lt_131.csv",
        BUNDLE / "final_submission_18_champ_Z1_lt_131.csv",
    )

    # 4. Engine module (pure NumPy, no pandas/sklearn).
    shutil.copyfile(ROOT / "src" / "s6e11" / "engine.py", BUNDLE / "s6e11_engine.py")

    # 5. Per-model OOF/Test scale statistics (replaces loading two 1 GB matrices in the notebook).
    pool_meta = json.loads((CACHE / "pool_meta.json").read_text())
    names = [m["name"] for m in pool_meta["clean_models"]]
    o_stats = column_stats(CACHE / "O_clean_f32.npy")
    t_stats = column_stats(CACHE / "T_clean_f32.npy")
    assert len(names) == len(o_stats) == len(t_stats), (len(names), len(o_stats), len(t_stats))
    scale_audit = [{"name": n, "oof": o, "test": t} for n, o, t in zip(names, o_stats, t_stats)]
    (BUNDLE / "scale_audit.json").write_text(json.dumps(scale_audit))

    # 6. Kaggle snapshots (CLI output captured 2026-12-06).
    with open(LB / "submissions_all.csv", newline="") as f:
        subs = list(csv.DictReader(f))
    with open(BUNDLE / "kaggle_snapshot" / "submissions_snapshot.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["ref", "fileName", "date", "description", "status", "publicScore", "privateScore"]
        )
        w.writeheader()
        w.writerows(subs)
    shutil.copyfile(LB / "private_leaderboard.csv", BUNDLE / "kaggle_snapshot" / "private_leaderboard.csv")
    pub_src = next(LB.glob("playground-series-s6e11-publicleaderboard-*.csv"))
    with open(pub_src, newline="", encoding="utf-8-sig") as f, open(
        BUNDLE / "kaggle_snapshot" / "public_leaderboard.csv", "w", newline=""
    ) as g:
        w = csv.writer(g)
        w.writerow(["rank", "teamId", "teamName", "lastSubmissionDate", "score"])
        for r in csv.DictReader(f):
            w.writerow([r["Rank"], r["TeamId"], r["TeamName"], r["LastSubmissionDate"], r["Score"]])
    (BUNDLE / "historical_milestones.json").write_text(json.dumps(HISTORICAL, indent=2))

    # 7. Manifest with checksums (verified by the notebook on load).
    manifest = {}
    for p in sorted(BUNDLE.rglob("*")):
        if p.is_file() and p.name not in {"MANIFEST.json", "README.md", "dataset-metadata.json"} and not p.name.startswith("._") and "__pycache__" not in p.parts:
            manifest[str(p.relative_to(BUNDLE))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    (BUNDLE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    total = sum(v["bytes"] for v in manifest.values())
    print(f"Bundle written to {BUNDLE}: {len(manifest)} files, {total/1e6:.1f} MB")
    for k, v in manifest.items():
        print(f"  {k:55s} {v['bytes']/1e6:8.2f} MB")


if __name__ == "__main__":
    sys.exit(main())
