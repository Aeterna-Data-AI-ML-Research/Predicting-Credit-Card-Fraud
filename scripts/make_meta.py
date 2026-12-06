#!/usr/bin/env python3
"""Build ``tmp/dec6_cache/meta.npz`` (labels, folds, ids and a few raw features) from the Kaggle CSVs.

This is the first step of the pipeline; ``build_pool.py`` and everything after it read the file.

Inputs
    data/train.csv, data/test.csv   from ``kaggle competitions download -c playground-series-s6e11``
Fold assignment
    ``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`` over the training labels. If
    scikit-learn is not installed, pass ``--folds path/to/folds42.npy`` (an int array with the fold id of
    every training row, produced by the same splitter). The two routes were verified to be identical.
Output keys
    y, folds, tr_id, te_id, tr_risk/te_risk (merchant_risk_score), tr_vel/te_vel (velocity_score),
    tr_cvv/te_cvv (cvv_retry_count), tr_disp/te_disp (prior_disputes), tr_flag/te_flag
    (logical OR of the six boolean columns).

Run from the repository root:  python scripts/make_meta.py [--folds out/v52_v53/folds42.npy]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def load(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {
        "id": np.array([int(r["id"]) for r in rows], dtype=np.int64),
        "risk": np.array([float(r["merchant_risk_score"]) for r in rows], dtype=np.float32),
        "vel": np.array([float(r["velocity_score"]) for r in rows], dtype=np.float32),
        "cvv": np.array([float(r["cvv_retry_count"]) for r in rows], dtype=np.float32),
        "disp": np.array([float(r["prior_disputes"]) for r in rows], dtype=np.float32),
        "flag": np.logical_or.reduce([np.array([r[c] == "True" for r in rows]) for c in BOOL_COLS]),
    }
    if "is_fraud" in rows[0]:
        out["y"] = np.array([float(r["is_fraud"]) for r in rows]).astype(np.int8)
    return out


def make_folds(y: np.ndarray, folds_path: Path | None) -> np.ndarray:
    if folds_path is not None:
        return np.load(folds_path).astype(np.int64)
    from sklearn.model_selection import StratifiedKFold  # optional dependency

    folds = np.empty(len(y), dtype=np.int64)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k
    return folds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--folds", type=Path, default=None, help="precomputed fold ids (.npy); default: use scikit-learn")
    ap.add_argument("--out", type=Path, default=ROOT / "tmp" / "dec6_cache" / "meta.npz")
    args = ap.parse_args()

    tr, te = load(args.data / "train.csv"), load(args.data / "test.csv")
    folds = make_folds(tr["y"], args.folds)
    assert len(folds) == len(tr["y"]) and set(np.unique(folds)) == {0, 1, 2, 3, 4}

    arrays = {"y": tr["y"], "folds": folds, "tr_id": tr["id"], "te_id": te["id"]}
    for key in ("risk", "vel", "cvv", "disp", "flag"):
        arrays[f"tr_{key}"], arrays[f"te_{key}"] = tr[key], te[key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"wrote {args.out}: {len(tr['y']):,} train rows, {len(te['id']):,} test rows, "
          f"{int(tr['y'].sum()):,} positives")


if __name__ == "__main__":
    main()
