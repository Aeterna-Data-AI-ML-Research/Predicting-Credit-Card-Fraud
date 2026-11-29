#!/usr/bin/env python3
"""V51 — Deterministic leak-free 2D feature grids for Fold 0. NO_SUBMIT."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "preds/v51_vision_f0"
LOG = ROOT / "logs/v51"
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)

CONT = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
    "distance_from_home_km", "card_age_months", "customer_age",
    "account_balance_usd", "cvv_retry_count", "velocity_score",
    "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
ALL_FEATS = CONT + CAT + FLAGS  # 24
assert len(ALL_FEATS) == 24

# Related features sit near each other on an 8×8 canvas (row-major cells).
# Layout: money/identity → velocity/time → risk → cats → flags → interaction pads.
LAYOUT_CELLS = [
    # r0 money/identity
    (0, 0, "amount_usd"), (0, 1, "account_balance_usd"), (0, 2, "card_age_months"), (0, 3, "customer_age"),
    # r1 velocity
    (1, 0, "hours_since_last_txn"), (1, 1, "txn_count_last_24h"), (1, 2, "velocity_score"),
    (1, 3, "time_of_day_hour"), (1, 4, "day_of_week"),
    # r2–3 risk/distance
    (2, 0, "distance_from_home_km"), (2, 1, "merchant_risk_score"), (2, 2, "prior_disputes"),
    (2, 3, "cvv_retry_count"),
    # r4 cats
    (4, 0, "merchant_category"), (4, 1, "card_type"), (4, 2, "auth_method"),
    (4, 3, "channel"), (4, 4, "device_type"),
    # r5–6 flags
    (5, 0, "is_foreign_transaction"), (5, 1, "is_new_merchant"), (5, 2, "used_vpn"),
    (6, 0, "ip_country_mismatch"), (6, 1, "billing_shipping_mismatch"),
    (6, 2, "is_ai_generated_scam_attempt"),
]
C, H, W = 4, 8, 8


def folds42(y: np.ndarray) -> np.ndarray:
    f = np.zeros(len(y), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def rank01_fit_transform(tr: np.ndarray, *others: np.ndarray):
    """Leak-free average-rank → (0,1) using ONLY tr rows for ranking ties via empirical CDF on tr."""
    tr = np.asarray(tr, float).ravel()
    # empirical CDF from tr
    order = np.argsort(tr, kind="mergesort")
    sorted_tr = tr[order]
    # mid-rank CDF
    n = len(tr)
    # For each value, fraction of tr strictly < x + 0.5 * equals / n
    def transform(x):
        x = np.asarray(x, float).ravel()
        left = np.searchsorted(sorted_tr, x, side="left")
        right = np.searchsorted(sorted_tr, x, side="right")
        return (left + 0.5 * (right - left)) / n

    outs = [transform(tr)]
    for o in others:
        outs.append(transform(o))
    return outs


def build_grids(df_tr0: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame):
    """Fit encoders on tr0 only; emit (N,C,H,W) float32 grids for va and test (+ optional tr0)."""
    # Continuous ranks
    cont_tr, cont_va, cont_te = {}, {}, {}
    for c in CONT:
        a, b, d = rank01_fit_transform(
            df_tr0[c].to_numpy(float),
            df_va[c].to_numpy(float),
            df_te[c].to_numpy(float),
        )
        cont_tr[c], cont_va[c], cont_te[c] = a, b, d

    # Categoricals: LabelEncoder on tr0; unknowns → -1 then mapped to 0.5 sentinel via rank of codes
    cat_tr, cat_va, cat_te = {}, {}, {}
    for c in CAT:
        le = LabelEncoder()
        tr_raw = df_tr0[c].astype(str).to_numpy()
        le.fit(tr_raw)
        classes = set(le.classes_)

        def enc(series):
            s = series.astype(str).to_numpy()
            out = np.full(len(s), -1, np.int32)
            mask = np.array([x in classes for x in s])
            if mask.any():
                out[mask] = le.transform(s[mask])
            return out.astype(float)

        tr_c = enc(df_tr0[c])
        va_c = enc(df_va[c])
        te_c = enc(df_te[c])
        # rank-normalize codes using tr0 (unknowns stay as max+1 before rank — map -1 → n_classes)
        n_cls = len(le.classes_)
        tr_c = np.where(tr_c < 0, n_cls, tr_c)
        va_c = np.where(va_c < 0, n_cls, va_c)
        te_c = np.where(te_c < 0, n_cls, te_c)
        a, b, d = rank01_fit_transform(tr_c, va_c, te_c)
        cat_tr[c], cat_va[c], cat_te[c] = a, b, d

    flag_tr = {c: df_tr0[c].to_numpy(float) for c in FLAGS}
    flag_va = {c: df_va[c].to_numpy(float) for c in FLAGS}
    flag_te = {c: df_te[c].to_numpy(float) for c in FLAGS}

    def pack(n, cont_m, cat_m, flag_m):
        g = np.zeros((n, C, H, W), np.float32)
        # ch0 continuous ranks, ch1 cat ranks, ch2 flags, ch3 local group / neighbor fill
        feat_pos = {}
        for r, col, name in LAYOUT_CELLS:
            feat_pos[name] = (r, col)
            if name in cont_m:
                g[:, 0, r, col] = cont_m[name]
            elif name in cat_m:
                g[:, 1, r, col] = cat_m[name]
            elif name in flag_m:
                g[:, 2, r, col] = flag_m[name]
        # ch3: place feature-group id intensity + pairwise neighbor products for continuity
        group_id = {
            **{c: 0.15 for c in CONT[:4]},
            **{c: 0.35 for c in CONT[4:9]},
            **{c: 0.55 for c in CONT[9:]},
            **{c: 0.75 for c in CAT},
            **{c: 0.95 for c in FLAGS},
        }
        for name, (r, col) in feat_pos.items():
            g[:, 3, r, col] = group_id[name]
        # Fill empty cells with mean of 4-neighborhood from ch0 (structured padding)
        for r in range(H):
            for col in range(W):
                if g[:, 0, r, col].any() or g[:, 1, r, col].any() or g[:, 2, r, col].any():
                    continue
                acc = np.zeros(n, np.float32)
                cnt = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr, cc = r + dr, col + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        acc += g[:, 0, rr, cc] + g[:, 1, rr, cc] + 0.5 * g[:, 2, rr, cc]
                        cnt += 1
                if cnt:
                    g[:, 0, r, col] = acc / cnt
                    g[:, 3, r, col] = 0.05  # pad marker
        return g

    g_tr = pack(len(df_tr0), cont_tr, cat_tr, flag_tr)
    g_va = pack(len(df_va), cont_va, cat_va, flag_va)
    g_te = pack(len(df_te), cont_te, cat_te, flag_te)
    return g_tr, g_va, g_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Build full grids + assert; print 64-row probe")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    print(f"[v51-grid] START NO_SUBMIT={NO_SUBMIT}", flush=True)

    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    y = tr["is_fraud"].to_numpy(np.int8)
    folds = folds42(y)
    assert int((folds == 0).sum()) == 139992

    tr0_m = folds != 0
    va0_m = folds == 0
    df_tr0 = tr.loc[tr0_m, ALL_FEATS].reset_index(drop=True)
    df_va = tr.loc[va0_m, ALL_FEATS].reset_index(drop=True)
    df_te = te[ALL_FEATS].reset_index(drop=True)

    # Leak check: builders never receive y_va / y_te
    g_tr, g_va, g_te = build_grids(df_tr0, df_va, df_te)

    assert g_va.shape == (139992, C, H, W), g_va.shape
    assert g_te.shape == (299984, C, H, W), g_te.shape
    assert np.isfinite(g_va).all() and np.isfinite(g_te).all() and np.isfinite(g_tr).all()

    # 64-row smoke probe
    probe = g_va[:64]
    assert probe.shape == (64, C, H, W)
    assert np.isfinite(probe).all()

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "grid_f0_tr.npy", g_tr)
    np.save(args.out / "grid_f0_va.npy", g_va)
    np.save(args.out / "grid_f0_te.npy", g_te)
    np.save(args.out / "y_f0_va.npy", y[va0_m])
    np.save(args.out / "y_f0_tr.npy", y[tr0_m])
    meta = {
        "NO_SUBMIT": True,
        "C": C, "H": H, "W": W,
        "n_tr0": int(tr0_m.sum()),
        "n_va0": int(va0_m.sum()),
        "n_te": int(len(te)),
        "layout_cells": [{"r": r, "c": c, "feat": n} for r, c, n in LAYOUT_CELLS],
        "leak_free": "encoders/ranks fit on tr0=(folds!=0) only; y_va/y_te never used",
        "smoke_probe_rows": 64,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out / "grid_f0_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[v51-grid] va{g_va.shape} te{g_te.shape} tr{g_tr.shape} ok finite; {meta['elapsed_sec']}s", flush=True)
    print("[v51-grid] HARD_STOP_GRID NO_SUBMIT", flush=True)


if __name__ == "__main__":
    main()
