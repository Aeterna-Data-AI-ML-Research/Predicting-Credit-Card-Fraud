#!/usr/bin/env python3
"""V54 A01 xRFM small Fold-0 smoke: ≤30k train, time_limit_s=300. NO_SUBMIT."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xrfm import xRFM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, RUN, U, load_baselines, fold0_delta, write_json, update_state

NO_SUBMIT = True
assert NO_SUBMIT
T0 = time.time()
FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
NUM = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def main():
    log("A01 SMOKE ≤30k time_limit=300 START")
    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    Xn = tr[NUM + FLAGS].astype(float).to_numpy()
    Xc = np.column_stack([tr[c].astype("category").cat.codes.to_numpy() for c in CAT])
    X = np.nan_to_num(np.hstack([Xn, Xc]).astype(np.float64), nan=0.0)
    champ, r4, folds = load_baselines()
    m0 = folds == 0
    tr_idx, va_idx = np.where(~m0)[0], np.where(m0)[0]
    rng = np.random.RandomState(0)
    pos, neg = tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0]
    # ≤30k total: 7.5k pos + 22.5k neg
    sm = np.concatenate([
        rng.choice(pos, min(7500, len(pos)), False),
        rng.choice(neg, min(22500, len(neg)), False),
    ])
    rng.shuffle(sm)
    assert len(sm) <= 30000
    Xf, Xv, yf, yv = train_test_split(X[sm], y[sm], test_size=0.15, stratify=y[sm], random_state=0)
    sc = StandardScaler().fit(Xf)
    log(f"n_fit={len(yf)} n_inner_val={len(yv)} n_fold0={m0.sum()}")
    model = xRFM(
        max_leaf_size=15000,
        n_trees=1,
        device="cpu",
        random_state=0,
        verbose=True,
        time_limit_s=300,
        classification_mode="zero_one",
    )
    model.fit(sc.transform(Xf), yf, sc.transform(Xv), yv)
    pred = model.predict_proba(sc.transform(X[va_idx]))
    if getattr(pred, "ndim", 1) == 2:
        pred = pred[:, 1]
    pred = np.asarray(pred, float).ravel()
    solo = float(roc_auc_score(y[va_idx], pred))
    cand = r4.copy()
    cand[va_idx] = pred
    g = fold0_delta(y, r4, cand, folds)
    blends = []
    for w in (0.05, 0.10, 0.15, 0.20):
        b = r4.copy()
        b[va_idx] = U(U(r4[va_idx]) + w * U(pred))
        blends.append({"w": w, **fold0_delta(y, r4, b, folds)})
    best = max(blends, key=lambda x: x["fold0_e5"])
    out = {
        "NO_SUBMIT": True,
        "method": "A01_xRFM_smoke",
        "n_train_cap": 30000,
        "n_fit": len(yf),
        "time_limit_s": 300,
        "solo_f0": solo,
        "fold0_raw": g,
        "blends": blends,
        "best_blend": best,
        "gate1_hint": bool(best["fold0_e5"] >= 2.0 and best["fold0_sf"] >= 3),
        "elapsed_s": time.time() - T0,
    }
    np.save(RUN / "preds/A01_xRFM_smoke_fold0.npy", pred)
    write_json(RUN / "A01_XRFM_SMOKE.json", out)
    update_state({"a01_smoke": out["gate1_hint"], "a01_smoke_e5": best["fold0_e5"]})
    log(f"solo_f0={solo:.5f} rawΔe5={g['fold0_e5']:+.2f} best_w={best['w']} blendΔe5={best['fold0_e5']:+.2f} gate1={out['gate1_hint']}")
    log("A01 SMOKE DONE")


if __name__ == "__main__":
    main()
