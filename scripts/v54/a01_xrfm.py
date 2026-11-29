#!/usr/bin/env python3
"""V54 A01 — authentic xRFM Fold-0 then conditional 5-fold. NO_SUBMIT."""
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
from harness import ROOT, RUN, U, load_baselines, evaluate_candidate, fold0_delta, write_json, update_state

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


def load_X(tr):
    Xn = tr[NUM + FLAGS].astype(float).to_numpy()
    Xc = np.column_stack([tr[c].astype("category").cat.codes.to_numpy() for c in CAT])
    return np.nan_to_num(np.hstack([Xn, Xc]).astype(np.float64), nan=0.0)


def main():
    log("A01 xRFM START")
    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    X = load_X(tr)
    champ, r4, folds = load_baselines()
    m0 = folds == 0
    tr_idx = np.where(~m0)[0]
    va_idx = np.where(m0)[0]

    # subsample train for Fold-0 feasibility (18GB RAM)
    rng = np.random.RandomState(0)
    pos = tr_idx[y[tr_idx] == 1]
    neg = tr_idx[y[tr_idx] == 0]
    n_pos = min(15000, len(pos))
    n_neg = min(45000, len(neg))
    sm = np.concatenate([rng.choice(pos, n_pos, False), rng.choice(neg, n_neg, False)])
    rng.shuffle(sm)
    Xtr_full, ytr_full = X[sm], y[sm]
    X_fit, X_val, y_fit, y_val = train_test_split(
        Xtr_full, ytr_full, test_size=0.15, stratify=ytr_full, random_state=0
    )
    sc = StandardScaler().fit(X_fit)
    X_fit_s, X_val_s = sc.transform(X_fit), sc.transform(X_val)
    X_va_s = sc.transform(X[va_idx])

    log(f"fit n={len(y_fit)} val n={len(y_val)} leaf probe…")
    model = xRFM(
        max_leaf_size=20000,
        n_trees=1,
        device="cpu",
        random_state=0,
        verbose=False,
        time_limit_s=900,
        classification_mode="zero_one",
    )
    model.fit(X_fit_s, y_fit, X_val_s, y_val)
    # predict
    if hasattr(model, "predict_proba"):
        pred = model.predict_proba(X_va_s)
        if pred.ndim == 2:
            pred = pred[:, 1]
    else:
        pred = model.predict(X_va_s).astype(float)
    pred = np.asarray(pred, float).ravel()
    log(f"pred mean={pred.mean():.4f} std={pred.std():.4f} solo_f0={roc_auc_score(y[va_idx], pred):.5f}")

    cand = r4.copy()
    cand[va_idx] = pred
    g = fold0_delta(y, r4, cand, folds)
    blends = []
    for w in (0.05, 0.10, 0.15, 0.20):
        b = r4.copy()
        b[va_idx] = U(U(r4[va_idx]) + w * U(pred))
        blends.append({"w": w, **fold0_delta(y, r4, b, folds)})
    best = max(blends, key=lambda x: x["fold0_e5"])
    log(f"raw F0Δe5={g['fold0_e5']:+.2f} best_blend w={best['w']} F0Δe5={best['fold0_e5']:+.2f} hint={best['screen_hint']}")

    out = {
        "NO_SUBMIT": True,
        "method": "A01_xRFM",
        "n_fit": len(y_fit),
        "n_val": len(y_val),
        "solo_f0": float(roc_auc_score(y[va_idx], pred)),
        "fold0_raw": g,
        "blends": blends,
        "best_blend": best,
        "scale_to_5f": bool(best["fold0_e5"] >= 2.0 and best["fold0_sf"] >= 3),
        "elapsed_s": time.time() - T0,
    }
    np.save(RUN / "preds/A01_xRFM_fold0_pred.npy", pred)
    write_json(RUN / "A01_XRFM_FOLD0.json", out)

    if out["scale_to_5f"]:
        log("Gate1 PASS — running 5-fold (subsampled)…")
        oof = np.zeros(len(y), float)
        for k in range(5):
            trm, vam = folds != k, folds == k
            idx = np.where(trm)[0]
            pos = idx[y[idx] == 1]
            neg = idx[y[idx] == 0]
            sm = np.concatenate([
                rng.choice(pos, min(12000, len(pos)), False),
                rng.choice(neg, min(36000, len(neg)), False),
            ])
            Xf, Xv, yf, yv = train_test_split(X[sm], y[sm], test_size=0.15, stratify=y[sm], random_state=k)
            sck = StandardScaler().fit(Xf)
            mdl = xRFM(max_leaf_size=20000, n_trees=1, device="cpu", random_state=k, verbose=False, time_limit_s=600)
            mdl.fit(sck.transform(Xf), yf, sck.transform(Xv), yv)
            p = mdl.predict_proba(sck.transform(X[vam]))
            oof[vam] = p[:, 1] if getattr(p, "ndim", 1) == 2 else p
            log(f"  fold{k} solo={roc_auc_score(y[vam], oof[vam]):.5f}")
        np.save(RUN / "preds/A01_xRFM_oof.npy", oof)
        full = evaluate_candidate(y, oof, champ, r4, folds, name="A01_xRFM")
        write_json(RUN / "A01_XRFM_FULL.json", full)
        update_state({"a01": "full_done", "a01_advance": full["advance_gate3"]})
        log(f"A01 full advance={full['advance_gate3']} best_blend={full['best_blend']}")
    else:
        update_state({"a01": "fold0_fail", "a01_best_e5": best["fold0_e5"]})
        log("Gate1 FAIL — no 5-fold scale")
    log("A01 DONE")


if __name__ == "__main__":
    main()
