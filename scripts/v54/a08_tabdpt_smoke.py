#!/usr/bin/env python3
"""V54 A08 TabDPT Fold-0 feasibility smoke. NO_SUBMIT · $0."""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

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
    log("A08 TabDPT feasibility START")
    out = {"NO_SUBMIT": True, "method": "A08_TabDPT", "version": "1.3.2"}
    try:
        from tabdpt import TabDPTClassifier
    except Exception as e:
        out.update({"status": "FEASIBILITY_FAILURE", "error": f"import: {e}"})
        write_json(RUN / "A08_TABDPT_FEASIBILITY.json", out)
        log(f"IMPORT FAIL {e}")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"device={device}")
    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    Xn = tr[NUM + FLAGS].astype(float).to_numpy()
    Xc = np.column_stack([tr[c].astype("category").cat.codes.to_numpy() for c in CAT])
    X = np.nan_to_num(np.hstack([Xn, Xc]).astype(np.float64), nan=0.0)
    champ, r4, folds = load_baselines()
    m0 = folds == 0
    tr_idx, va_idx = np.where(~m0)[0], np.where(m0)[0]
    rng = np.random.RandomState(0)
    # tiny context for feasibility — TabDPT is retrieval/ICL style
    pos, neg = tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0]
    ctx = np.concatenate([
        rng.choice(pos, min(2000, len(pos)), False),
        rng.choice(neg, min(6000, len(neg)), False),
    ])
    # evaluate on subsample of fold0 for speed
    va_s = rng.choice(va_idx, min(8000, len(va_idx)), False)

    try:
        clf = TabDPTClassifier(
            device=device,
            use_flash=False,
            compile=False,
            verbose=True,
        )
        log("fitting / downloading weights if needed…")
        clf.fit(X[ctx], y[ctx])
        pred_s = clf.predict_proba(X[va_s])
        if pred_s.ndim == 2:
            pred_s = pred_s[:, 1]
        solo = float(roc_auc_score(y[va_s], pred_s))
        # map into full fold0 array for gate (only scored subset)
        pred_full = np.full(m0.sum(), np.nan)
        # va_idx positions
        pos_map = {ix: i for i, ix in enumerate(va_idx)}
        for ix, p in zip(va_s, pred_s):
            pred_full[pos_map[ix]] = p
        # fill nan with r4 for unscored rows so blend doesn't break
        r4_va = r4[va_idx]
        pred_full = np.where(np.isfinite(pred_full), pred_full, r4_va)
        cand = r4.copy()
        cand[va_idx] = pred_full
        g = fold0_delta(y, r4, cand, folds)
        blends = []
        for w in (0.05, 0.10, 0.15):
            b = r4.copy()
            b[va_idx] = U(U(r4_va) + w * U(pred_full))
            blends.append({"w": w, **fold0_delta(y, r4, b, folds)})
        best = max(blends, key=lambda x: x["fold0_e5"])
        out.update({
            "status": "SMOKE_OK",
            "device": device,
            "n_context": len(ctx),
            "n_eval": len(va_s),
            "solo_f0_sub": solo,
            "fold0_raw": g,
            "blends": blends,
            "best_blend": best,
            "gate1_hint": bool(best["fold0_e5"] >= 2.0 and best["fold0_sf"] >= 3),
            "note": "eval on 8k Fold-0 subsample; unscored rows filled with R4",
            "elapsed_s": time.time() - T0,
        })
        np.save(RUN / "preds/A08_TabDPT_fold0_sub.npy", pred_s)
        log(f"solo_sub={solo:.5f} blendΔe5={best['fold0_e5']:+.2f} gate1={out['gate1_hint']}")
    except Exception as e:
        out.update({
            "status": "FEASIBILITY_FAILURE",
            "error": repr(e),
            "traceback": traceback.format_exc()[-2000:],
            "elapsed_s": time.time() - T0,
        })
        log(f"FAIL {e}")
    write_json(RUN / "A08_TABDPT_FEASIBILITY.json", out)
    update_state({"a08_tabdpt": out.get("status"), "a08_e5": out.get("best_blend", {}).get("fold0_e5")})
    log("A08 DONE")


if __name__ == "__main__":
    main()
