#!/usr/bin/env python3
"""V54 Wave2 A04 — authentic Yandex TabM Fold-0 on MPS/CPU. NO_SUBMIT."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, RUN, U, load_baselines, fold0_delta, write_json, update_state

NO_SUBMIT = True
assert NO_SUBMIT
T0 = time.time()
VENDOR = RUN / "vendor" / "tabm"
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
    log("Wave2 TabM START")
    # Ensure vendor on path
    sys.path.insert(0, str(VENDOR))
    try:
        import tabm as tabm_pkg
        log(f"tabm import from {getattr(tabm_pkg, '__file__', '?')}")
    except Exception as e:
        write_json(RUN / "A04_TABM_FEASIBILITY.json", {
            "NO_SUBMIT": True, "status": "FEASIBILITY_FAILURE", "error": str(e),
        })
        log(f"IMPORT FAIL {e}")
        return

    # Discover API
    api = {}
    for name in ("TabM", "Model", "make_tabm", "TabMModel"):
        if hasattr(tabm_pkg, name):
            api[name] = getattr(tabm_pkg, name)
    log(f"tabm attrs sample: {[a for a in dir(tabm_pkg) if not a.startswith('_')][:30]}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    Xn = tr[NUM + FLAGS].astype(float).to_numpy()
    Xc = np.column_stack([tr[c].astype("category").cat.codes.to_numpy() for c in CAT])
    X = np.nan_to_num(np.hstack([Xn, Xc]).astype(np.float32), nan=0.0)
    champ, r4, folds = load_baselines()
    m0 = folds == 0
    tr_idx, va_idx = np.where(~m0)[0], np.where(m0)[0]

    # subsample for Fold-0 canary
    rng = np.random.RandomState(0)
    pos, neg = tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0]
    sm = np.concatenate([
        rng.choice(pos, min(10000, len(pos)), False),
        rng.choice(neg, min(40000, len(neg)), False),
    ])
    rng.shuffle(sm)
    Xtr, Xva_inner, ytr, yva_inner = train_test_split(
        X[sm], y[sm], test_size=0.15, stratify=y[sm], random_state=0
    )
    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr).astype(np.float32)
    Xvi_s = sc.transform(Xva_inner).astype(np.float32)
    Xfo_s = sc.transform(X[va_idx]).astype(np.float32)

    # Prefer official TabM if available; else document ASSET_GAP on API
    status = "unknown"
    pred = None
    try:
        # Official package pattern (yandex-research/tabm): tabm.TabM
        if hasattr(tabm_pkg, "TabM"):
            from tabm import TabM
            d_in = Xtr_s.shape[1]
            # Compact Fold-0 canary (MPS 18GB-safe)
            model = TabM.make(
                n_num_features=d_in,
                cat_cardinalities=[],
                d_out=1,
                n_blocks=2,
                d_block=128,
                dropout=0.1,
                k=8,
                arch_type="tabm",
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            xb = torch.from_numpy(Xtr_s).to(device)
            yb = torch.from_numpy(ytr.astype(np.float32)).to(device)
            model.train()
            n_epochs = 20
            bs = 4096
            for ep in range(n_epochs):
                perm = rng.permutation(len(ytr))
                total = 0.0
                for i in range(0, len(ytr), bs):
                    idx = perm[i : i + bs]
                    opt.zero_grad()
                    # TabM forward: (x_num, x_cat) -> (batch, k, d_out) or similar
                    out = model(xb[idx], None)
                    if out.ndim == 3:
                        out = out.mean(dim=1)
                    logits = out.squeeze(-1)
                    loss = F.binary_cross_entropy_with_logits(logits, yb[idx])
                    loss.backward()
                    opt.step()
                    total += float(loss.item()) * len(idx)
                if (ep + 1) % 5 == 0:
                    log(f"  epoch {ep+1} loss={total/len(ytr):.4f}")
            model.eval()
            with torch.no_grad():
                out = model(torch.from_numpy(Xfo_s).to(device), None)
                if out.ndim == 3:
                    out = out.mean(dim=1)
                pred = torch.sigmoid(out.squeeze(-1)).cpu().numpy()
            status = "trained_tabm_make"
        else:
            status = "FEASIBILITY_FAILURE"
            write_json(RUN / "A04_TABM_FEASIBILITY.json", {
                "NO_SUBMIT": True, "status": status,
                "reason": "TabM.make API not found",
                "dir": [a for a in dir(tabm_pkg) if not a.startswith("_")],
            })
            log("No TabM.make — stop")
            return
    except Exception as e:
        status = "FEASIBILITY_FAILURE"
        write_json(RUN / "A04_TABM_FEASIBILITY.json", {
            "NO_SUBMIT": True, "status": status, "error": repr(e),
            "dir": [a for a in dir(tabm_pkg) if not a.startswith("_")],
        })
        log(f"TRAIN FAIL {e}")
        return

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
        "method": "A04_TabM_yandex",
        "status": status,
        "device": str(device),
        "authentic": True,
        "solo_f0": solo,
        "fold0_raw": g,
        "blends": blends,
        "best_blend": best,
        "gate1_hint": bool(best["fold0_e5"] >= 2.0 and best["fold0_sf"] >= 3),
        "elapsed_s": time.time() - T0,
    }
    np.save(RUN / "preds/A04_TabM_fold0.npy", pred)
    write_json(RUN / "A04_TABM_FOLD0.json", out)
    update_state({"a04_tabm": out["gate1_hint"], "a04_e5": best["fold0_e5"]})
    log(f"solo={solo:.5f} blendΔe5={best['fold0_e5']:+.2f} gate1={out['gate1_hint']}")
    log("Wave2 TabM DONE")


if __name__ == "__main__":
    main()
