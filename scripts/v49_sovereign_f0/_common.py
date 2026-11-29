"""V49.1 shared helpers. NO_SUBMIT. Zero competitor preds."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

NO_SUBMIT = True
assert NO_SUBMIT

FEATS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CAT_NATIVE = [
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
BAN = ("step_ab", "step_ag", "monya1", "areeb", "aman", "gpw", "cartoonist", "._")
T0 = time.time()


def log(tag: str, m: str) -> None:
    print(f"[{time.time()-T0:7.1f}s][{tag}] {m}", flush=True)


def refuse_banned(path: Path) -> None:
    s = str(path).lower()
    for b in BAN:
        if b in s:
            raise RuntimeError(f"SOVEREIGN BAN: {path}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def fold0_masks(y: np.ndarray):
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    return folds != 0, folds == 0, folds


def antithetic_orders(n=24, k_pairs=2, seed=47):
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(k_pairs):
        o = rng.permutation(n)
        out.append(o)
        out.append(o[::-1].copy())
    return np.stack(out, 0)


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2))


def load_train_test(data: Path):
    refuse_banned(data)
    tr = pd.read_csv(data / "train.csv")
    te = pd.read_csv(data / "test.csv")
    refuse_banned(data / "train.csv")
    refuse_banned(data / "test.csv")
    return tr, te
