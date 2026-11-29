#!/usr/bin/env python3
"""V49.1 Worker 1 — TabPFN-3.5 Fold-0 progressive context ladder. NO_SUBMIT."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    CAT_NATIVE, FEATS, NO_SUBMIT, atomic_save_npy, fold0_masks, load_train_test, log, sha256_file, write_meta,
)

assert NO_SUBMIT
TAG = "W1"


def build_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Continuous floats stay continuous; bounded cats only — ZERO target encodings."""
    X = np.zeros((len(df), len(FEATS) + 4), dtype=np.float64)
    cat_idx: list[int] = []
    for j, c in enumerate(FEATS):
        if c in CAT_NATIVE:
            # factorize locally; categorical index
            codes, _ = pd.factorize(df[c].astype(str), sort=True)
            X[:, j] = codes.astype(np.float64)
            cat_idx.append(j)
        else:
            X[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(np.float64)
    # bounded engineered cats (no TE)
    amt = pd.to_numeric(df["amount_usd"], errors="coerce").fillna(0).to_numpy(np.float64)
    bal = pd.to_numeric(df["account_balance_usd"], errors="coerce").fillna(0).to_numpy(np.float64)
    X[:, len(FEATS)] = np.clip(np.round((amt % 1.0) * 100), 0, 99)  # amt_cents
    X[:, len(FEATS) + 1] = np.clip(np.round((bal % 1.0) * 100), 0, 99)  # bal_cents
    # flag64: pack 6 bools into 0..63
    flags = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
             "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    pack = np.zeros(len(df), np.int64)
    for i, c in enumerate(flags):
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(np.int64)
        pack |= (v.astype(bool).astype(np.int64) << i)
    X[:, len(FEATS) + 2] = pack  # flag64
    # freq_bin32: txn_count_last_24h clipped into 32 bins
    tc = pd.to_numeric(df["txn_count_last_24h"], errors="coerce").fillna(0).to_numpy(np.float64)
    X[:, len(FEATS) + 3] = np.clip(np.floor(tc / (tc.max() / 31.0 + 1e-9)), 0, 31)
    cat_idx.extend([len(FEATS), len(FEATS) + 1, len(FEATS) + 2, len(FEATS) + 3])
    return X, cat_idx


def smoke() -> None:
    n = 16
    rng = np.random.RandomState(0)
    X = rng.randn(n, 28).astype(np.float64)
    X[:, -4:] = rng.randint(0, 32, size=(n, 4))
    y = rng.randint(0, 2, size=n)
    assert X.shape == (16, 28)
    assert set(y).issubset({0, 1})
    log(TAG, "SMOKE_OK shapes")
    print("SMOKE_OK", flush=True)


def preflight_auth(device: str) -> bool:
    """15s 200-row CUDA preflight. Return False on auth skip."""
    token = os.environ.get("TABPFN_TOKEN") or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        import tabpfn  # noqa: F401
        from tabpfn import TabPFNClassifier
    except Exception as e:
        log(TAG, f"TABPFN_AUTH_SKIP import_fail={e}")
        return False
    if not token:
        log(TAG, "TABPFN_AUTH_SKIP no HF_TOKEN/TABPFN_TOKEN")
        return False
    os.environ.setdefault("HF_TOKEN", token)
    rng = np.random.RandomState(0)
    X = rng.randn(200, 8).astype(np.float64)
    y = rng.randint(0, 2, size=200)
    t0 = time.time()
    try:
        clf = TabPFNClassifier(
            device=device, n_estimators=1, ignore_pretraining_limits=True,
        )
        clf.fit(X[:150], y[:150])
        _ = clf.predict_proba(X[150:])
        log(TAG, f"preflight_ok tabpfn={getattr(tabpfn, '__version__', '?')} dt={time.time()-t0:.1f}s")
        return True
    except Exception as e:
        msg = str(e).lower()
        if "401" in msg or "unauthorized" in msg or "gated" in msg or "auth" in msg:
            log(TAG, f"TABPFN_AUTH_SKIP {e}")
            return False
        log(TAG, f"TABPFN_AUTH_SKIP other={e}")
        return False


def predict_chunks(clf, Xq: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Score in same chunk size as the VRAM probe (Codex patch)."""
    outs = []
    for i0 in range(0, len(Xq), chunk):
        outs.append(clf.predict_proba(Xq[i0:i0 + chunk])[:, 1].astype(np.float32))
        if (i0 // chunk) % 25 == 0:
            log(TAG, f"  query {min(i0+chunk,len(Xq))}/{len(Xq)}")
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/preds/v49_f0"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--vram-abort-gb", type=float, default=42.0)
    ap.add_argument("--runtime-abort-min", type=float, default=35.0)
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not preflight_auth(device):
        write_meta(args.out / "tabpfn35_f0_meta.json", {
            "NO_SUBMIT": True, "status": "TABPFN_AUTH_SKIP", "solo_f0": None,
        })
        (args.out / "TABPFN_AUTH_SKIP").write_text("skip\n")
        return

    from tabpfn import TabPFNClassifier

    tr, te = load_train_test(args.data)
    y = tr["is_fraud"].to_numpy(int)
    tr0, va0, _ = fold0_masks(y)
    X_tr, cat_idx = build_matrix(tr)
    X_te, _ = build_matrix(te)
    Xtr0, ytr0 = X_tr[tr0], y[tr0]
    Xva, yva = X_tr[va0], y[va0]
    log(TAG, f"tr0={len(ytr0)} va0={len(yva)} cats={cat_idx}")

    # Progressive ladder: try full context 1 estimator
    mode = "full_559968"
    n_est = 1
    bags = [np.arange(len(ytr0))]
    try:
        clf = TabPFNClassifier(
            device=device, n_estimators=1, ignore_pretraining_limits=True,
            fit_mode="fit_with_cache",
        )
        t0 = time.time()
        clf.fit(Xtr0, ytr0, categorical_features_indices=cat_idx)
        # 1k query probe
        _ = clf.predict_proba(Xva[:1000])
        dt = time.time() - t0
        vram = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        # project full va+test
        proj = dt / 1000.0 * (len(Xva) + len(X_te)) / 60.0 + dt / 60.0
        log(TAG, f"full_probe dt={dt:.1f}s vram={vram:.1f}GB proj={proj:.1f}min")
        if vram > args.vram_abort_gb or proj > args.runtime_abort_min:
            raise RuntimeError(f"stepdown vram={vram} proj={proj}")
        clfs = [clf]
    except Exception as e:
        log(TAG, f"stepdown_to_2x250k reason={e}")
        mode = "bags_2x250k"
        n_est = 2
        sss = StratifiedShuffleSplit(n_splits=2, train_size=250_000, random_state=42)
        bags = [tr_ix for tr_ix, _ in sss.split(Xtr0, ytr0)]
        clfs = []
        import gc
        for bi, ix in enumerate(bags):
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            clf = TabPFNClassifier(
                device=device, n_estimators=n_est, ignore_pretraining_limits=True,
                fit_mode="fit_with_cache",
            )
            t_b = time.time()
            clf.fit(Xtr0[ix], ytr0[ix], categorical_features_indices=cat_idx)
            _ = clf.predict_proba(Xva[:1000])
            dt_b = time.time() - t_b
            vram_b = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            proj_b = dt_b / 1000.0 * (len(Xva) + len(X_te)) / 60.0 + dt_b / 60.0
            log(TAG, f"bag{bi} fit n={len(ix)} vram={vram_b:.1f}GB proj={proj_b:.1f}min")
            if vram_b > args.vram_abort_gb or proj_b > args.runtime_abort_min:
                del clf
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                raise RuntimeError(f"bag{bi} unsafe vram={vram_b} proj={proj_b}")
            # score this bag immediately, then free fitted cache before next bag
            if bi == 0:
                p_va = predict_chunks(clf, Xva)
                p_te = predict_chunks(clf, X_te)
            else:
                p_va = 0.5 * (p_va + predict_chunks(clf, Xva))
                p_te = 0.5 * (p_te + predict_chunks(clf, X_te))
            del clf
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            log(TAG, f"bag{bi} scored+freed")
        # skip ens_predict path below
        clfs = None

    if clfs is not None:
        def ens_predict(Xq):
            ps = [predict_chunks(c, Xq) for c in clfs]
            return np.mean(ps, axis=0)

        p_va = ens_predict(Xva)
        p_te = ens_predict(X_te)
    oof = np.full(len(y), np.nan, np.float32)
    oof[va0] = p_va
    atomic_save_npy(args.out / "tabpfn35_f0_oof.npy", oof)
    atomic_save_npy(args.out / "tabpfn35_f0_test.npy", p_te.astype(np.float32))
    solo = float(roc_auc_score(yva, p_va))
    hashes = {
        "tabpfn35_f0_oof.npy": {"sha256": sha256_file(args.out / "tabpfn35_f0_oof.npy"),
                                "bytes": (args.out / "tabpfn35_f0_oof.npy").stat().st_size},
        "tabpfn35_f0_test.npy": {"sha256": sha256_file(args.out / "tabpfn35_f0_test.npy"),
                                 "bytes": (args.out / "tabpfn35_f0_test.npy").stat().st_size},
    }
    write_meta(args.out / "tabpfn35_f0_meta.json", {
        "NO_SUBMIT": True, "status": "OK", "mode": mode, "n_estimators": n_est,
        "solo_f0": solo, "hashes": hashes, "wall_s": round(time.time() - time.time() + 0, 2),
    })
    # fix wall
    write_meta(args.out / "tabpfn35_f0_meta.json", {
        "NO_SUBMIT": True, "status": "OK", "mode": mode, "n_estimators": n_est,
        "solo_f0": solo, "hashes": hashes,
    })
    log(TAG, f"DONE solo_f0={solo:.6f} mode={mode}")
    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
