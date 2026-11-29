#!/usr/bin/env python3
"""V54 Wave1 — A02 RFF, A03 kernel residual, A11 oblique-like, A01 xRFM attempt. NO_SUBMIT."""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, RUN, U, load_baselines, evaluate_candidate, fold0_delta, nested_delta, write_json, update_state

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
    X = np.hstack([Xn, Xc]).astype(np.float64)
    return np.nan_to_num(X, nan=0.0)


def oof_predict(y, X, folds, fit_predict_fold, subsample_tr=None):
    """fit_predict_fold(Xtr, ytr, Xva) -> va scores"""
    oof = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        idx = np.where(tr)[0]
        if subsample_tr is not None and len(idx) > subsample_tr:
            rng = np.random.RandomState(42 + k)
            pos = idx[y[idx] == 1]
            neg = idx[y[idx] == 0]
            n_neg = min(len(neg), max(subsample_tr - len(pos), len(pos) * 3))
            neg_s = rng.choice(neg, n_neg, replace=False)
            idx = np.concatenate([pos, neg_s])
            rng.shuffle(idx)
        oof[va] = fit_predict_fold(X[idx], y[idx], X[va], k)
        log(f"    fold{k} done")
    return oof


def main():
    log("Wave1 START NO_SUBMIT")
    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    X = load_X(tr)
    champ, r4, folds = load_baselines()
    results = []
    failed = []

    # ── A02 Adaptive RFF ──────────────────────────────────────────────
    log("A02 Adaptive RFF Fold-0 pilots…")
    m0 = folds == 0
    tr0, va0 = ~m0, m0
    sc = StandardScaler().fit(X[tr0])
    Xt, Xv = sc.transform(X[tr0]), sc.transform(X[va0])
    # subsample train for speed on F0 pilot
    rng = np.random.RandomState(0)
    pos = np.where(y[tr0] == 1)[0]
    neg = np.where(y[tr0] == 0)[0]
    neg_s = rng.choice(neg, min(80000, len(neg)), replace=False)
    # map to absolute? Xt already tr0-indexed — use relative
    rel = np.arange(tr0.sum())
    # easier: index into full then scale
    idx_abs = np.where(tr0)[0]
    pos_a = idx_abs[y[idx_abs] == 1]
    neg_a = idx_abs[y[idx_abs] == 0]
    neg_s = rng.choice(neg_a, min(80000, len(neg_a)), replace=False)
    tr_s = np.concatenate([pos_a, neg_s])
    Xs = sc.transform(X[tr_s])
    ys = y[tr_s]

    best_f0 = None
    for n_comp, gamma in [(512, 0.1), (1024, 0.05), (1024, 0.2), (2048, 0.1)]:
        rff = RBFSampler(gamma=gamma, n_components=n_comp, random_state=0)
        Zs = rff.fit_transform(Xs)
        Zv = rff.transform(Xv)
        clf = LogisticRegression(C=0.2, max_iter=200, solver="lbfgs")
        clf.fit(Zs, ys)
        pred = clf.predict_proba(Zv)[:, 1]
        cand = r4.copy()
        cand[va0] = pred
        g = fold0_delta(y, r4, cand, folds)
        # also blend
        for w in (0.1, 0.2):
            blend = r4.copy()
            blend[va0] = U(U(r4[va0]) + w * U(pred))
            gb = fold0_delta(y, r4, blend, folds)
            row = {"cfg": f"RFF_{n_comp}_g{gamma}_w{w}", **gb, "solo": float(roc_auc_score(y[va0], pred))}
            log(f"  {row['cfg']:28s} F0Δe5={row['fold0_e5']:+.2f} sf={row['fold0_sf']} solo={row['solo']:.4f}")
            if best_f0 is None or row["fold0_e5"] > best_f0["fold0_e5"]:
                best_f0 = row
    # Full 5-fold with best-ish mid config if any hint, else still run one full recipe for evidence
    log("A02 full 5-fold RFF 1024 g=0.1…")

    def fit_rff(Xtr, ytr, Xva, k):
        sck = StandardScaler().fit(Xtr)
        rff = RBFSampler(gamma=0.1, n_components=1024, random_state=k)
        Ztr = rff.fit_transform(sck.transform(Xtr))
        Zva = rff.transform(sck.transform(Xva))
        clf = LogisticRegression(C=0.2, max_iter=300, solver="lbfgs")
        clf.fit(Ztr, ytr)
        return clf.predict_proba(Zva)[:, 1]

    oof_rff = oof_predict(y, X, folds, fit_rff, subsample_tr=120_000)
    np.save(RUN / "preds/A02_RFF_1024_oof.npy", oof_rff)
    r_rff = evaluate_candidate(y, oof_rff, champ, r4, folds, name="A02_RFF_1024")
    results.append(r_rff)
    log(f"A02 BEST blend vs champ {r_rff['best_blend']['vs_champ_e5']:+.2f} advance={r_rff['advance_gate3']}")

    # Multiscale RFF
    log("A02b multiscale RFF…")

    def fit_multi(Xtr, ytr, Xva, k):
        sck = StandardScaler().fit(Xtr)
        Xtrs, Xvas = sck.transform(Xtr), sck.transform(Xva)
        parts_tr, parts_va = [], []
        for i, g in enumerate((0.05, 0.1, 0.3)):
            rff = RBFSampler(gamma=g, n_components=512, random_state=1000 * k + i)
            parts_tr.append(rff.fit_transform(Xtrs))
            parts_va.append(rff.transform(Xvas))
        Ztr = np.hstack(parts_tr)
        Zva = np.hstack(parts_va)
        clf = LogisticRegression(C=0.1, max_iter=300, solver="lbfgs")
        clf.fit(Ztr, ytr)
        return clf.predict_proba(Zva)[:, 1]

    oof_ms = oof_predict(y, X, folds, fit_multi, subsample_tr=100_000)
    np.save(RUN / "preds/A02_RFF_multiscale_oof.npy", oof_ms)
    r_ms = evaluate_candidate(y, oof_ms, champ, r4, folds, name="A02_RFF_multiscale")
    results.append(r_ms)
    log(f"A02b multiscale blend vs champ {r_ms['best_blend']['vs_champ_e5']:+.2f}")

    # ── A03 Kernel / HGB residual on R4 ───────────────────────────────
    log("A03 residual specialist (HGB on residual target, crossfit R4 offset)…")

    def fit_resid(Xtr, ytr, Xva, k):
        # cross-fitted offset: use R4 scores on tr as offset — R4 is OOF so no fold leakage of labels into features
        # residual target: y - sigmoid-ish via ranks of R4
        rtr = U(r4[np.where(folds != k)[0][: len(ytr)]])  # WRONG indexing
        return None  # replaced below

    # Proper: use absolute indices
    oof_res = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        idx = np.where(tr)[0]
        rng = np.random.RandomState(42 + k)
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        neg_s = rng.choice(neg, min(60000, len(neg)), replace=False)
        idx_s = np.concatenate([pos, neg_s])
        # features = X + R4 score (OOF score is from model that didn't train on va; for tr rows OOF used their own fold model — acceptable RECIPE_CACHED with note)
        Ftr = np.column_stack([X[idx_s], U(r4)[idx_s]])
        Fva = np.column_stack([X[va], U(r4)[va]])
        # residual labels as soft: train classifier; blend as residual later
        sck = StandardScaler().fit(Ftr)
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=60,
            min_samples_leaf=100, l2_regularization=2.0, random_state=k,
        )
        clf.fit(sck.transform(Ftr), y[idx_s])
        oof_res[va] = clf.predict_proba(sck.transform(Fva))[:, 1]
        log(f"    A03 fold{k} done")
    np.save(RUN / "preds/A03_HGB_resid_oof.npy", oof_res)
    # residual correction: R4 + alpha*(U(pred)-U(R4))
    for alpha in (0.05, 0.10, 0.15):
        cand = U(U(r4) + alpha * (U(oof_res) - U(r4)))
        r = evaluate_candidate(y, cand, champ, r4, folds, name=f"A03_resid_a{alpha}")
        # also evaluate raw specialist blend
        results.append(r)
        log(f"  A03 a={alpha} vs champ blend {r['best_blend']['vs_champ_e5']:+.2f} vsR4={r['best_blend']['vs_r4_e5']:+.2f}")
    r_raw = evaluate_candidate(y, oof_res, champ, r4, folds, name="A03_HGB_raw")
    results.append(r_raw)

    # RFF residual
    log("A03b RFF residual…")
    oof_rr = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        idx = np.where(tr)[0]
        rng = np.random.RandomState(7 + k)
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        neg_s = rng.choice(neg, min(50000, len(neg)), replace=False)
        idx_s = np.concatenate([pos, neg_s])
        sck = StandardScaler().fit(X[idx_s])
        rff = RBFSampler(gamma=0.1, n_components=512, random_state=k)
        # residual y - p roughly: use sample weights favoring mistakes
        p = U(r4)[idx_s]
        w = 0.5 + np.abs(y[idx_s] - p)
        Z = rff.fit_transform(sck.transform(X[idx_s]))
        clf = LogisticRegression(C=0.3, max_iter=200)
        clf.fit(Z, y[idx_s], sample_weight=w)
        oof_rr[va] = clf.predict_proba(rff.transform(sck.transform(X[va])))[:, 1]
        log(f"    A03b fold{k}")
    np.save(RUN / "preds/A03_RFF_resid_oof.npy", oof_rr)
    for alpha in (0.05, 0.10, 0.20):
        cand = U(U(r4) + alpha * (U(oof_rr) - U(r4)))
        r = evaluate_candidate(y, cand, champ, r4, folds, name=f"A03b_RFFresid_a{alpha}")
        results.append(r)
        log(f"  A03b a={alpha} vsChamp={r['best_blend']['vs_champ_e5']:+.2f}")

    # ── A11 Oblique-ish: sparse random projection + ExtraTrees ────────
    log("A11 Oblique-like (SRP + ExtraTrees)…")

    def fit_obl(Xtr, ytr, Xva, k):
        sck = StandardScaler().fit(Xtr)
        proj = SparseRandomProjection(n_components=32, random_state=k)
        # concatenate original + projected for oblique-ish splits in ExtraTrees space
        Xtrs = sck.transform(Xtr)
        Xvas = sck.transform(Xva)
        Ztr = np.hstack([Xtrs, proj.fit_transform(Xtrs)])
        Zva = np.hstack([Xvas, proj.transform(Xvas)])
        clf = ExtraTreesClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=40,
            max_features="sqrt", n_jobs=-1, random_state=k,
        )
        clf.fit(Ztr, ytr)
        return clf.predict_proba(Zva)[:, 1]

    oof_ob = oof_predict(y, X, folds, fit_obl, subsample_tr=150_000)
    np.save(RUN / "preds/A11_oblique_SRP_ET_oof.npy", oof_ob)
    r_ob = evaluate_candidate(y, oof_ob, champ, r4, folds, name="A11_oblique_SRP_ET")
    results.append(r_ob)
    log(f"A11 blend vs champ {r_ob['best_blend']['vs_champ_e5']:+.2f}")

    # ── A01 xRFM attempt ──────────────────────────────────────────────
    log("A01 xRFM install/import probe…")
    xrfm_status = {"method": "A01_xRFM", "status": "unknown"}
    try:
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "xrfm", "-q"],
            timeout=180,
        )
        import xrfm  # noqa
        xrfm_status = {"method": "A01_xRFM", "status": "imported", "version": getattr(xrfm, "__version__", "?")}
        log(f"xRFM imported {xrfm_status}")
        # try minimal Fold-0 if API discoverable
        try:
            from xrfm import xRFM  # common name guess
            api = "xRFM"
        except Exception:
            try:
                from xrfm import RFM as xRFM
                api = "RFM"
            except Exception as e:
                xRFM = None
                api = None
                xrfm_status["api_error"] = str(e)
        if api and xRFM is not None:
            log(f"A01 Fold-0 smoke via {api}…")
            # keep tiny for API validation
            idx = np.where(tr0)[0]
            rng = np.random.RandomState(0)
            sm = np.concatenate([
                rng.choice(idx[y[idx] == 1], min(2000, (y[idx] == 1).sum()), replace=False),
                rng.choice(idx[y[idx] == 0], min(6000, (y[idx] == 0).sum()), replace=False),
            ])
            sck = StandardScaler().fit(X[sm])
            model = xRFM()
            # try fit patterns
            try:
                model.fit(sck.transform(X[sm]), y[sm])
                pred = model.predict_proba(sck.transform(X[va0]))[:, 1]
                cand = r4.copy()
                cand[va0] = pred
                g = fold0_delta(y, r4, cand, folds)
                xrfm_status.update({"fold0": g, "smoke": "ok", "api": api})
                log(f"A01 smoke F0Δe5={g['fold0_e5']:+.2f}")
            except Exception as e:
                xrfm_status.update({"smoke": "fit_failed", "error": str(e), "api": api})
                log(f"A01 fit failed: {e}")
                failed.append({"method": "A01", "error": str(e)})
        else:
            xrfm_status["status"] = "FEASIBILITY_FAILURE"
            failed.append({"method": "A01", "error": "API not found after install"})
    except Exception as e:
        xrfm_status = {"method": "A01_xRFM", "status": "FEASIBILITY_FAILURE", "error": str(e)}
        failed.append({"method": "A01", "error": str(e)})
        log(f"A01 FAILED {e}")

    # ── A12 BART probe ────────────────────────────────────────────────
    bart_status = {"method": "A12_BART", "status": "FEASIBILITY_FAILURE", "reason": "no_scalable_pkg_tried"}
    try:
        import subprocess
        r = subprocess.run([sys.executable, "-m", "pip", "install", "pymc-bart", "-q"], timeout=120, capture_output=True)
        if r.returncode != 0:
            bart_status["reason"] = "pip_pymc_bart_failed"
        else:
            bart_status["reason"] = "installed_but_700k_infeasible_skip_full"
            bart_status["status"] = "FEASIBILITY_FAILURE"
    except Exception as e:
        bart_status["error"] = str(e)

    # summarize
    results_sorted = sorted(results, key=lambda r: -r["best_blend"]["vs_champ_e5"])
    summary = {
        "NO_SUBMIT": True,
        "cloud_spend_usd": 0.0,
        "n_results": len(results),
        "best": results_sorted[0] if results_sorted else None,
        "top10": [
            {
                "name": r["name"],
                "solo": r["solo_auc"],
                "rho_r4": r["rho_r4"],
                "best_blend": r["best_blend"],
                "advance_gate3": r["advance_gate3"],
                "vs_champ_mean_e5": r["vs_champ"]["mean_e5"],
            }
            for r in results_sorted[:10]
        ],
        "all": results_sorted,
        "xrfm": xrfm_status,
        "bart": bart_status,
        "failed": failed,
        "elapsed_s": time.time() - T0,
    }
    write_json(RUN / "WAVE1_RESULTS.json", summary)
    update_state({"phase": "wave1_done", "wave1_best": summary["best"]["name"] if summary["best"] else None})
    log(f"WAVE1 BEST {summary['best']['name'] if summary['best'] else None}")
    log("Wave1 DONE")


if __name__ == "__main__":
    main()
