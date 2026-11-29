#!/usr/bin/env python3
"""V48 Step3 — leak-free Fold-0 promotion gate. NO_SUBMIT=True. HARD STOP after report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy import stats

NO_SUBMIT = True
assert NO_SUBMIT
GATE = 8.0e-5
SOLO_MIN = 0.9475
REPO = Path(__file__).resolve().parents[2]


def ks_raw(a, b):
    return float(stats.ks_2samp(a, b).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, default=REPO / "preds/v48_hgdt_f0")
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "logs/v48")
    ap.add_argument("--pod-spend-usd", type=float, default=None)
    ap.add_argument("--active-v48-pods", type=int, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(args.data / "train.csv", usecols=["is_fraud"])
    y = tr["is_fraud"].to_numpy(int)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    va0 = folds == 0
    y0 = y[va0]

    meta = json.loads((args.pred_dir / "hgdt_v2_f0_meta.json").read_text())
    seq = np.load(args.pred_dir / "hgdt_v2_f0_seq_llr_oof.npy")[va0]
    f24 = np.load(args.pred_dir / "hgdt_v2_f0_field24_llr_oof.npy")[va0]
    s24 = np.load(args.pred_dir / "hgdt_v2_f0_field24_std_oof.npy")[va0]
    f24_te = np.load(args.pred_dir / "hgdt_v2_f0_field24_llr_test.npy")
    seq_mean = (seq[:, :, 1] - seq[:, :, 0]).mean(1)
    auc_a = float(roc_auc_score(y0, seq_mean))

    X = np.hstack([f24, s24])
    # leak-free 5 subfolds of va0
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    oof_lr = np.zeros(len(y0))
    oof_lgb = np.zeros(len(y0))
    oof_blend = np.zeros(len(y0))
    sub_d = []
    z_path = REPO / "preds/v47_sovereign/z_sovereign_v0_oof.npy"
    if not z_path.exists():
        z_path = REPO / "preds/v47_sovereign/z_sovereign_v0.npy"
    if not z_path.exists():
        for p in list(REPO.glob("**/z_sovereign_v0_oof.npy")) + list(REPO.glob("**/z_sovereign_v0.npy")):
            z_path = p
            break
    z = np.load(z_path).ravel() if z_path.exists() else None
    z0 = z[va0] if z is not None and len(z) == len(y) else None

    kmat_path = REPO / "preds/v47_sovereign/KMAT_68.npy"
    kmat = None
    if kmat_path.exists():
        km = np.load(kmat_path)
        kmat = km[va0] if len(km) == len(y) else km

    lgb_ran = False
    for tr_sf, va_sf in skf.split(X, y0):
        lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=500)
        lr.fit(X[tr_sf], y0[tr_sf])
        p_lr = lr.predict_proba(X[va_sf])[:, 1]
        oof_lr[va_sf] = p_lr
        p_lgb = None
        if kmat is not None:
            try:
                import lightgbm as lgb
                Xl = np.hstack([X, kmat])
                gbm = lgb.LGBMClassifier(
                    max_depth=3, num_leaves=7, min_child_samples=400,
                    n_estimators=200, verbosity=-1,
                )
                gbm.fit(Xl[tr_sf], y0[tr_sf])
                p_lgb = gbm.predict_proba(Xl[va_sf])[:, 1]
                oof_lgb[va_sf] = p_lgb
                lgb_ran = True
            except Exception:
                p_lgb = None
        if z0 is not None:
            cand_tr = lr.predict_proba(X[tr_sf])[:, 1]
            cand_va = p_lr
            rg = Ridge(alpha=50.0).fit(z0[tr_sf].reshape(-1, 1), cand_tr)
            orth_tr = cand_tr - rg.predict(z0[tr_sf].reshape(-1, 1))
            orth_va = cand_va - rg.predict(z0[va_sf].reshape(-1, 1))
            # scalar blend w* on logit-rank of z and orth
            from scipy.stats import rankdata

            def U(v):
                return (rankdata(v, method="average") - 0.5) / len(v)

            best_w, best = 0.0, -1.0
            uz = U(z0[tr_sf])
            uo = U(orth_tr)
            for w in np.linspace(0, 0.5, 11):
                a = roc_auc_score(y0[tr_sf], (1 - w) * uz + w * uo)
                if a > best:
                    best, best_w = a, float(w)
            oof_blend[va_sf] = (1 - best_w) * U(z0[va_sf]) + best_w * U(orth_va)
            d = roc_auc_score(y0[va_sf], oof_blend[va_sf]) - roc_auc_score(y0[va_sf], z0[va_sf])
            sub_d.append(float(d))
        else:
            sub_d.append(float("nan"))

    auc_b = float(roc_auc_score(y0, oof_lr))
    auc_c = float(roc_auc_score(y0, oof_lgb)) if lgb_ran else None
    raw_oof = seq_mean
    raw_te = (np.load(args.pred_dir / "hgdt_v2_f0_seq_llr_test.npy")[:, :, 1]
              - np.load(args.pred_dir / "hgdt_v2_f0_seq_llr_test.npy")[:, :, 0]).mean(1)
    disp = float(raw_te.std() / (raw_oof.std() + 1e-12))
    ks = ks_raw(raw_oof, raw_te)
    r2 = None
    if z0 is not None:
        # R^2 of cand on z
        c = oof_lr
        zc = z0 - z0.mean()
        cc = c - c.mean()
        r2 = float((zc @ cc) ** 2 / ((zc @ zc) * (cc @ cc) + 1e-12))
    dauc = float(np.nanmean(sub_d)) if z0 is not None else None
    pos = int(sum(1 for d in sub_d if d == d and d > 0))
    solo = max(auc_a, auc_b, auc_c or 0)
    verdict = (
        "PASS"
        if (
            solo >= SOLO_MIN
            and 0.92 <= disp <= 1.08
            and ks < 0.015
            and dauc is not None
            and dauc >= GATE
            and pos >= 4
        )
        else "FAIL"
    )
    report = {
        "NO_SUBMIT": True,
        "solo_seq_mean": auc_a,
        "solo_lr_field24_std": auc_b,
        "solo_lgbm_kmat": auc_c,
        "lgbm_ran": lgb_ran,
        "disp_raw": disp,
        "KS_raw": ks,
        "R2_cand_on_z": r2,
        "delta_auc_f0_subfold_mean": dauc,
        "pos_subfolds": pos,
        "subfold_deltas": sub_d,
        "verdict": verdict,
        "pod_spend_usd": args.pod_spend_usd,
        "active_v48_pods": args.active_v48_pods,
        "meta_solo": meta.get("solo_f0_seq_mean_auc"),
        "z_found": z0 is not None,
        "kmat_cached": kmat is not None,
    }
    (args.out / "V48_HGDT_F0_GATE.json").write_text(json.dumps(report, indent=2))
    md = args.out / "V48_HGDT_F0_CANARY_REPORT.md"
    md.write_text(
        "# V48 HGDT-LM v2 Fold-0 canary\n\n"
        f"- NO_SUBMIT=True · 0 Kaggle submissions\n"
        f"- verdict: **{verdict}**\n"
        f"- solo seq_mean={auc_a:.6f}  LR={auc_b:.6f}  LGBM={auc_c}\n"
        f"- disp_raw={disp:.4f} KS_raw={ks:.4f} R²={r2}\n"
        f"- ΔAUC_f0={dauc} pos={pos}/5\n"
        f"- pod_spend_usd={args.pod_spend_usd} active_v48_pods={args.active_v48_pods}\n"
        f"- Folds 1–4: **not launched**\n"
    )
    print(json.dumps(report, indent=2))
    print("HARD_STOP NO_SUBMIT")


if __name__ == "__main__":
    main()
