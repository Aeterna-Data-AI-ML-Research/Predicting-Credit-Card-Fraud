#!/usr/bin/env python3
"""V49.1 Step2 — leak-free Fold-0 promotion gate. NO_SUBMIT. HARD STOP after report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata

NO_SUBMIT = True
assert NO_SUBMIT
GATE = 8.0e-5
SOLO_MIN = 0.9480
REPO = Path(__file__).resolve().parents[2]


def U(v):
    return (rankdata(v, method="average") - 0.5) / len(v)


def ks_raw(a, b):
    return float(stats.ks_2samp(a, b).statistic)


def eval_signal(name, oof_va, te, y0, z0, skf):
    """Leak-free subfold ΔAUC vs z0; solo AUC; hygiene."""
    auc = float(roc_auc_score(y0, oof_va))
    disp = float(te.std() / (oof_va.std() + 1e-12))
    ks = ks_raw(oof_va, te)
    r2 = None
    sub_d, oof_blend = [], np.zeros(len(y0))
    if z0 is not None:
        zc = z0 - z0.mean()
        cc = oof_va - oof_va.mean()
        r2 = float((zc @ cc) ** 2 / ((zc @ zc) * (cc @ cc) + 1e-12))
        for tr_sf, va_sf in skf.split(oof_va, y0):
            rg = Ridge(alpha=50.0).fit(z0[tr_sf].reshape(-1, 1), oof_va[tr_sf])
            orth_tr = oof_va[tr_sf] - rg.predict(z0[tr_sf].reshape(-1, 1))
            orth_va = oof_va[va_sf] - rg.predict(z0[va_sf].reshape(-1, 1))
            best_w, best = 0.0, -1.0
            uz, uo = U(z0[tr_sf]), U(orth_tr)
            for w in np.linspace(0, 0.5, 11):
                a = roc_auc_score(y0[tr_sf], (1 - w) * uz + w * uo)
                if a > best:
                    best, best_w = a, float(w)
            pred = (1 - best_w) * U(z0[va_sf]) + best_w * U(orth_va)
            oof_blend[va_sf] = pred
            sub_d.append(float(roc_auc_score(y0[va_sf], pred) - roc_auc_score(y0[va_sf], z0[va_sf])))
    dauc = float(np.nanmean(sub_d)) if sub_d else None
    pos = int(sum(1 for d in sub_d if d == d and d > 0))
    verdict = (
        "PASS"
        if (
            auc >= SOLO_MIN
            and 0.92 <= disp <= 1.08
            and ks < 0.015
            and dauc is not None
            and dauc >= GATE
            and pos >= 4
        )
        else "FAIL"
    )
    return {
        "name": name,
        "solo_f0": auc,
        "disp_raw": disp,
        "KS_raw": ks,
        "R2_cand_on_z": r2,
        "delta_auc_f0": dauc,
        "delta_auc_e-5": None if dauc is None else dauc * 1e5,
        "pos_subfolds": pos,
        "subfold_deltas": sub_d,
        "verdict": verdict,
    }


def field_lr_oof(X, y0, skf):
    """Nested: for each outer va_sf, LR is fit only on tr_sf (Codex leak-free patch)."""
    oof = np.zeros(len(y0))
    for tr_sf, va_sf in skf.split(X, y0):
        lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=500)
        lr.fit(X[tr_sf], y0[tr_sf])
        oof[va_sf] = lr.predict_proba(X[va_sf])[:, 1]
    return oof


def eval_field24_nested(name, X_va, X_te, y0, z0, skf):
    """Nest Field-24 LR inside each outer tr_sf; refit on tr_sf to score va_sf + test hygiene."""
    oof = np.zeros(len(y0))
    te_parts = []
    sub_d = []
    for tr_sf, va_sf in skf.split(X_va, y0):
        # inner CV on tr_sf only would be for stacking; for solo LR: fit on tr_sf → va_sf
        lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=500)
        lr.fit(X_va[tr_sf], y0[tr_sf])
        oof[va_sf] = lr.predict_proba(X_va[va_sf])[:, 1]
        te_parts.append(lr.predict_proba(X_te)[:, 1])
        if z0 is not None:
            cand_tr = lr.predict_proba(X_va[tr_sf])[:, 1]
            cand_va = oof[va_sf]
            rg = Ridge(alpha=50.0).fit(z0[tr_sf].reshape(-1, 1), cand_tr)
            orth_tr = cand_tr - rg.predict(z0[tr_sf].reshape(-1, 1))
            orth_va = cand_va - rg.predict(z0[va_sf].reshape(-1, 1))
            best_w, best = 0.0, -1.0
            uz, uo = U(z0[tr_sf]), U(orth_tr)
            for w in np.linspace(0, 0.5, 11):
                a = roc_auc_score(y0[tr_sf], (1 - w) * uz + w * uo)
                if a > best:
                    best, best_w = a, float(w)
            pred = (1 - best_w) * U(z0[va_sf]) + best_w * U(orth_va)
            sub_d.append(float(roc_auc_score(y0[va_sf], pred) - roc_auc_score(y0[va_sf], z0[va_sf])))
    te = np.mean(te_parts, axis=0)
    auc = float(roc_auc_score(y0, oof))
    disp = float(te.std() / (oof.std() + 1e-12))
    ks = ks_raw(oof, te)
    r2 = None
    if z0 is not None:
        zc, cc = z0 - z0.mean(), oof - oof.mean()
        r2 = float((zc @ cc) ** 2 / ((zc @ zc) * (cc @ cc) + 1e-12))
    dauc = float(np.nanmean(sub_d)) if sub_d else None
    pos = int(sum(1 for d in sub_d if d == d and d > 0))
    verdict = (
        "PASS"
        if (auc >= SOLO_MIN and 0.92 <= disp <= 1.08 and ks < 0.015
            and dauc is not None and dauc >= GATE and pos >= 4)
        else "FAIL"
    )
    return {
        "name": name, "solo_f0": auc, "disp_raw": disp, "KS_raw": ks,
        "R2_cand_on_z": r2, "delta_auc_f0": dauc,
        "delta_auc_e-5": None if dauc is None else dauc * 1e5,
        "pos_subfolds": pos, "subfold_deltas": sub_d, "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, default=REPO / "preds/v49_f0")
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "logs/v49")
    ap.add_argument("--pod-spend-usd", type=float, default=None)
    ap.add_argument("--active-v49-pods", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    y = pd.read_csv(args.data / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    va0 = folds == 0
    y0 = y[va0]
    z_path = REPO / "preds/v47_sovereign/z_sovereign_v0_oof.npy"
    z = np.load(z_path).ravel() if z_path.exists() else None
    z0 = z[va0] if z is not None and len(z) == len(y) else None
    skf = StratifiedKFold(5, shuffle=True, random_state=7)

    signals = []
    pd_dir = args.pred_dir

    def load_opt(*names):
        for n in names:
            p = pd_dir / n
            if p.exists():
                return np.load(p)
        return None

    # TabPFN
    tp = load_opt("tabpfn35_f0_oof.npy")
    tp_te = load_opt("tabpfn35_f0_test.npy")
    if tp is not None and np.isfinite(tp[va0]).all():
        signals.append(eval_signal("tabpfn35", tp[va0], tp_te, y0, z0, skf))

    # Detective
    det = load_opt("gpt2_ta_detective_f0_oof.npy")
    det_te = load_opt("gpt2_ta_detective_f0_test.npy")
    if det is not None:
        signals.append(eval_signal("ta_detective", det[va0].mean(1), det_te.mean(1), y0, z0, skf))

    # Storyteller
    st = load_opt("gpt2_ta_story_seq_f0_oof.npy")
    st_te = load_opt("gpt2_ta_story_seq_f0_test.npy")
    if st is not None:
        s_va = (st[va0, :, 1] - st[va0, :, 0]).mean(1)
        s_te = (st_te[:, :, 1] - st_te[:, :, 0]).mean(1)
        signals.append(eval_signal("ta_storyteller", s_va, s_te, y0, z0, skf))

    # Target-Anywhere Field-24 LR (nested leak-free)
    f24 = load_opt("gpt2_ta_field24_f0_oof.npy")
    f24_te = load_opt("gpt2_ta_field24_f0_test.npy")
    s24 = load_opt("gpt2_ta_field24_std_f0_oof.npy")
    s24_te = load_opt("gpt2_ta_field24_std_f0_test.npy")
    if f24 is not None and f24_te is not None:
        X = np.hstack([f24[va0], s24[va0]]) if s24 is not None else f24[va0]
        Xt = np.hstack([f24_te, s24_te]) if s24_te is not None else f24_te
        signals.append(eval_field24_nested("ta_field24_lr", X, Xt, y0, z0, skf))

    # gpt2_med ckpt field24 LR (nested)
    mf = load_opt("gpt2med_ckpt_field24_f0_oof.npy")
    mf_te = load_opt("gpt2med_ckpt_field24_f0_test.npy")
    if mf is not None and mf_te is not None:
        signals.append(eval_field24_nested("gpt2med_ckpt_field24_lr", mf[va0], mf_te, y0, z0, skf))

    # Combo excluded from promotion until genuine test scores exist (Codex patch).
    # Still report equal-weight rank-U OOF as diagnostic only.
    if len(signals) >= 2:
        raws = []
        if tp is not None and np.isfinite(tp[va0]).all():
            raws.append(tp[va0])
        if det is not None:
            raws.append(det[va0].mean(1))
        if st is not None:
            raws.append((st[va0, :, 1] - st[va0, :, 0]).mean(1))
        oof_c = np.zeros(len(y0))
        for tr_sf, va_sf in skf.split(y0, y0):
            Uv = [U(r[va_sf]) for r in raws]
            oof_c[va_sf] = np.mean(Uv, 0)
        diag = eval_signal("combo_diag_OOF_only_NOT_PROMOTABLE", oof_c, oof_c, y0, z0, skf)
        diag["verdict"] = "DIAG_ONLY"
        signals.append(diag)

    any_pass = any(s["verdict"] == "PASS" for s in signals)
    # projected 4-pod cost for Folds 1-4
    proj = {
        "parallel_pods": 4,
        "gpu": "NVIDIA A40",
        "usd_per_hr": 0.59,
        "wall_clock_min_est": 90,
        "usd_est": round(4 * 0.59 * 1.5, 2),
    }
    report = {
        "NO_SUBMIT": True,
        "signals": signals,
        "any_pass": any_pass,
        "promotion": "SCALE_CANDIDATE" if any_pass else "NO_SCALE",
        "projected_folds_1_4": proj,
        "pod_spend_usd": args.pod_spend_usd,
        "active_v49_pods": args.active_v49_pods,
        "z_found": z0 is not None,
    }
    (args.out / "V49_F0_GATE.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# V49.1 Fold-0 Gate\n",
        f"- NO_SUBMIT=True · active_v49_pods={args.active_v49_pods} · spend=${args.pod_spend_usd}\n",
        f"- any_pass={any_pass} · promotion={report['promotion']}\n",
        f"- projected F1–4: {proj}\n\n",
    ]
    for s in signals:
        lines.append(
            f"## {s['name']}\n"
            f"- solo={s['solo_f0']:.6f} disp={s['disp_raw']:.4f} KS={s['KS_raw']:.4f} "
            f"R²={s['R2_cand_on_z']} Δ={s['delta_auc_e-5']}e-5 pos={s['pos_subfolds']}/5 → **{s['verdict']}**\n\n"
        )
    (args.out / "V49_F0_GATE.md").write_text("".join(lines))
    print(json.dumps(report, indent=2))
    print("HARD_STOP NO_SUBMIT")


if __name__ == "__main__":
    main()
